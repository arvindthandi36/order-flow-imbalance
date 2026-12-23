"""Checks that order book tables make sense.

Every check is computed from the two saved tables (plus, for a book rebuilt
here, the builder's own count of the shares still waiting at the end of the
day), not from the builder's working state. They test the files the analysis
will actually use.

All results are counts, so that a report can say "N of M" exactly.

There are two sets of checks:

* check_tables is for a book rebuilt here from every ITCH message of a day.
  It can use what only such a table has: the link from rows to ITCH messages,
  and a first row that starts from an empty book.
* check_rows needs only the columns that every day has, so it runs unchanged
  on LOBSTER's tables too. The two days still differ in which events have a
  row at all (see ofi.days), so the counts of rows are not like for like. One
  count shows by how much: the order events that change no visible level,
  which are the events deeper in the book than the table shows.

Rows and states
---------------
The tables have one row per event, and a Replace message makes two events (a
deletion, then a new order) that share one message_index. The row between the
two shows a book that never existed at Nasdaq, where the swap is one step.
The last row of each ITCH message is called a "state" below. The name of a
count says which it counts: rows_... is over every row, states_... over states
only. check_tables has both kinds. check_rows cannot tell a state from any
other row, because LOBSTER's tables do not say which rows belong to one
message, so all its counts are of rows: on the day rebuilt here they include
the row in the middle of each Replace.

Regular hours
-------------
A row or state counts as inside regular hours when its own time is in
[open, close). The book in force at the opening bell was set by the last event
before it, and that row counts as outside regular hours. Only the duration
measure in check 3 follows a book across the open and the close.
"""

from __future__ import annotations

from array import array
from bisect import bisect_left, insort

import numpy as np
import pandas as pd

from ofi.book import BUY, EMPTY_ASK_PRICE, EMPTY_BID_PRICE, SELL
from ofi.build import CROSS, DELETE, EXECUTION, HIDDEN_EXECUTION, NEW_ORDER, PARTIAL_CANCEL, TRADING_ACTION
from ofi.quotes import off_tick

# The events that take displayed shares out of the book.
REMOVALS: frozenset[int] = frozenset({PARTIAL_CANCEL, DELETE, EXECUTION})
# The events that leave the displayed book as it was.
NO_CHANGE: frozenset[int] = frozenset({HIDDEN_EXECUTION, CROSS, TRADING_ACTION})


def best_on_own_side_before(direction: np.ndarray, book: pd.DataFrame) -> np.ndarray:
    """For each row, the best price on the order's own side in the row BEFORE it.

    The book before event i is row i - 1 of the order book table. A buy order
    is compared with the best bid, a sell order with the best ask. For the
    first row there is no row before, and the result is the price of an empty
    level, which no order's price equals. The same goes for a row whose
    direction is neither a buy nor a sell.
    """
    best_bid_before = np.concatenate(([EMPTY_BID_PRICE], book["bid_price_1"].to_numpy()[:-1]))
    best_ask_before = np.concatenate(([EMPTY_ASK_PRICE], book["ask_price_1"].to_numpy()[:-1]))
    return np.where(direction == BUY, best_bid_before, np.where(direction == SELL, best_ask_before, EMPTY_ASK_PRICE))


def crossed_and_locked(book: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Mark the rows whose book is crossed (bid above ask) and those where it is locked (bid equal to ask).

    Neither should happen: such orders would have traded with each other.
    A row with an empty side is neither.
    """
    best_bid = book["bid_price_1"].to_numpy()
    best_ask = book["ask_price_1"].to_numpy()
    both = (best_bid != EMPTY_BID_PRICE) & (best_ask != EMPTY_ASK_PRICE)
    return both & (best_bid > best_ask), both & (best_bid == best_ask)


def level_faults(book: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Mark the rows whose levels are out of order, and those with a bad size.

    Away from the best, ask prices must rise and bid prices fall, and an empty
    level can only be followed by empty levels. A size must be positive where
    a level exists and zero where it does not.
    """
    levels = len(book.columns) // 4
    out_of_order = np.zeros(len(book), dtype=bool)
    bad_size = np.zeros(len(book), dtype=bool)
    for side, empty, sign in (("ask", EMPTY_ASK_PRICE, 1), ("bid", EMPTY_BID_PRICE, -1)):
        for level in range(1, levels + 1):
            level_price = book[f"{side}_price_{level}"].to_numpy()
            level_size = book[f"{side}_size_{level}"].to_numpy()
            exists = level_price != empty
            bad_size |= np.where(exists, level_size <= 0, level_size != 0)
            if level < levels:
                next_price = book[f"{side}_price_{level + 1}"].to_numpy()
                # Two empty levels in a row are allowed.
                in_order = (sign * (next_price - level_price) > 0) | (~exists & (next_price == empty))
                out_of_order |= ~in_order
    return out_of_order, bad_size


def compare_with_replay(
    messages: pd.DataFrame, book: pd.DataFrame, chunk_rows: int = 100_000
) -> tuple[int, int]:
    """Rebuild the order book table from the message table alone, and compare.

    Returns two counts:

    * the rows of `book` that differ from the rebuilt rows;
    * the removals that took more shares than were waiting at their price.

    The rebuild is a second, simpler order book, written separately from
    `ofi.book.OrderBook`. It knows nothing about individual orders. It keeps,
    for each side, the shares waiting at each price: a new order adds its size
    at its price; a partial cancellation, a deletion or an execution takes its
    size away; hidden trades, crosses and trading actions change nothing.

    The work is done `chunk_rows` rows at a time to keep memory use small.
    """
    levels = len(book.columns) // 4
    waiting: dict[int, dict[int, int]] = {BUY: {}, SELL: {}}  # side -> {price: shares}
    ladder: dict[int, list[int]] = {BUY: [], SELL: []}  # side -> its prices, ascending
    no_levels = [EMPTY_ASK_PRICE, 0, EMPTY_BID_PRICE, 0] * levels
    differing = 0
    removals_too_big = 0

    events = messages["event"].to_numpy()
    sizes = messages["size"].to_numpy()
    prices = messages["price"].to_numpy()
    directions = messages["direction"].to_numpy()
    for start in range(0, len(messages), chunk_rows):
        chunk = slice(start, start + chunk_rows)
        rebuilt = array("q")
        for event, size, price, direction in zip(
            events[chunk].tolist(), sizes[chunk].tolist(), prices[chunk].tolist(), directions[chunk].tolist()
        ):
            if event == NEW_ORDER:
                at_price = waiting[direction]
                if price in at_price:
                    at_price[price] += size
                else:
                    at_price[price] = size
                    insort(ladder[direction], price)  # insert, keeping the list sorted
            elif event in REMOVALS:
                at_price = waiting[direction]
                left = at_price.get(price, 0) - size
                if left > 0:
                    at_price[price] = left
                else:
                    removals_too_big += left < 0
                    if price in at_price:  # the price stops being a level
                        del at_price[price]
                        side_prices = ladder[direction]
                        del side_prices[bisect_left(side_prices, price)]

            # Write the row: ask price, ask size, bid price, bid size, level by level.
            row = no_levels.copy()
            asks, bids = waiting[SELL], waiting[BUY]
            for level, ask in enumerate(ladder[SELL][:levels]):  # lowest asks first
                row[4 * level] = ask
                row[4 * level + 1] = asks[ask]
            for level, bid in enumerate(reversed(ladder[BUY][-levels:])):  # highest bids first
                row[4 * level + 2] = bid
                row[4 * level + 3] = bids[bid]
            rebuilt.extend(row)

        rebuilt_rows = np.array(rebuilt, dtype=np.int64).reshape(-1, 4 * levels)
        differing += int((rebuilt_rows != book.iloc[chunk].to_numpy()).any(axis=1).sum())
    return differing, int(removals_too_big)


def check_tables(
    messages: pd.DataFrame,
    book: pd.DataFrame,
    shares_left_bid: int,
    shares_left_ask: int,
    open_ns: int,
    close_ns: int,
) -> dict[str, int]:
    """Run the consistency checks and return their counts.

    `open_ns` and `close_ns` bound the regular session [open, close), in
    nanoseconds after midnight. Counts are reported separately inside and
    outside the regular session where the distinction matters.
    """
    if len(messages) != len(book):
        raise ValueError(f"{len(messages)} message rows but {len(book)} order book rows")
    levels = len(book.columns) // 4

    time_ns = messages["time_ns"].to_numpy()
    event = messages["event"].to_numpy()
    size = messages["size"].to_numpy()
    price = messages["price"].to_numpy()
    direction = messages["direction"].to_numpy()
    message_index = messages["message_index"].to_numpy()
    best_ask = book["ask_price_1"].to_numpy()
    best_bid = book["bid_price_1"].to_numpy()
    regular = (time_ns >= open_ns) & (time_ns < close_ns)
    # A state is the last row of its ITCH message (see the top of this file).
    is_state = np.ones(len(messages), dtype=bool)
    is_state[:-1] = message_index[1:] != message_index[:-1]
    state_in_hours = is_state & regular
    checks: dict[str, int] = {
        "events": len(messages),
        "events_regular_hours": int(regular.sum()),
        "states": int(is_state.sum()),
        "states_regular_hours": int(state_in_hours.sum()),
    }

    # 1. Time never runs backwards.
    checks["times_out_of_order"] = int((np.diff(time_ns) < 0).sum())

    # 2. A displayed order trades only when it is at the best price on its side.
    #    The book BEFORE event i is row i - 1 of the order book table.
    #    Two ITCH messages report such a trade, and they are counted separately:
    #    "E" (Order Executed) is a trade at the order's displayed price, the
    #    normal case; "C" (Order Executed With Price) states the trade price
    #    itself, which may differ from the displayed one. An auction, where
    #    orders resting at many prices all trade at one price, is one way that
    #    happens, but not the only one, so nothing is assumed about why.
    #    The test is the same for both: was the order's own price level the
    #    best on its side just before the trade? (How many "C" trades printed
    #    at another price is counted by the builder: see its report.)
    itch_type = messages["itch_type"].to_numpy()
    best_before = best_on_own_side_before(direction, book)
    for label, letter in (("executions", "E"), ("executions_with_price", "C")):
        chosen = (event == EXECUTION) & (itch_type == ord(letter))
        at_best = chosen & (price == best_before)
        checks[f"{label}_regular_hours"] = int((chosen & regular).sum())
        checks[f"{label}_at_best_regular_hours"] = int((at_best & regular).sum())
        checks[f"{label}_outside_regular_hours"] = int((chosen & ~regular).sum())
        checks[f"{label}_at_best_outside_regular_hours"] = int((at_best & ~regular).sum())

    # 3. The book is never crossed (bid above ask) or locked (bid equal to ask):
    #    such orders would have traded with each other.
    no_bid = best_bid == EMPTY_BID_PRICE
    no_ask = best_ask == EMPTY_ASK_PRICE
    crossed, locked = crossed_and_locked(book)
    checks["rows_crossed_regular_hours"] = int((crossed & regular).sum())
    checks["rows_locked_regular_hours"] = int((locked & regular).sum())
    checks["rows_crossed_outside_regular_hours"] = int((crossed & ~regular).sum())
    checks["rows_locked_outside_regular_hours"] = int((locked & ~regular).sum())
    # How long the book was crossed or locked during regular hours. Row i
    # describes the book from its own time until the time of row i + 1, and the
    # last row describes it for the rest of the day. Only the part of that
    # stretch between the open and the close is counted, so a book that is
    # already locked at the opening bell is timed from the bell.
    starts = np.clip(time_ns, open_ns, close_ns)
    ends = np.clip(np.append(time_ns[1:], np.maximum(time_ns[-1:], close_ns)), open_ns, close_ns)
    checks["ns_crossed_or_locked_regular_hours"] = int((ends - starts)[crossed | locked].sum())
    # States with one side missing. (A book with no orders at all counts in both.)
    checks["states_without_bid_regular_hours"] = int((no_bid & state_in_hours).sum())
    checks["states_without_ask_regular_hours"] = int((no_ask & state_in_hours).sum())

    # 4. Levels are in order (asks rising, bids falling, from the best outwards)
    #    and sizes are positive exactly where a level exists.
    out_of_order, bad_size = level_faults(book)
    checks["rows_with_levels_out_of_order"] = int(out_of_order.sum())
    checks["rows_with_bad_sizes"] = int(bad_size.sum())
    # States in which the book is thinner than the analysis needs. A state is
    # counted once for each message that leaves it in place, so a thin book
    # that sits through three hidden trades is counted four times.
    for wanted in sorted({min(5, levels), levels}):
        missing = (book[f"ask_price_{wanted}"].to_numpy() == EMPTY_ASK_PRICE) | (
            book[f"bid_price_{wanted}"].to_numpy() == EMPTY_BID_PRICE
        )
        checks[f"states_regular_hours_without_level_{wanted}"] = int((missing & state_in_hours).sum())

    # 5. The two tables agree with each other: a second order book, rebuilt
    #    from the message table alone, shows the same prices and sizes as the
    #    order book table on every row.
    differing, removals_too_big = compare_with_replay(messages, book)
    checks["rows_differing_from_replayed_messages"] = differing
    checks["removals_exceeding_shares_at_price"] = removals_too_big

    # 6. The message table records what the builder did: the shares added,
    #    minus the shares cancelled, deleted or executed, equal the builder's
    #    own count of the shares still waiting at the end of the day.
    #    Both numbers come from the same run, so this cannot reveal a message
    #    that was lost from the feed. A lost message shows up elsewhere: as a
    #    later message that does not fit the book, or as an order that is
    #    never removed.
    added = event == NEW_ORDER
    removed = (event == PARTIAL_CANCEL) | (event == DELETE) | (event == EXECUTION)
    for name, order_side, left in (("bid", BUY, shares_left_bid), ("ask", SELL, shares_left_ask)):
        on_side = direction == order_side
        shares_in = int(size[added & on_side].sum())
        shares_out = int(size[removed & on_side].sum())
        checks[f"shares_left_gap_{name}"] = shares_in - shares_out - left
    return checks


# The rank of an empty level: worse than any real price on either side.
_NO_LEVEL: int = EMPTY_ASK_PRICE


def _side_after(
    keys: list[int], sizes: list[int], key: int, change: int
) -> tuple[list[int], list[int], bool] | None:
    """One side of the visible book after `change` shares at one price.

    `keys` ranks the visible levels from the best outwards: the price itself
    for asks, minus the price for bids, so that a smaller key is always a
    better price, and an empty level has the largest key of all. `sizes` holds
    the shares at each level. `change` is positive for shares that arrive and
    negative for shares that leave.

    Returns the side as it should look afterwards, and whether its last place
    cannot be predicted: when a level empties on a side whose places were all
    taken, a level that was out of sight may move into the last place, and the
    table does not say whether there was one. Returns None if the change
    cannot have happened to this book.
    """
    if key in keys:  # the price is one of the visible levels
        place = keys.index(key)
        left = sizes[place] + change
        if left < 0:
            return None  # more shares leave than were there
        if left > 0:
            return keys, sizes[:place] + [left] + sizes[place + 1 :], False
        # The level empties and the levels behind it move up one place. If
        # every place was taken, a level from out of sight may now show in the
        # last place. If one was free, nothing was out of sight and the last
        # place is empty.
        was_full = keys[-1] != _NO_LEVEL
        return keys[:place] + keys[place + 1 :] + [_NO_LEVEL], sizes[:place] + sizes[place + 1 :] + [0], was_full
    if key > keys[-1]:
        return keys, sizes, False  # a price beyond the last visible level: nothing visible changes
    if change < 0:
        return None  # shares leave a price that, as far as can be seen, has none
    # A new level appears. The levels behind it move down one place and the
    # last visible level drops out of sight.
    place = bisect_left(keys, key)
    return keys[:place] + [key] + keys[place:-1], sizes[:place] + [change] + sizes[place:-1], False


def same_as_row_before(book: pd.DataFrame) -> np.ndarray:
    """True for the rows whose book equals the row before it in every visible level. False for the first row."""
    same = np.ones(len(book), dtype=bool)
    same[:1] = False  # the first row has no row before it
    for name in book.columns:
        column = book[name].to_numpy()
        same[1:] &= column[1:] == column[:-1]
    return same


def rows_not_explained(
    messages: pd.DataFrame, book: pd.DataFrame, starts_empty: bool, chunk_rows: int = 100_000
) -> np.ndarray:
    """Mark the rows whose book is NOT the previous row's book changed by exactly that row's event.

    For each row the previous book is taken, the row's event is applied to it,
    and the result is compared with the book the table shows:

    * a new order adds its size at its price, on its side;
    * a partial cancellation, a deletion and an execution take their size away;
    * a hidden trade, an auction trade and a trading halt change nothing;
    * the other side of the book never changes.

    A table shows only the best few levels, so the check allows for what is
    out of sight. An event beyond the last visible level changes nothing that
    can be seen. When a visible level empties on a side whose places were all
    taken, the last place may then show nothing, or a level that was out of
    sight: a real price, worse than the last one that was visible, with
    shares. Which of those it shows is not checked, because the check looks
    one row back and has no memory of what went out of sight earlier.

    Three limits follow from what a table holds. A cancellation, a deletion
    and an execution change the book alike and cannot be told apart. An event
    out of sight cannot be checked. And a level may come into sight that no
    row of the table ever added.

    `starts_empty` says whether the book before the first row is known to be
    empty, as it is for a table that begins with the day's first order. If it
    is not known, the first row cannot be checked and is never marked.
    """
    if len(messages) != len(book):
        raise ValueError(f"{len(messages)} message rows but {len(book)} order book rows")
    levels = len(book.columns) // 4
    marked = np.zeros(len(messages), dtype=bool)
    events = messages["event"].to_numpy()
    sizes = messages["size"].to_numpy()
    prices = messages["price"].to_numpy()
    directions = messages["direction"].to_numpy()
    values = book.to_numpy()

    # The book before the current row: ask keys, ask sizes, bid keys, bid sizes.
    nothing = ([_NO_LEVEL] * levels, [0] * levels)
    before: tuple[list[int], list[int], list[int], list[int]] | None = (*nothing, *nothing) if starts_empty else None
    for start in range(0, len(messages), chunk_rows):
        chunk = values[start : start + chunk_rows]
        # Columns come in fours: ask price, ask size, bid price, bid size.
        states = zip(
            chunk[:, 0::4].tolist(), chunk[:, 1::4].tolist(), (-chunk[:, 2::4]).tolist(), chunk[:, 3::4].tolist()
        )
        rows = slice(start, start + chunk_rows)
        described = zip(events[rows].tolist(), sizes[rows].tolist(), prices[rows].tolist(), directions[rows].tolist())
        for offset, (after, (event, size, price, direction)) in enumerate(zip(states, described)):
            if before is not None:
                marked[start + offset] = not _explained(before, after, event, size, price, direction)
            before = after
    return marked


def _explained(
    before: tuple[list[int], list[int], list[int], list[int]],
    after: tuple[list[int], list[int], list[int], list[int]],
    event: int,
    size: int,
    price: int,
    direction: int,
) -> bool:
    """Is `after` the book `before` changed by exactly this event?"""
    if event == NEW_ORDER:
        change = size
    elif event in REMOVALS:
        change = -size
    elif event in NO_CHANGE:
        return before == after  # a hidden trade, an auction trade or a halt: the book stays as it was
    else:
        return False  # not an event type this project knows
    if size <= 0 or price <= 0:
        return False
    if direction == SELL:
        own, other, key = 0, 2, price
    elif direction == BUY:
        own, other, key = 2, 0, -price
    else:
        return False
    if key == _NO_LEVEL:
        return False  # the price is the mark of an empty place, which no order can have
    if (before[other], before[other + 1]) != (after[other], after[other + 1]):
        return False  # the other side of the book changed
    expected = _side_after(before[own], before[own + 1], key, change)
    if expected is None:
        return False
    keys, level_sizes, last_place_unknown = expected
    if last_place_unknown:
        # The last place cannot be predicted, but not everything is possible there.
        last_key, last_size = after[own][-1], after[own + 1][-1]
        nothing = last_key == _NO_LEVEL and last_size == 0
        real_price = last_key > 0 if direction == SELL else last_key < 0  # a bid's key is minus its price
        from_out_of_sight = before[own][-1] < last_key < _NO_LEVEL and last_size > 0 and real_price
        if not (nothing or from_out_of_sight):
            return False
    shown = -1 if last_place_unknown else len(keys)  # the places that can be predicted
    return keys[:shown] == after[own][:shown] and level_sizes[:shown] == after[own + 1][:shown]


def check_rows(
    messages: pd.DataFrame, book: pd.DataFrame, start_ns: int, end_ns: int, not_explained: np.ndarray, tick: int
) -> dict[str, int]:
    """The checks that every day's tables can be put through, counted over [start_ns, end_ns).

    Only the columns that every day has are used, so the same function runs on
    a book rebuilt here and on one rebuilt by LOBSTER. Every count is a number
    of rows (events). `not_explained` is the result of rows_not_explained for
    the whole table: it is the slow part, so it is worked out once and passed
    in, and this function can then be called for several stretches of the day.
    `tick` is the smallest price step, in price units.
    """
    if not len(messages) == len(book) == len(not_explained):
        raise ValueError(
            f"{len(messages)} message rows, {len(book)} order book rows, {len(not_explained)} row-by-row results"
        )
    levels = len(book.columns) // 4
    time_ns = messages["time_ns"].to_numpy()
    inside = (time_ns >= start_ns) & (time_ns < end_ns)
    checks: dict[str, int] = {"rows": int(inside.sum())}

    # Time never runs backwards (counted over the whole table: it decides what "inside" means).
    checks["times_out_of_order_in_whole_table"] = int((np.diff(time_ns) < 0).sum())

    # A displayed order trades only when its price is the best on its side.
    # The very first row of a table has no row before it to compare with.
    executed = (messages["event"].to_numpy() == EXECUTION) & inside
    best_before = best_on_own_side_before(messages["direction"].to_numpy(), book)
    at_best = executed & (messages["price"].to_numpy() == best_before)
    has_row_before = np.arange(len(messages)) > 0
    checks["executions"] = int(executed.sum())
    checks["executions_at_best"] = int(at_best.sum())
    checks["executions_with_no_row_before"] = int((executed & ~has_row_before).sum())

    # Trades that take two rows (see `printable` in ofi.days). The first count
    # is of the executions marked as already reported by the row beside them.
    # Only Nasdaq's feed sets that mark, so the second count needs no mark: the
    # executions that follow, at the same instant, an execution on the other
    # side. That is what a trade between two displayed orders looks like in a
    # table, with or without the mark. It shows whether a table has such
    # trades. It does not count them: when one order trades with several, the
    # sides alternate row after row at one instant, and every row after the
    # first is counted.
    checks["executions_marked_not_printable"] = int((executed & (messages["printable"].to_numpy() == 0)).sum())
    event = messages["event"].to_numpy()
    direction = messages["direction"].to_numpy()
    after_opposite = np.zeros(len(messages), dtype=bool)
    after_opposite[1:] = (
        (event[1:] == EXECUTION)
        & (event[:-1] == EXECUTION)
        & (time_ns[1:] == time_ns[:-1])
        & (direction[1:] * direction[:-1] == -1)  # one is a buy order (+1), the other a sell order (-1)
    )
    checks["executions_straight_after_one_on_the_other_side"] = int((after_opposite & inside).sum())

    # The book is never crossed or locked, and both sides are quoted.
    crossed, locked = crossed_and_locked(book)
    checks["rows_crossed"] = int((crossed & inside).sum())
    checks["rows_locked"] = int((locked & inside).sum())
    checks["rows_without_bid"] = int(((book["bid_price_1"].to_numpy() == EMPTY_BID_PRICE) & inside).sum())
    checks["rows_without_ask"] = int(((book["ask_price_1"].to_numpy() == EMPTY_ASK_PRICE) & inside).sum())

    # Levels are in order, sizes fit, and the book is as deep as the analysis needs.
    out_of_order, bad_size = level_faults(book)
    checks["rows_with_levels_out_of_order"] = int((out_of_order & inside).sum())
    checks["rows_with_bad_sizes"] = int((bad_size & inside).sum())
    for wanted in sorted({min(5, levels), levels}):
        missing = (book[f"ask_price_{wanted}"].to_numpy() == EMPTY_ASK_PRICE) | (
            book[f"bid_price_{wanted}"].to_numpy() == EMPTY_BID_PRICE
        )
        checks[f"rows_without_level_{wanted}"] = int((missing & inside).sum())

    # The best bid and ask sit on whole ticks.
    checks["rows_with_best_quote_off_the_tick"] = int((off_tick(book, tick) & inside).sum())

    # Each row's book is the previous row's book changed by exactly that row's event.
    checks["rows_not_explained_by_their_event"] = int((not_explained & inside).sum())

    # New orders, cancellations, deletions and executions that leave every
    # visible level as it was. An order event inside the visible levels always
    # changes a size there, so these are events deeper in the book than the
    # table shows. LOBSTER's files leave such events out. A book rebuilt here
    # from every message has a row for each of them.
    order_event = np.isin(messages["event"].to_numpy(), [NEW_ORDER, *sorted(REMOVALS)])
    checks["order_events_that_change_no_visible_level"] = int((order_event & same_as_row_before(book) & inside).sum())
    return checks
