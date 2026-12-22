"""Checks that rebuilt order book tables make sense.

Every check is computed from the two saved tables (plus the builder's own
count of the shares still waiting at the end of the day), not from the
builder's working state. They test the files the analysis will actually use.

All results are counts, so that a report can say "N of M" exactly.

Rows and states
---------------
The tables have one row per event, and a Replace message makes two events (a
deletion, then a new order) that share one message_index. The row between the
two shows a book that never existed at Nasdaq, where the swap is one step.
Checks on how a row is built use every row. Checks that ask what the market
looked like use only the last row of each ITCH message. Those rows are called
"states" below.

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
from ofi.build import DELETE, EXECUTION, NEW_ORDER, PARTIAL_CANCEL

# The events that take displayed shares out of the book.
REMOVALS: frozenset[int] = frozenset({PARTIAL_CANCEL, DELETE, EXECUTION})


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
    best_bid_before = np.concatenate(([EMPTY_BID_PRICE], best_bid[:-1]))
    best_ask_before = np.concatenate(([EMPTY_ASK_PRICE], best_ask[:-1]))
    best_before = np.where(direction == BUY, best_bid_before, best_ask_before)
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
    crossed = ~no_bid & ~no_ask & (best_bid > best_ask)
    locked = ~no_bid & ~no_ask & (best_bid == best_ask)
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
                # Away from the best, ask prices must rise and bid prices fall.
                # Two empty levels in a row are allowed.
                in_order = (sign * (next_price - level_price) > 0) | (~exists & (next_price == empty))
                out_of_order |= ~in_order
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
