"""Checks that rebuilt order book tables make sense.

Every check is computed from the two output tables (plus the number of shares
the builder says are still waiting at the end of the day), not from the
builder's working state. They test the files the analysis will actually use.

All results are counts, so that a report can say "N of M" exactly.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ofi.book import BUY, EMPTY_ASK_PRICE, EMPTY_BID_PRICE, SELL
from ofi.build import DELETE, EXECUTION, NEW_ORDER, PARTIAL_CANCEL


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
    best_ask = book["ask_price_1"].to_numpy()
    best_bid = book["bid_price_1"].to_numpy()
    regular = (time_ns >= open_ns) & (time_ns < close_ns)
    checks: dict[str, int] = {"events": len(messages), "events_regular_hours": int(regular.sum())}

    # 1. Time never runs backwards.
    checks["times_out_of_order"] = int((np.diff(time_ns) < 0).sum())

    # 2. A displayed order trades only when it is at the best price on its side.
    #    The book BEFORE event i is row i - 1 of the order book table.
    #    Two ITCH messages report such a trade, and they are counted separately:
    #    "E" (Order Executed) is a trade at the order's displayed price, the
    #    normal case; "C" (Order Executed With Price) is a trade at another
    #    price, as in the opening and closing auctions, where orders resting at
    #    many different prices all trade at the single auction price.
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
    two_sided = (best_bid != EMPTY_BID_PRICE) & (best_ask != EMPTY_ASK_PRICE)
    crossed = two_sided & (best_bid > best_ask)
    locked = two_sided & (best_bid == best_ask)
    checks["rows_crossed_regular_hours"] = int((crossed & regular).sum())
    checks["rows_locked_regular_hours"] = int((locked & regular).sum())
    checks["rows_crossed_outside_regular_hours"] = int((crossed & ~regular).sum())
    checks["rows_locked_outside_regular_hours"] = int((locked & ~regular).sum())
    # How long those states lasted: row i describes the book from its own time
    # until the time of row i + 1.
    lasts_ns = np.append(np.diff(time_ns), 0)
    checks["ns_crossed_or_locked_regular_hours"] = int(lasts_ns[(crossed | locked) & regular].sum())
    checks["rows_one_sided_regular_hours"] = int((~two_sided & regular).sum())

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
    for wanted in sorted({min(5, levels), levels}):
        missing = (book[f"ask_price_{wanted}"].to_numpy() == EMPTY_ASK_PRICE) | (
            book[f"bid_price_{wanted}"].to_numpy() == EMPTY_BID_PRICE
        )
        checks[f"rows_regular_hours_without_level_{wanted}"] = int((missing & regular).sum())

    # 5. Shares are conserved: everything added, minus everything cancelled,
    #    deleted or executed, equals what is still waiting at the end.
    added = event == NEW_ORDER
    removed = (event == PARTIAL_CANCEL) | (event == DELETE) | (event == EXECUTION)
    for name, order_side, left in (("bid", BUY, shares_left_bid), ("ask", SELL, shares_left_ask)):
        on_side = direction == order_side
        shares_in = int(size[added & on_side].sum())
        shares_out = int(size[removed & on_side].sum())
        checks[f"share_conservation_gap_{name}"] = shares_in - shares_out - left
    return checks
