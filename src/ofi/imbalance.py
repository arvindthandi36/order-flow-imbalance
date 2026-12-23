"""Order flow imbalance: what each event adds to or takes from the best quotes.

Run with:  python -m ofi.imbalance

The definition (Cont, Kukanov and Stoikov 2014, section 2.1)
-----------------------------------------------------------
Write P_b, q_b for the best bid price and the shares waiting there, and P_a,
q_a for the best ask. Compare the quotes after an event (n) with the quotes
before it (n - 1). The event's contribution is

    e_n =   q_b(n)      if P_b(n) >= P_b(n-1)     buyers now wait at this price
          - q_b(n-1)    if P_b(n) <= P_b(n-1)     buyers who waited before
          - q_a(n)      if P_a(n) <= P_a(n-1)     sellers now wait at this price
          + q_a(n-1)    if P_a(n) >= P_a(n-1)     sellers who waited before

Each line counts only if its condition holds. Reading the bid side: if the
price did not move, both lines count and give q_b(n) - q_b(n-1), the change in
size. If the bid rose, only the first counts: all the shares at the new price
are new demand. If the bid fell, only the second counts: all the shares that
waited at the old price are gone. The ask side is the same with the sign
turned round, because more shares offered for sale is more supply.

So e_n is positive when buying pressure grew (a buy order arrived, or a sell
order was cancelled or was bought), and negative for the opposite. Which of
the three kinds of event it was does not matter, only what it did to the
best quotes. The order flow imbalance of a time window is the sum of e_n over
the events stamped inside it.

A worked example (tests/test_imbalance.py checks every line of it)
------------------------------------------------------------------
Start: bid 100.00 x 500, ask 100.01 x 300.

1. A buy order for 200 joins the bid:  bid 100.00 x 700.   e = 700 - 500 = +200
2. A buyer takes all 300 at the ask, which moves up to 100.02 x 400.
   The ask rose, so only the last line counts.              e = +300
3. A sell order for 150 arrives inside the spread: ask 100.01 x 150.
   The ask fell, so only the third line counts.             e = -150
4. All 700 at the bid are cancelled; the bid falls to 99.99 x 400.
   The bid fell, so only the second line counts.            e = -700
5. A buy order for 100 arrives at 100.00: bid 100.00 x 100.
   The bid rose, so only the first line counts.             e = +100

The imbalance of a window holding these five events is
200 + 300 - 150 - 700 + 100 = -250 shares.

States and rows
---------------
The formula compares one state of the quotes with the next. In the tables of
21 June 2012 every row is a state. In those of 27 March 2019 a replaced order
takes two rows with one message number: the old order leaving, then the new
one arriving. The book between the two never existed at the exchange. The
main measure here therefore compares the book after one message with the book
after the next (`imbalance_by_state`). Applying the formula to every row
instead (`imbalance_by_row`) is kept beside it, and the two differ only when
the half-way book has another best price than the books around it: with the
price unchanged, (q1 - q0) + (q2 - q1) = q2 - q0 either way. The summary counts
both the rows and the messages for which the two differ: a replacement at an
unchanged price has two rows that differ and a total that does not.

LOBSTER's files do not say which of their rows belong to one replaced order,
so on 21 June 2012 every row is taken as a state and the two measures are the
same thing. The two days are therefore not measured quite alike: the measure
of 2012 corresponds to the row-by-row measure of 2019. ofi.regressions fits
the 2019 regressions with both, so that the days can be compared like for like.

Windows
-------
The regular session is cut into windows [start, end) of equal length. For each:

    ofi               sum of e_n over the events with start <= time < end
    mid_change_ticks  mid price in force at `end` minus mid price in force at `start`

"In force at t" means set by the last event strictly before t (ofi.session),
so the events that make up a window's imbalance are exactly the events that
move the quotes from its opening state to its closing state. The tables are
cut to the regular session before anything is computed (ofi.session says
why), so the first event of the session is given no state before it and
contributes nothing. Depth is the time-weighted average over the window of
(q_b + q_a) / 2.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ofi import config
from ofi.days import load_tables
from ofi.files import write_json, write_table
from ofi.quotes import depth_at_best, mid_ticks, two_sided
from ofi.session import (
    analysis_window_ns,
    clock,
    in_force_at,
    interval_sums,
    regular_hours_ns,
    regular_session_rows,
    time_weighted_means,
)

# The window lengths studied, in seconds. The first is the main one (the paper's).
WINDOW_SECONDS: tuple[int, ...] = (10, 1, 60)

# The four columns of the order book table that the formula reads, in the order event_imbalance takes them.
QUOTE_COLUMNS: tuple[str, ...] = ("bid_price_1", "bid_size_1", "ask_price_1", "ask_size_1")


def summary_path() -> Path:
    return config.RESULTS_DIR / "imbalance.json"


def windows_path(day: str, ticker: str, seconds: int) -> Path:
    """Where the window table of one stock, day and window length is kept."""
    return config.PROCESSED_DIR / day / "windows" / f"{ticker}_{seconds}s.parquet"


def event_imbalance(
    bid_price: np.ndarray, bid_size: np.ndarray, ask_price: np.ndarray, ask_size: np.ndarray
) -> np.ndarray:
    """e_n for a run of quote states, in shares. The first state has none before it and gets 0."""
    bid_price, bid_size, ask_price, ask_size = (
        np.asarray(column, dtype=np.int64) for column in (bid_price, bid_size, ask_price, ask_size)
    )
    result = np.zeros(len(bid_price), dtype=np.int64)
    if len(bid_price) < 2:
        return result
    now_bid, was_bid = bid_price[1:], bid_price[:-1]
    now_ask, was_ask = ask_price[1:], ask_price[:-1]
    result[1:] = (
        np.where(now_bid >= was_bid, bid_size[1:], 0)
        - np.where(now_bid <= was_bid, bid_size[:-1], 0)
        - np.where(now_ask <= was_ask, ask_size[1:], 0)
        + np.where(now_ask >= was_ask, ask_size[:-1], 0)
    )
    return result


def require_quotes(book: pd.DataFrame) -> None:
    """Raise an error if any row lacks a best bid or a best ask: the formula needs both."""
    missing = int((~two_sided(book)).sum())
    if missing:
        raise ValueError(f"{missing} rows have no bid or no ask, so their imbalance is not defined")


def imbalance_by_row(book: pd.DataFrame) -> np.ndarray:
    """e_n with every row of the order book table taken as a state."""
    require_quotes(book)
    return event_imbalance(*(book[name].to_numpy() for name in QUOTE_COLUMNS))


def ends_a_message(messages: pd.DataFrame) -> np.ndarray:
    """True for the rows after which the book is one that existed: the last row of each message.

    Where the table numbers its messages (27 March 2019), a replaced order has
    two rows with one number and only the second is marked. Without numbers
    (21 June 2012) every row is marked.
    """
    if "message_index" not in messages.columns:
        return np.ones(len(messages), dtype=bool)
    number = messages["message_index"].to_numpy()
    result = np.ones(len(number), dtype=bool)
    result[:-1] = number[1:] != number[:-1]
    return result


def imbalance_by_state(messages: pd.DataFrame, book: pd.DataFrame) -> np.ndarray:
    """e_n comparing the book after each message with the book after the one before.

    One value per row, so that it can be added up by time like any other
    column: a row that does not end its message gets 0, and the row that does
    carries the whole message's contribution.
    """
    require_quotes(book)
    states = np.flatnonzero(ends_a_message(messages))
    columns = (book[name].to_numpy()[states] for name in QUOTE_COLUMNS)
    result = np.zeros(len(book), dtype=np.int64)
    result[states] = event_imbalance(*columns)
    return result


def message_totals(messages: pd.DataFrame, values: np.ndarray) -> np.ndarray:
    """Add `values` (one per row) up over the rows of each message. One total per message, in order."""
    first_rows = np.flatnonzero(np.concatenate([[True], ends_a_message(messages)[:-1]]))
    if len(values) == 0:
        return np.zeros(0, dtype=np.int64)
    totals: np.ndarray = np.add.reduceat(np.asarray(values, dtype=np.int64), first_rows)
    return totals


def moves_a_best_price(messages: pd.DataFrame, book: pd.DataFrame) -> np.ndarray:
    """True for the rows that end a message after which the best bid or the best ask price is another.

    The comparison is with the book after the message before. The first row
    has nothing before it and is False, as are rows that do not end a message.
    """
    ends = ends_a_message(messages)
    bid = book["bid_price_1"].to_numpy()[ends]
    ask = book["ask_price_1"].to_numpy()[ends]
    moved = np.zeros(len(bid), dtype=bool)
    moved[1:] = (bid[1:] != bid[:-1]) | (ask[1:] != ask[:-1])
    result = np.zeros(len(messages), dtype=bool)
    result[ends] = moved
    return result


def window_edges(seconds: int) -> np.ndarray:
    """The start of every window of the regular session, and the session's end, in nanoseconds."""
    open_ns, close_ns = regular_hours_ns()
    step = seconds * config.NS_PER_SECOND
    if seconds <= 0 or (close_ns - open_ns) % step:
        raise ValueError(f"the regular session is not a whole number of windows of {seconds} seconds")
    edges: np.ndarray = np.arange(open_ns, close_ns + 1, step, dtype=np.int64)
    return edges


def window_table(messages: pd.DataFrame, book: pd.DataFrame, seconds: int) -> pd.DataFrame:
    """One stock's regular session in windows of `seconds`: imbalance, price change and depth of each.

    `messages` and `book` are the rows of the regular session. A window whose
    opening mid price is not known (nothing has happened yet) has NaN for its
    price change.
    """
    edges = window_edges(seconds)
    time_ns = messages["time_ns"].to_numpy()
    by_state = imbalance_by_state(messages, book)
    mid_at_edge = in_force_at(time_ns, mid_ticks(book), edges)
    depth, seconds_quoted = time_weighted_means(time_ns, depth_at_best(book), edges)
    start_ns, end_ns = analysis_window_ns()
    return pd.DataFrame(
        {
            "start_ns": edges[:-1],
            "end_ns": edges[1:],
            "in_analysis_window": (edges[:-1] >= start_ns) & (edges[1:] <= end_ns),
            "ofi": interval_sums(time_ns, by_state, edges),
            "ofi_by_row": interval_sums(time_ns, imbalance_by_row(book), edges),
            "mid_start_ticks": mid_at_edge[:-1],
            "mid_change_ticks": mid_at_edge[1:] - mid_at_edge[:-1],
            "depth_shares": depth,
            "seconds_quoted": seconds_quoted,
            "rows": interval_sums(time_ns, np.ones(len(time_ns), dtype=np.int64), edges),
            "rows_that_change_the_best_quotes": interval_sums(time_ns, by_state != 0, edges),
        }
    )


def describe_windows(windows: pd.DataFrame) -> dict[str, Any]:
    """What the windows of the hours kept look like, for the results file."""
    kept = windows[windows["in_analysis_window"]]
    known = kept[kept["mid_change_ticks"].notna()]
    return {
        "windows": int(len(kept)),
        "windows_with_price_change_known": int(len(known)),
        "windows_with_no_imbalance": int((kept["ofi"] == 0).sum()),
        "windows_with_no_price_change": int((known["mid_change_ticks"] == 0).sum()),
        "windows_where_the_two_measures_differ": int((kept["ofi"] != kept["ofi_by_row"]).sum()),
        "ofi_mean_shares": float(kept["ofi"].mean()),
        "ofi_standard_deviation_shares": float(kept["ofi"].std(ddof=1)),
        "abs_mid_change_mean_ticks": float(known["mid_change_ticks"].abs().mean()),
        "depth_mean_shares": float(kept["depth_shares"].mean()),
    }


def load_windows(day: str, ticker: str, seconds: int) -> pd.DataFrame:
    """Read a window table written by run()."""
    return pd.read_parquet(windows_path(day, ticker, seconds))


def run() -> dict[str, Any]:
    """Compute the imbalance of every stock on both days, write the window tables and a summary."""
    start_ns, end_ns = analysis_window_ns()
    summary: dict[str, Any] = {
        "window_seconds": list(WINDOW_SECONDS),
        "analysis_window": [clock(start_ns), clock(end_ns)],
        "days": {},
    }
    for day in config.DAYS:
        stocks: dict[str, Any] = {}
        for ticker in config.TICKERS:
            messages, book = regular_session_rows(*load_tables(day, ticker, levels=1))
            time_ns = messages["time_ns"].to_numpy()
            kept = (time_ns >= start_ns) & (time_ns < end_ns)
            by_state = imbalance_by_state(messages, book)
            by_row = imbalance_by_row(book)
            size = np.abs(by_state[kept])
            still = ~moves_a_best_price(messages, book)[kept]
            report: dict[str, Any] = {
                "rows_in_regular_session": int(len(messages)),
                "rows_that_do_not_end_a_message": int((~ends_a_message(messages)).sum()),
                "in_analysis_window": {
                    "rows": int(kept.sum()),
                    "rows_that_change_the_best_quotes": int((by_state[kept] != 0).sum()),
                    "sum_of_imbalance_shares": int(by_state[kept].sum()),
                    # Of the sum of |e_n|, the part from events that leave both best prices where they were:
                    # sizes changing at an unchanged price, which move no mid price when they happen.
                    "sum_of_absolute_imbalance_shares": int(size.sum()),
                    "share_of_absolute_imbalance_at_unchanged_prices": (
                        float(size[still].sum() / size.sum()) if size.sum() else None
                    ),
                    "sum_of_imbalance_by_row_shares": int(by_row[kept].sum()),
                    "rows_where_the_two_measures_differ": int((by_state[kept] != by_row[kept]).sum()),
                    # A message is counted by the time of its last row, which carries its by-state value.
                    "messages_where_the_two_measures_differ": int(
                        (
                            (message_totals(messages, by_state) != message_totals(messages, by_row))
                            & kept[ends_a_message(messages)]
                        ).sum()
                    ),
                },
                "windows": {},
            }
            for seconds in WINDOW_SECONDS:
                windows = window_table(messages, book, seconds)
                write_table(windows, windows_path(day, ticker, seconds))
                report["windows"][f"{seconds}s"] = describe_windows(windows)
            stocks[ticker] = report
        summary["days"][day] = stocks
    write_json(summary_path(), summary)
    return summary


def main() -> None:
    summary = run()
    main_length = f"{WINDOW_SECONDS[0]}s"
    for day, stocks in summary["days"].items():
        print(day)
        for ticker, report in stocks.items():
            windows = report["windows"][main_length]
            print(
                f"  {ticker}: {windows['windows']:,} windows of {main_length}, "
                f"imbalance standard deviation {windows['ofi_standard_deviation_shares']:,.0f} shares, "
                f"no price change in {windows['windows_with_no_price_change']:,}, "
                f"the two measures differ in {windows['windows_where_the_two_measures_differ']:,}"
            )
    print(f"written to {summary_path()}")


if __name__ == "__main__":
    main()
