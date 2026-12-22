"""The part of the trading day that is analysed, and working with rows by time.

Which part of the day
---------------------
Nasdaq's regular session runs from 09:30:00 to 16:00:00. The analysis leaves
out its first and last SESSION_TRIM_MINUTES minutes (30 by default) and runs
on [10:00:00, 15:30:00). The reasons:

* The session opens and closes with an auction (the opening and closing
  "cross"), in which many orders trade at one price in one go. Around each
  auction the displayed book is not an ordinary continuous market.
* Before each auction Nasdaq publishes how unbalanced it is. Some of the orders
  sent in those minutes are aimed at the auction.
* The two ends of the session do not look like the middle. In the first half
  hour prices move more than later, and spreads are wider for the stocks whose
  spread is more than one tick. In the last half hour more shares trade and
  more shares wait at the best prices. The same order flow can therefore move
  the price by a different amount at the ends of the day. ofi.profile measures
  each of these minute by minute on both days (results/session_profile.json,
  figures/session_profile.png).
* LOBSTER's files begin at 09:30:00, so the book before their first row is
  not known.

The study this project tests fits its regression separately in each half hour
of the session. Leaving out exactly the first and the last half hour keeps
that grid: 11 of its 13 half hours remain. The cut was fixed before any
regression was run. Later steps also report results for the whole session.

Half-open intervals
-------------------
Every interval of time in this project includes its start and excludes its
end, written [start, end). An event stamped exactly 10:00:00.000000000 is
inside [10:00:00, 15:30:00); one stamped exactly 15:30:00.000000000 is not.
Intervals placed end to end then share no instant and leave none out.

The book in force at an instant
-------------------------------
Row i of an order book table is the book straight after event i, and it stays
in force until the next event. So the book in force at the start of an
interval was set by the last event BEFORE the interval, and that row is
needed even though its event lies outside.
"""

from __future__ import annotations

import numpy as np

from ofi import config

NS: int = config.NS_PER_SECOND


def clock(time_ns: int) -> str:
    """A time in nanoseconds after midnight as HH:MM:SS.nnnnnnnnn.

    Example: 34,200,004,241,176 is 09:30:00.004241176.
    """
    seconds, nanoseconds = divmod(int(time_ns), NS)
    return f"{seconds // 3600:02d}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}.{nanoseconds:09d}"


def regular_hours_ns() -> tuple[int, int]:
    """The regular session [09:30:00, 16:00:00), in nanoseconds after midnight."""
    return config.MARKET_OPEN_S * NS, config.MARKET_CLOSE_S * NS


def analysis_window_ns() -> tuple[int, int]:
    """The part of the session that is analysed: [10:00:00, 15:30:00) with the default settings."""
    open_ns, close_ns = regular_hours_ns()
    trim_ns = config.SESSION_TRIM_MINUTES * 60 * NS
    if trim_ns < 0 or open_ns + trim_ns >= close_ns - trim_ns:
        raise ValueError(f"leaving out {config.SESSION_TRIM_MINUTES} minutes at each end leaves no session")
    return open_ns + trim_ns, close_ns - trim_ns


def require_in_time_order(time_ns: np.ndarray) -> None:
    """Raise an error unless the times never run backwards (equal times are allowed)."""
    if len(time_ns) > 1 and bool((np.diff(time_ns) < 0).any()):
        raise ValueError("the times are not in order")


def rows_between(time_ns: np.ndarray, start_ns: int, end_ns: int) -> tuple[int, int]:
    """The rows whose time t has start_ns <= t < end_ns, as positions (first, last).

    The rows are first, first + 1, ..., last - 1, so there are last - first of
    them. `time_ns` must be in time order. Because it is, each end is found by
    binary search (repeated halving) and not by looking at every row.
    """
    require_in_time_order(time_ns)
    # side="left" gives the position of the first row whose time is >= the instant.
    first = int(np.searchsorted(time_ns, start_ns, side="left"))
    last = int(np.searchsorted(time_ns, end_ns, side="left"))
    return first, last


def last_row_before(time_ns: np.ndarray, instants: np.ndarray) -> np.ndarray:
    """For each instant, the position of the last row whose time is strictly before it.

    That row holds the book in force as the instant begins. The result is -1
    where no row is earlier. `time_ns` must be in time order.

    Example: with rows at times [5, 7, 7, 9], the last row before 7 is row 0,
    the last row before 8 is row 2 (the second of the two rows stamped 7), and
    there is no row before 5.
    """
    require_in_time_order(time_ns)
    result: np.ndarray = np.searchsorted(time_ns, instants, side="left") - 1
    return result


def in_force_at(time_ns: np.ndarray, values: np.ndarray, instants: np.ndarray) -> np.ndarray:
    """The value in force as each instant begins: that of the last row strictly before it.

    The result is NaN where no row is earlier, because nothing is known yet.

    Example: a mid price of 100.5 set at time 5 and of 101.0 set at time 9 gives
    100.5 in force at time 9 (the change stamped 9 has not happened as 9 begins)
    and 101.0 in force at time 10.
    """
    row = last_row_before(time_ns, instants)
    if len(time_ns) == 0:
        return np.full(len(instants), np.nan)
    return np.where(row >= 0, np.asarray(values, dtype=float)[np.maximum(row, 0)], np.nan)


def interval_sums(time_ns: np.ndarray, values: np.ndarray, edges_ns: np.ndarray) -> np.ndarray:
    """Add up `values` over the rows whose time falls in each interval [edges[i], edges[i+1]).

    Example: rows at times [5, 7, 7, 9] with values [1, 2, 3, 4] and edges
    [5, 7, 10] give [1, 9]: the row at 5 is in the first interval, and the two
    rows at 7 and the row at 9 are in the second.
    """
    require_in_time_order(time_ns)
    first = np.searchsorted(time_ns, edges_ns, side="left")  # the first row at or after each edge
    running = np.concatenate(([0], np.cumsum(values)))  # the total of the rows before each position
    result: np.ndarray = running[first[1:]] - running[first[:-1]]
    return result


def time_weighted_means(
    time_ns: np.ndarray, values: np.ndarray, edges_ns: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Average a quantity that moves in steps over each interval [edges[i], edges[i+1]).

    `values[i]` is in force from `time_ns[i]` until `time_ns[i + 1]`, and the
    last value stays in force for good. Each value counts in proportion to the
    time it was in force. Before `time_ns[0]` nothing is known, and a value of
    NaN also means "not known".

    Returns two arrays with one entry per interval: the average over the part
    of the interval where the quantity is known (NaN if it is never known
    there), and the length of that part in seconds.

    Worked example: a spread of 2 ticks for 10 seconds and then 4 ticks for 50
    seconds averages (2 x 10 + 4 x 50) / 60 = 220 / 60 = 3.67 ticks over the
    minute. The plain average of the two quotes, 3, would count the short-lived
    one as much as the one that stood five times longer.
    """
    times = np.asarray(time_ns, dtype=np.int64)
    edges = np.asarray(edges_ns, dtype=np.int64)
    require_in_time_order(times)
    if len(edges) < 2 or bool((np.diff(edges) <= 0).any()):
        raise ValueError("the interval edges must be at least two times in increasing order")
    if len(times) != len(values):
        raise ValueError(f"{len(times)} times but {len(values)} values")
    if len(times) == 0:
        return np.full(len(edges) - 1, np.nan), np.zeros(len(edges) - 1)

    known = ~np.isnan(np.asarray(values, dtype=float))
    height = np.where(known, values, 0.0)  # the quantity, with 0 where it is not known
    lasting_s = np.diff(times) / NS  # how long each value but the last stays in force

    # Running totals at each row's own time: the area under the steps so far
    # (value x seconds), and the seconds so far in which the value was known.
    area = np.concatenate(([0.0], np.cumsum(height[:-1] * lasting_s)))
    seconds = np.concatenate(([0.0], np.cumsum(known[:-1] * lasting_s)))

    # The same two totals at each interval edge. The row in force at an edge is
    # the last row at or before it (side="right" finds the first row after it).
    row = np.searchsorted(times, edges, side="right") - 1
    started = row >= 0  # False for an edge that comes before the first row
    row = np.maximum(row, 0)
    since_row_s = (edges - times[row]) / NS
    area_at_edge = np.where(started, area[row] + height[row] * since_row_s, 0.0)
    seconds_at_edge = np.where(started, seconds[row] + known[row] * since_row_s, 0.0)

    area_in_interval = np.diff(area_at_edge)
    seconds_known = np.diff(seconds_at_edge)
    with np.errstate(invalid="ignore", divide="ignore"):
        means = np.where(seconds_known > 0, area_in_interval / seconds_known, np.nan)
    return means, seconds_known
