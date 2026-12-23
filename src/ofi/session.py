"""The part of the trading day that is analysed, and working with rows by time.

Which part of the day
---------------------
Nasdaq's regular session runs from 09:30:00 to 16:00:00. The analysis leaves
out its first and last SESSION_TRIM_MINUTES minutes (30 by default) and runs
on [10:00:00, 15:30:00). The reasons:

* The session opens and closes with an auction (the opening and closing
  "cross"), in which many orders trade at one price in one go. Around each
  auction the displayed book is not an ordinary continuous market.
* In the last minutes before the closing auction Nasdaq publishes how
  unbalanced the auction is, and some of the orders sent then are aimed at it.
  On 27 March 2019 these messages ran from 15:55:00 until the closing auction,
  about one a second (counted from the file itself in
  results/order_books.json). Nasdaq's rules for 21 June 2012 had them start at
  15:50. LOBSTER's files do not hold them, so that day's times cannot be
  measured here. For the opening auction the same messages start at 09:28
  and stop with the auction itself, within about a second of 09:30:00, so
  this is a reason for leaving out the last minutes only.
* The two ends of the session do not look like the middle. In the first half
  hour prices move more than later, and spreads are wider for the stocks whose
  spread is more than one tick. In the last half hour more shares trade and
  more shares wait at the best prices. The same order flow can therefore move
  the price by a different amount at the ends of the day. ofi.profile measures
  each of these on both days: minute by minute in results/session_profile.csv,
  the two half hours against the hours kept in results/session_profile.json,
  and as a picture in figures/session_profile.png.
* LOBSTER's files begin at 09:30:00, so the book before their first row is
  not known.

The study this project tests fits its regression separately in each half hour
of the session. Leaving out exactly the first and the last half hour keeps
that grid: 11 of its 13 half hours remain. The cut was fixed before any
regression was run. The regressions will also be reported for the whole
session, so that the effect of the cut can be seen.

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
import pandas as pd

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
    minutes = config.SESSION_TRIM_MINUTES
    # True and False count as whole numbers in Python (1 and 0), so they are refused by name.
    if isinstance(minutes, bool) or not isinstance(minutes, int) or minutes < 0:
        raise ValueError(f"SESSION_TRIM_MINUTES must be a whole number of minutes, zero or more, not {minutes!r}")
    open_ns, close_ns = regular_hours_ns()
    trim_ns = minutes * 60 * NS
    if open_ns + trim_ns >= close_ns - trim_ns:
        raise ValueError(f"leaving out {minutes} minutes at each end leaves no session")
    return open_ns + trim_ns, close_ns - trim_ns


def whole_nanoseconds(time_ns: np.ndarray, name: str) -> np.ndarray:
    """The times as whole numbers of nanoseconds, or an error if one of them is not a whole number.

    Times stored as whole numbers come back as they are. Times stored as
    floating-point numbers are accepted if every one is a whole number (5.0 is
    taken as 5) and come back as int64. A time with a fraction, a time that is
    not known (NaN) and an infinite time are refused. Cutting a fraction off
    would move a row to another instant, and every comparison with NaN is false, so a
    table holding one could be out of order without being noticed. Anything
    that is not a number is refused as well. `name` says what the times are, for
    the message: "times" or "interval edges".
    """
    array = np.asarray(time_ns)
    if array.dtype.kind in "iu":
        return array
    if array.dtype.kind != "f":
        raise ValueError(f"the {name} must be whole numbers of nanoseconds, not values of type {array.dtype}")
    # NaN is equal to nothing, itself included, so it fails the first test. An infinite time passes
    # it and fails the second, as does every other float64 too large for int64.
    whole = (array == np.floor(array)) & (np.abs(array) < 2.0**63)
    if not bool(whole.all()):
        raise ValueError(f"the {name} must be whole numbers of nanoseconds, not {float(array[~whole][0])}")
    return array.astype(np.int64)


def require_in_time_order(time_ns: np.ndarray) -> None:
    """Raise an error unless the times are whole numbers that never run backwards (equal times are allowed)."""
    times = whole_nanoseconds(time_ns, "times")
    if len(times) > 1 and bool((np.diff(times) < 0).any()):
        raise ValueError("the times are not in order")


def rows_between(time_ns: np.ndarray, start_ns: int, end_ns: int) -> tuple[int, int]:
    """The rows whose time t has start_ns <= t < end_ns, as positions (first, last).

    The rows are first, first + 1, ..., last - 1, so there are last - first of
    them. `time_ns` must be in time order, which is checked first by reading
    every row once. Each end is then found by binary search (repeated halving).
    To cut a table into many intervals, use interval_sums or last_row_before,
    which take all the edges in one call and so check the order only once.

    The end may equal the start, which gives no rows. An end before the start
    is refused: it would give a last position before the first one.
    """
    if end_ns < start_ns:
        raise ValueError(f"the end ({end_ns}) is before the start ({start_ns})")
    require_in_time_order(time_ns)
    # side="left" gives the position of the first row whose time is >= the instant.
    first = int(np.searchsorted(time_ns, start_ns, side="left"))
    last = int(np.searchsorted(time_ns, end_ns, side="left"))
    return first, last


def regular_session_rows(messages: pd.DataFrame, book: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Both tables cut down to the rows stamped inside the regular session [09:30:00, 16:00:00).

    LOBSTER's files hold no other rows. The tables rebuilt here also have the
    hours before and after. Cut like this, the two days are alike: on both,
    nothing is known before the first event of the session.
    """
    if len(messages) != len(book):
        raise ValueError(f"{len(messages)} message rows but {len(book)} order book rows")
    first, last = rows_between(messages["time_ns"].to_numpy(), *regular_hours_ns())
    return messages.iloc[first:last], book.iloc[first:last]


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
    if len(time_ns) != len(values):
        raise ValueError(f"{len(time_ns)} times but {len(values)} values")
    row = last_row_before(time_ns, instants)
    if len(time_ns) == 0:
        return np.full(len(instants), np.nan)
    return np.where(row >= 0, np.asarray(values, dtype=float)[np.maximum(row, 0)], np.nan)


def require_increasing_edges(edges_ns: np.ndarray) -> None:
    """Raise an error unless the edges are at least two whole-number times, each later than the one before."""
    edges = whole_nanoseconds(edges_ns, "interval edges")
    if len(edges) < 2 or bool((np.diff(edges) <= 0).any()):
        raise ValueError("the interval edges must be at least two times in increasing order")


def interval_sums(time_ns: np.ndarray, values: np.ndarray, edges_ns: np.ndarray) -> np.ndarray:
    """Add up `values` over the rows whose time falls in each interval [edges[i], edges[i+1]).

    Each interval is added up on its own, from its own rows only. A value that
    is not known (NaN) therefore makes the sum of its own interval NaN and
    leaves every other interval alone. Values stored as whole numbers are added
    as whole numbers, with no rounding, and the sum is exact as long as it fits
    in the 64 bits of the result. A sum beyond that (past about 9.2e18 for
    int64) wraps round without an error. Values stored as floating-point numbers
    are added in floating point, like any other sum of fractions.

    The times and the edges must be whole numbers of nanoseconds (see
    whole_nanoseconds).

    Example: rows at times [5, 7, 7, 9] with values [1, 2, 3, 4] and edges
    [5, 7, 10] give [1, 9]: the row at 5 is in the first interval, and the two
    rows at 7 and the row at 9 are in the second.
    """
    times = whole_nanoseconds(time_ns, "times")
    amounts = np.asarray(values)
    edges = whole_nanoseconds(edges_ns, "interval edges")
    require_in_time_order(times)
    require_increasing_edges(edges)
    if len(times) != len(amounts):
        raise ValueError(f"{len(times)} times but {len(amounts)} values")
    first = np.searchsorted(times, edges, side="left")  # the first row at or after each edge
    return np.array([amounts[start:end].sum() for start, end in zip(first[:-1], first[1:])])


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

    How it is worked out: the time from the first edge to the last is cut at
    every edge and at every row in between. Between two neighbouring cuts one
    value is in force, for a whole number of nanoseconds. An interval's average
    is  sum(value x nanoseconds) / sum(nanoseconds)  over its own pieces. The
    lengths are whole numbers, so they are exact: a quantity known for a whole
    minute is reported as known for exactly 60 seconds.

    The average itself is a floating-point sum, so its last digit can be
    rounded. It is kept between the smallest and the largest value in force in
    its interval, so the average of a quantity that does not change over an
    interval is that quantity exactly.

    The times and the edges must be whole numbers of nanoseconds (see
    whole_nanoseconds).
    """
    times = whole_nanoseconds(time_ns, "times").astype(np.int64, copy=False)
    edges = whole_nanoseconds(edges_ns, "interval edges").astype(np.int64, copy=False)
    heights = np.asarray(values, dtype=float)
    require_in_time_order(times)
    require_increasing_edges(edges)
    if len(times) != len(heights):
        raise ValueError(f"{len(times)} times but {len(heights)} values")
    intervals = len(edges) - 1
    if len(times) == 0:
        return np.full(intervals, np.nan), np.zeros(intervals)

    # The cuts: every edge, and every row time strictly between the first and
    # the last edge, in order and each instant once.
    cuts = np.union1d(times[(times > edges[0]) & (times < edges[-1])], edges)
    piece_start = cuts[:-1]
    piece_ns = np.diff(cuts)  # the length of each piece, in whole nanoseconds
    # The value that stands during a piece is that of the last row at or before
    # the piece's start: a row stamped exactly at the start counts for the whole
    # piece. (in_force_at answers another question, the value as an instant
    # begins, and so looks strictly before the instant.) side="right" gives the
    # first row after the start. Where no row is that early, nothing is known yet.
    row = np.searchsorted(times, piece_start, side="right") - 1
    height = np.where(row >= 0, heights[np.maximum(row, 0)], np.nan)
    known = ~np.isnan(height)
    interval = np.searchsorted(edges, piece_start, side="right") - 1  # the interval each piece lies in

    # np.bincount adds up the weights of the pieces of each interval.
    ns_known = np.bincount(interval[known], weights=piece_ns[known], minlength=intervals)
    area = np.bincount(interval[known], weights=height[known] * piece_ns[known], minlength=intervals)
    # The smallest and the largest value in force in each interval. Rounding in the sum above can
    # carry the quotient a last digit past one of them, so the average is brought back between the two.
    lowest = np.full(intervals, np.inf)
    highest = np.full(intervals, -np.inf)
    np.minimum.at(lowest, interval[known], height[known])
    np.maximum.at(highest, interval[known], height[known])
    with np.errstate(invalid="ignore", divide="ignore"):
        means = np.where(ns_known > 0, np.clip(area / ns_known, lowest, highest), np.nan)
    return means, ns_known / NS
