"""Tests for the session window and for working with rows by time."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from ofi import config
from ofi.session import (
    analysis_window_ns,
    clock,
    in_force_at,
    interval_sums,
    last_row_before,
    regular_hours_ns,
    regular_session_rows,
    require_in_time_order,
    require_increasing_edges,
    rows_between,
    time_weighted_means,
)

S = 10**9  # one second in nanoseconds
NAN = float("nan")


def means(times_s: list[float], values: list[float], edges_s: list[float]) -> tuple[list[float], list[float]]:
    """time_weighted_means with times given in seconds, results as plain lists."""
    averages, seconds = time_weighted_means(
        np.array([round(t * S) for t in times_s], dtype=np.int64),
        np.array(values, dtype=float),
        np.array([round(e * S) for e in edges_s], dtype=np.int64),
    )
    return averages.tolist(), seconds.tolist()


def test_clock_writes_nanoseconds_after_midnight_as_a_time_of_day() -> None:
    assert clock(34_200_004_241_176) == "09:30:00.004241176"  # the first row of LOBSTER's AAPL file
    assert clock(0) == "00:00:00.000000000"
    assert clock(57_599_999_999_999) == "15:59:59.999999999"
    assert clock(np.int64(36_754_716_797_047)) == "10:12:34.716797047"  # 36,754 s = 10 h 12 min 34 s


def test_the_session_and_the_part_of_it_that_is_analysed() -> None:
    assert regular_hours_ns() == (34_200 * S, 57_600 * S)  # 09:30:00 and 16:00:00
    # Thirty minutes (1,800 s) in from each end: 10:00:00 = 36,000 s and 15:30:00 = 55,800 s.
    assert analysis_window_ns() == (36_000 * S, 55_800 * S)
    assert (clock(analysis_window_ns()[0]), clock(analysis_window_ns()[1])) == (
        "10:00:00.000000000",
        "15:30:00.000000000",
    )


def test_the_cut_follows_the_setting(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "SESSION_TRIM_MINUTES", 0)
    assert analysis_window_ns() == regular_hours_ns()
    monkeypatch.setattr(config, "SESSION_TRIM_MINUTES", 5)
    assert analysis_window_ns() == (34_500 * S, 57_300 * S)  # 09:35:00 and 15:55:00
    # The session is 390 minutes long: 194 minutes from each end leave two minutes, 195 leave none.
    monkeypatch.setattr(config, "SESSION_TRIM_MINUTES", 194)
    assert analysis_window_ns() == (45_840 * S, 45_960 * S)
    for too_many in (195, 200, 10**9):
        monkeypatch.setattr(config, "SESSION_TRIM_MINUTES", too_many)
        with pytest.raises(ValueError, match="leaves no session"):
            analysis_window_ns()


def test_a_cut_that_is_not_a_whole_number_of_minutes_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    # A fraction would give edges that are not whole nanoseconds; "not a number" would pass every comparison.
    # True and False are whole numbers to Python (1 and 0) but are not a number of minutes.
    for not_whole_minutes in (-1, 0.5, 30.0, NAN, float("inf"), "30", None, True, False):
        monkeypatch.setattr(config, "SESSION_TRIM_MINUTES", not_whole_minutes)
        with pytest.raises(ValueError, match="whole number of minutes, zero or more"):
            analysis_window_ns()


def test_rows_between_includes_the_start_and_excludes_the_end() -> None:
    times = np.array([5, 7, 7, 9, 12])
    assert rows_between(times, 7, 12) == (1, 4)  # both rows stamped 7 are in; the row stamped 12 is out
    assert rows_between(times, 7, 13) == (1, 5)
    assert rows_between(times, 6, 7) == (1, 1)  # nothing in [6, 7)
    assert rows_between(times, 5, 6) == (0, 1)
    assert rows_between(times, 0, 5) == (0, 0)  # before the first row
    assert rows_between(times, 13, 20) == (5, 5)  # after the last row
    assert rows_between(np.array([], dtype=np.int64), 0, 10) == (0, 0)
    # The count of rows in consecutive intervals adds up: none is counted twice or left out.
    first, middle = rows_between(times, 0, 7), rows_between(times, 7, 9)
    last = rows_between(times, 9, 100)
    assert (first[1] - first[0]) + (middle[1] - middle[0]) + (last[1] - last[0]) == 5


def test_rows_between_refuses_an_end_before_the_start() -> None:
    times = np.array([5, 7, 7, 9])
    # Without the check this would come back as (3, 1): a first row after the last one.
    with pytest.raises(ValueError, match=r"the end \(6\) is before the start \(9\)"):
        rows_between(times, 9, 6)
    assert rows_between(times, 9, 9) == (3, 3)  # an end equal to the start is an empty interval, not an error


def test_regular_session_rows_keeps_the_rows_from_the_open_up_to_the_close() -> None:
    open_ns, close_ns = regular_hours_ns()
    # Before the open, exactly on it, inside, the last nanosecond, exactly on the close, after it.
    times = [open_ns - 1, open_ns, open_ns + 5, close_ns - 1, close_ns, close_ns + 7]
    messages = pd.DataFrame({"time_ns": times, "size": [10, 20, 30, 40, 50, 60]})
    book = pd.DataFrame({"bid_price_1": [1, 2, 3, 4, 5, 6]})
    inside_messages, inside_book = regular_session_rows(messages, book)
    assert inside_messages["size"].tolist() == [20, 30, 40]  # the open is in, the close is out
    assert inside_book["bid_price_1"].tolist() == [2, 3, 4]  # the same rows of the other table
    # A table that lies wholly inside the session, as LOBSTER's do, comes back whole.
    whole_messages, whole_book = regular_session_rows(messages.iloc[1:4], book.iloc[1:4])
    assert (len(whole_messages), len(whole_book)) == (3, 3)
    with pytest.raises(ValueError, match="6 message rows but 5 order book rows"):
        regular_session_rows(messages, book.iloc[:5])


def test_last_row_before_finds_the_book_in_force_as_an_instant_begins() -> None:
    times = np.array([5, 7, 7, 9])
    assert last_row_before(times, np.array([7, 8, 5, 100, 9, 6])).tolist() == [0, 2, -1, 3, 2, 0]
    assert last_row_before(np.array([], dtype=np.int64), np.array([3])).tolist() == [-1]


def test_in_force_at_gives_the_value_set_by_the_last_earlier_row() -> None:
    times = np.array([5, 9, 9, 12])
    mids = np.array([100.5, 100.75, 101.0, 99.5])
    # As 9 begins, the changes stamped 9 have not happened yet. As 10 begins, both have,
    # and the second of them is the one left standing.
    result = in_force_at(times, mids, np.array([9, 10, 12, 13, 5, 0]))
    assert result[:4].tolist() == [100.5, 101.0, 101.0, 99.5]
    assert np.isnan(result[4:]).all()  # nothing is known before the first row
    # A value that is itself "not known" is passed on as such.
    assert np.isnan(in_force_at(times, np.array([np.nan, 1.0, 2.0, 3.0]), np.array([6]))).all()
    # Whole numbers come back as fractions, so that "not known" can be told apart.
    assert in_force_at(times, np.array([1, 2, 3, 4]), np.array([13])).tolist() == [4.0]
    assert np.isnan(in_force_at(np.array([], dtype=np.int64), np.array([]), np.array([3]))).all()


def test_in_force_at_refuses_values_that_do_not_match_the_times() -> None:
    # One value too many would be left out without a word. One too few would fail while looking a row up.
    with pytest.raises(ValueError, match="1 times but 2 values"):
        in_force_at(np.array([5]), np.array([1.0, 2.0]), np.array([10]))
    with pytest.raises(ValueError, match="2 times but 1 values"):
        in_force_at(np.array([5, 9]), np.array([1.0]), np.array([10]))
    with pytest.raises(ValueError, match="0 times but 1 values"):
        in_force_at(np.array([], dtype=np.int64), np.array([1.0]), np.array([10]))


def test_interval_sums_add_up_the_rows_inside_each_interval() -> None:
    times = np.array([5, 7, 7, 9])
    values = np.array([1, 2, 3, 4])
    assert interval_sums(times, values, np.array([5, 7, 10])).tolist() == [1, 9]
    # A row stamped exactly on an edge belongs to the interval that starts there.
    assert interval_sums(times, values, np.array([0, 5, 9, 20])).tolist() == [0, 6, 4]
    # Rows outside every interval are left out, and an interval with no rows gives 0.
    assert interval_sums(times, values, np.array([6, 8])).tolist() == [5]
    assert interval_sums(times, values, np.array([10, 20, 30])).tolist() == [0, 0]
    # True and False add up as 1 and 0: this counts rows.
    assert interval_sums(times, np.array([True, False, True, True]), np.array([0, 8, 10])).tolist() == [2, 1]
    assert interval_sums(np.array([], dtype=np.int64), np.array([], dtype=np.int64), np.array([0, 10])).tolist() == [0]


def test_interval_sums_keep_each_interval_to_itself() -> None:
    times = np.array([5, 7, 7, 9])
    # A value that is not known spoils the sum of its own interval and of no other.
    sums = interval_sums(times, np.array([NAN, 2.0, 3.0, 4.0]), np.array([5, 7, 10]))
    assert math.isnan(sums[0])
    assert sums[1] == 9.0
    # A huge value in one interval costs the next one no digits: 0.3 + 0.3 is 0.6 exactly.
    assert interval_sums(np.array([1, 2, 3]), np.array([1e16, 0.3, 0.3]), np.array([0, 2, 4])).tolist() == [1e16, 0.6]
    # Whole numbers stay whole numbers, however large: 2**62 + 1 is not a number that 64-bit floating point can hold.
    big = interval_sums(np.array([1, 2]), np.array([2**62, 1], dtype=np.int64), np.array([0, 5]))
    assert big.dtype == np.int64
    assert big.tolist() == [2**62 + 1]


def test_interval_sums_refuse_bad_edges_and_tables_that_do_not_match() -> None:
    times = np.array([5, 7, 7, 9])
    values = np.array([1, 2, 3, 4])
    for edges in ([10, 5], [5], [], [5, 5], [0, 7, 7]):
        with pytest.raises(ValueError, match="increasing order"):
            interval_sums(times, values, np.array(edges, dtype=np.int64))
    with pytest.raises(ValueError, match="4 times but 5 values"):
        interval_sums(times, np.array([1, 2, 3, 4, 5]), np.array([0, 10]))


def test_times_that_run_backwards_are_refused() -> None:
    backwards = np.array([5, 9, 7])
    with pytest.raises(ValueError, match="not in order"):
        in_force_at(backwards, np.array([1.0, 2.0, 3.0]), np.array([6]))
    with pytest.raises(ValueError, match="not in order"):
        interval_sums(backwards, np.array([1, 2, 3]), np.array([0, 10]))
    with pytest.raises(ValueError, match="not in order"):
        rows_between(backwards, 0, 10)
    with pytest.raises(ValueError, match="not in order"):
        rows_between(np.array([9, 5]), 0, 10)  # two rows are enough to be out of order
    with pytest.raises(ValueError, match="not in order"):
        last_row_before(backwards, np.array([6]))
    with pytest.raises(ValueError, match="not in order"):
        time_weighted_means(backwards, np.array([1.0, 2.0, 3.0]), np.array([0, 10]))


def test_times_that_are_not_whole_numbers_are_refused() -> None:
    values = np.array([1.0, 3.0])
    edges = np.array([0, 4])
    # A fraction: cut off, the row stamped 1.9 would be taken for a row stamped 1.
    with pytest.raises(ValueError, match="the times must be whole numbers of nanoseconds, not 1.9"):
        time_weighted_means(np.array([0.0, 1.9]), values, edges)
    with pytest.raises(ValueError, match="the times must be whole numbers of nanoseconds, not 1.9"):
        interval_sums(np.array([0.0, 1.9]), values, edges)
    with pytest.raises(ValueError, match="the times must be whole numbers of nanoseconds, not 1.9"):
        require_in_time_order(np.array([0.0, 1.9]))
    # Every comparison with a time that is not known is false, so 0.5 after 1.0 would not be noticed.
    hidden_disorder = np.array([1.0, NAN, 0.5])
    amounts = np.array([1, 2, 4])
    with pytest.raises(ValueError, match="the times must be whole numbers of nanoseconds, not nan"):
        interval_sums(hidden_disorder, amounts, np.array([0, 2]))
    with pytest.raises(ValueError, match="the times must be whole numbers of nanoseconds, not nan"):
        time_weighted_means(hidden_disorder, amounts, np.array([0, 2]))
    with pytest.raises(ValueError, match="the times must be whole numbers of nanoseconds, not nan"):
        require_in_time_order(hidden_disorder)
    # The functions that check the order through require_in_time_order refuse them too.
    with pytest.raises(ValueError, match="the times must be whole numbers"):
        rows_between(np.array([0.0, 1.9]), 0, 4)
    with pytest.raises(ValueError, match="the times must be whole numbers"):
        last_row_before(hidden_disorder, np.array([1]))
    # Times too large for a 64-bit whole number, endless ones and things that are not numbers.
    for bad in (np.array([0.0, 1e19]), np.array([0.0, float("inf")]), np.array(["5", "7"]), np.array([True, True])):
        with pytest.raises(ValueError, match="the times must be whole numbers of nanoseconds"):
            require_in_time_order(bad)
        with pytest.raises(ValueError, match="the times must be whole numbers of nanoseconds"):
            interval_sums(bad, values, edges)
        with pytest.raises(ValueError, match="the times must be whole numbers of nanoseconds"):
            time_weighted_means(bad, values, edges)


def test_edges_that_are_not_whole_numbers_are_refused() -> None:
    times = np.array([0, 1])
    values = np.array([1.0, 3.0])
    for bad_edges in ([0, 2.5], [0, NAN], [0, NAN, 4], [0, float("inf")]):
        with pytest.raises(ValueError, match="the interval edges must be whole numbers of nanoseconds"):
            time_weighted_means(times, values, np.array(bad_edges))
        with pytest.raises(ValueError, match="the interval edges must be whole numbers of nanoseconds"):
            interval_sums(times, values, np.array(bad_edges))
        with pytest.raises(ValueError, match="the interval edges must be whole numbers of nanoseconds"):
            require_increasing_edges(np.array(bad_edges))


def test_whole_numbers_stored_as_fractions_are_taken_as_times() -> None:
    # 5.0 is the whole number 5, whichever way it is stored: the answers are those of the same table in int64.
    float_times = np.array([0.0, 1.0, 3.0])
    whole_times = np.array([0, 1, 3], dtype=np.int64)
    values = np.array([1.0, 3.0, 5.0])
    require_in_time_order(float_times)
    assert interval_sums(float_times, values, np.array([0.0, 2.0, 4.0])).tolist() == [4.0, 5.0]
    for edges in (np.array([0.0, 2.0, 4.0]), np.array([0, 2, 4])):
        averages, seconds = time_weighted_means(float_times, values, edges)
        expected, expected_seconds = time_weighted_means(whole_times, values, np.array([0, 2, 4], dtype=np.int64))
        assert averages.tolist() == expected.tolist() == [2.0, 4.0]  # (1 + 3) / 2 and (3 + 5) / 2
        assert seconds.tolist() == expected_seconds.tolist()
    # The order is still checked.
    with pytest.raises(ValueError, match="not in order"):
        require_in_time_order(np.array([1.0, 0.0]))
    # A list with nothing in it is stored as fractions by numpy, and is a table with no rows.
    require_in_time_order(np.array([]))
    assert interval_sums(np.array([]), np.array([]), np.array([0, 10])).tolist() == [0.0]


def test_the_average_of_a_quantity_that_does_not_change_is_that_quantity() -> None:
    # value x nanoseconds is beyond 2**53 in each of these, so the products are rounded before they are
    # added up. Divided again, the sum comes out a last digit away from the value that stood throughout.
    averages, seconds = time_weighted_means(np.array([0]), np.array([5_182_163.0]), np.array([0, 2_010_856_567]))
    assert averages.tolist() == [5_182_163.0]
    assert seconds.tolist() == [2.010856567]
    ten = 36_000 * S  # 10:00:00
    half_hour = np.array([ten, ten + 1_800 * S], dtype=np.int64)
    # A depth set at 09:30:00 and restated five times inside [10:00:00, 10:30:00), at these nanoseconds
    # after 10:00:00. One case lands below the value without the correction and one above it.
    cases = [
        (16_224.5, [535_925_287_457, 1_152_340_795_478, 1_263_071_949_632, 1_534_075_416_987, 1_744_823_706_232]),
        (16_987.5, [59_760_801_092, 574_861_820_151, 1_162_897_369_131, 1_196_964_725_990, 1_529_399_244_707]),
    ]
    for depth, restated_at in cases:
        times = np.array([34_200 * S] + [ten + after for after in restated_at], dtype=np.int64)
        averages, seconds = time_weighted_means(times, np.full(6, depth), half_hour)
        assert averages.tolist() == [depth]
        assert seconds.tolist() == [1_800.0]


def test_an_average_stays_between_the_values_of_its_own_interval() -> None:
    # The first interval holds 5,182,163 throughout and the second holds 2. The limits are those of each
    # interval's own values: the 2 of the second interval must not widen the range allowed in the first.
    end = 2_010_856_567
    averages, _ = time_weighted_means(np.array([0, end]), np.array([5_182_163.0, 2.0]), np.array([0, end, end + S]))
    assert averages.tolist() == [5_182_163.0, 2.0]
    # Values that are not known take no part in the limits, and an interval with none known stays not known.
    averages, seconds = time_weighted_means(
        np.array([0, end, end + S]), np.array([5_182_163.0, NAN, 7.0]), np.array([0, end, end + S, end + 2 * S])
    )
    assert averages[0] == 5_182_163.0
    assert math.isnan(averages[1])
    assert averages[2] == 7.0
    assert seconds.tolist() == [2.010856567, 0.0, 1.0]


def test_time_weighted_mean_worked_example() -> None:
    # 2 ticks for 10 s, then 4 ticks for 50 s: (2 x 10 + 4 x 50) / 60 = 220 / 60.
    averages, seconds = means([0, 10], [2, 4], [0, 60])
    assert averages == pytest.approx([220 / 60])
    assert seconds == pytest.approx([60])
    assert not math.isclose(averages[0], 3.0)  # not the plain average of the two quotes


def test_time_weighted_means_over_several_intervals() -> None:
    # The value is 2 from 0 s, 4 from 10 s and 6 from 70 s.
    #   [0, 60):    2 for 10 s and 4 for 50 s -> 220 / 60
    #   [60, 120):  4 for 10 s and 6 for 50 s -> 340 / 60
    #   [120, 180): 6 throughout (the last value stays in force)
    averages, seconds = means([0, 10, 70], [2, 4, 6], [0, 60, 120, 180])
    assert averages == pytest.approx([220 / 60, 340 / 60, 6])
    assert seconds == pytest.approx([60, 60, 60])


def test_an_edge_that_falls_on_a_row_starts_with_that_row() -> None:
    # The value changes from 2 to 8 exactly at 60 s: the first minute is all 2, the second all 8.
    averages, _ = means([0, 60], [2, 8], [0, 60, 120])
    assert averages == pytest.approx([2, 8])


def test_nothing_is_known_before_the_first_row() -> None:
    # The first row comes 30 s into the minute: the average covers the 30 s that are known.
    averages, seconds = means([30], [5], [0, 60])
    assert averages == pytest.approx([5])
    assert seconds == pytest.approx([30])
    # An interval that ends before the first row is not known at all.
    averages, seconds = means([30], [5], [0, 10, 20])
    assert all(math.isnan(value) for value in averages)
    assert seconds == [0.0, 0.0]


def test_a_stretch_with_no_quote_is_left_out_of_the_average() -> None:
    # 1 for 20 s, unknown for 20 s, 3 for 20 s: (1 x 20 + 3 x 20) / 40 = 2 over the 40 s known.
    averages, seconds = means([0, 20, 40], [1, NAN, 3], [0, 60])
    assert averages == pytest.approx([2])
    assert seconds == pytest.approx([40])
    # Never known in the interval: no average, and exactly zero seconds.
    averages, seconds = means([0, 20], [NAN, NAN], [0, 60])
    assert math.isnan(averages[0])
    assert seconds == [0.0]


def test_a_row_replaced_at_the_same_instant_carries_no_weight() -> None:
    # Three rows share the time 10 s. Only the last of them stays in force, so 999 never counts.
    averages, _ = means([0, 10, 10, 10], [2, 999, 999, 4], [0, 60])
    assert averages == pytest.approx([220 / 60])


def test_tied_rows_on_an_edge_hand_over_to_the_last_of_them() -> None:
    # Two rows are stamped exactly 60 s. The minute that starts there is all 8 (the last of the
    # two), and neither row counts in the minute that ends there.
    averages, seconds = means([0, 60, 60], [2, 999, 8], [0, 60, 120])
    assert averages == [2.0, 8.0]
    assert seconds == [60.0, 60.0]


def test_time_weighted_means_are_exact_at_real_times_of_day() -> None:
    # Real time stamps are about 3.6e13 nanoseconds, and a book has a long history before the
    # interval asked about. Neither may cost the answer a single digit.
    ten = 36_000 * S  # 10:00:00
    #   04:00:00   a spread of 19,999,998 ticks, which stands for five and a half hours
    #   09:30:00   1 tick
    #   then, in the minute from 10:00:00: 1 tick restated 0.123456789 s in, 2 ticks from 15 s in,
    #   1 tick again from 45 s in.
    times = np.array([14_400 * S, 34_200 * S, ten + 123_456_789, ten + 15 * S, ten + 45 * S], dtype=np.int64)
    spreads = np.array([19_999_998.0, 1.0, 1.0, 2.0, 1.0])
    edges = np.array([ten - 60 * S, ten, ten + 60 * S, ten + 120 * S], dtype=np.int64)
    averages, seconds = time_weighted_means(times, spreads, edges)
    # 09:59: 1 tick throughout. 10:00: (1 x 15 + 2 x 30 + 1 x 15) / 60 = 90 / 60 = 1.5. 10:01: 1 tick.
    assert averages.tolist() == [1.0, 1.5, 1.0]
    assert seconds.tolist() == [60.0, 60.0, 60.0]  # exactly: lengths are counted in whole nanoseconds
    # A first row that comes 5,742,728 ns into its minute leaves 59,994,257,272 ns known.
    late = np.array([34_200 * S + 5_742_728], dtype=np.int64)
    averages, seconds = time_weighted_means(late, np.array([1.0]), np.array([34_200 * S, 34_260 * S], dtype=np.int64))
    assert averages.tolist() == [1.0]
    assert seconds.tolist() == [59_994_257_272 / S]


def test_time_weighted_means_with_no_rows_or_bad_edges() -> None:
    averages, seconds = means([], [], [0, 60, 120])
    assert all(math.isnan(value) for value in averages)
    assert seconds == [0.0, 0.0]
    for edges in ([0], [], [0, 0], [60, 0], [0, 60, 60]):
        with pytest.raises(ValueError, match="increasing order"):
            means([0], [1], edges)
    with pytest.raises(ValueError, match="2 times but 1 values"):
        time_weighted_means(np.array([0, 1]), np.array([1.0]), np.array([0, 10]))
