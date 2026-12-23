"""Tests for the regressions, on made-up windows in which the right answer is known.

The session here runs from 10:00 to 12:00 with 30 minutes left out at each
end, so the hours kept are 10:30 to 11:30: two half hours, 360 windows of ten
seconds.
"""

from __future__ import annotations

import json
import math
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from ofi import config, imbalance, regressions, stats
from ofi.files import write_table

SECOND = 10**9
TEN = 36_000 * SECOND  # 10:00:00
KEPT_START, KEPT_END = TEN + 1_800 * SECOND, TEN + 5_400 * SECOND  # 10:30 and 11:30
HALF_HOUR = 1_800 * SECOND

# Two days of three stocks: (ticker, seed, constant c, depth before 11:00 and from 11:00), with slope = c / depth.
# On the first day the deeper stock has the larger constant; on the second all three share one.
TWO_DAYS: dict[str, tuple[tuple[str, int, float, tuple[float, float]], ...]] = {
    "2019-03-27": (("AAA", 100, 1.0, (200.0, 400.0)), ("BBB", 200, 4.0, (500.0, 800.0)),
                   ("CCC", 300, 16.0, (1_000.0, 1_500.0))),
    "2012-06-21": (("AAA", 400, 3.0, (300.0, 450.0)), ("BBB", 500, 3.0, (600.0, 1_200.0)),
                   ("CCC", 600, 3.0, (2_000.0, 2_500.0))),
}


def made_up_windows(seconds: int, seed: int, slope: float = 0.002, carry: float = 0.0) -> pd.DataFrame:
    """Windows over 10:00-12:00 with price change = slope * imbalance + carry * last imbalance + noise."""
    generator = np.random.default_rng(seed)
    count = 7_200 // seconds
    start = TEN + seconds * SECOND * np.arange(count)
    ofi = generator.integers(-2_000, 2_001, count)
    before = np.concatenate([[0], ofi[:-1]])
    change = np.round(2 * (slope * ofi + carry * before + generator.normal(0, 0.5, count))) / 2
    change[0] = np.nan  # as in the real tables: nothing is known before the first window
    return pd.DataFrame(
        {
            "start_ns": start,
            "end_ns": start + seconds * SECOND,
            "in_analysis_window": (start >= KEPT_START) & (start + seconds * SECOND <= KEPT_END),
            "ofi": ofi,
            "ofi_by_row": ofi + generator.integers(-50, 51, count),
            "mid_start_ticks": 10_000.0,
            "mid_change_ticks": change,
            "depth_shares": generator.uniform(400, 600, count),
        }
    )


@pytest.fixture
def short_project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(config, "TICKERS", ("AAA", "BBB", "CCC"))
    monkeypatch.setattr(config, "DAYS", ("2019-03-27",))
    monkeypatch.setattr(config, "PROCESSED_DIR", tmp_path / "processed")
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(config, "MARKET_OPEN_S", 36_000)  # 10:00:00
    monkeypatch.setattr(config, "MARKET_CLOSE_S", 43_200)  # 12:00:00
    monkeypatch.setattr(regressions, "BOOTSTRAP_DRAWS", 200)
    monkeypatch.setattr(regressions, "TRIM_MINUTES", (0, 30))
    return tmp_path


def save_stock(ticker: str, seed: int, slope: float, depth: float, day: str = "2019-03-27") -> None:
    for seconds in imbalance.WINDOW_SECONDS:
        table = made_up_windows(seconds, seed + seconds, slope=slope)
        table["depth_shares"] = depth
        write_table(table, imbalance.windows_path(day, ticker, seconds))


def save_stock_by_half_hour(day: str, ticker: str, seed: int, constant: float, depths: tuple[float, float]) -> None:
    """A stock whose depth is depths[0] before 11:00 and depths[1] from 11:00, with slope = constant / depth."""
    for seconds in imbalance.WINDOW_SECONDS:
        table = made_up_windows(seconds, seed + seconds, slope=0.0)
        table["depth_shares"] = np.where(table["start_ns"] >= TEN + 3_600 * SECOND, depths[1], depths[0])
        table["mid_change_ticks"] += constant / table["depth_shares"] * table["ofi"]
        write_table(table, imbalance.windows_path(day, ticker, seconds))


@pytest.fixture
def two_days(short_project: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """The results of run() on the stocks of TWO_DAYS."""
    monkeypatch.setattr(config, "DAYS", tuple(TWO_DAYS))
    for day, stocks in TWO_DAYS.items():
        for ticker, seed, constant, depths in stocks:
            save_stock_by_half_hour(day, ticker, seed, constant, depths)
    return regressions.run()


def patterned_windows(start_ns: int, count: int, slope: float, wobble: float, depth: float) -> pd.DataFrame:
    """Ten-second windows from start_ns on, in which the fitted line can be worked out by hand.

    The imbalance repeats -200, -100, 100, 200 and the price change is
    slope * imbalance + wobble * (1, -1, -1, 1). Over whole rounds of four the
    imbalance has mean 0 and squares summing to 100,000 a round, and the
    wobble has mean 0, squares summing to 4 * wobble^2 a round, and no
    relation to the imbalance (-200 + 100 - 100 + 200 = 0). So the fitted
    slope is `slope` and R squared is
    100,000 * slope^2 / (100,000 * slope^2 + 4 * wobble^2).
    """
    position = np.arange(count) % 4
    imbalance_shares = np.array([-200, -100, 100, 200])[position]
    start = start_ns + 10 * SECOND * np.arange(count)
    return pd.DataFrame(
        {
            "start_ns": start,
            "end_ns": start + 10 * SECOND,
            "ofi": imbalance_shares,
            "mid_change_ticks": slope * imbalance_shares + wobble * np.array([1.0, -1.0, -1.0, 1.0])[position],
            "depth_shares": depth,
        }
    )


def seven_half_hours() -> pd.DataFrame:
    """Windows from 10:00 to 13:30 whose half hours each have their own line and depth (see the test below)."""
    return pd.concat(
        [
            patterned_windows(TEN, 180, slope=0.01, wobble=0.0, depth=100.0),
            patterned_windows(TEN + HALF_HOUR, 180, slope=0.02, wobble=1.0, depth=300.0),
            patterned_windows(TEN + 2 * HALF_HOUR, 180, slope=0.06, wobble=6.0, depth=800.0),
            patterned_windows(TEN + 3 * HALF_HOUR, 180, slope=0.0, wobble=1.0, depth=50.0),
            patterned_windows(TEN + 4 * HALF_HOUR, 180, slope=-0.01, wobble=0.0, depth=70.0),
            patterned_windows(TEN + 5 * HALF_HOUR, 28, slope=0.03, wobble=0.0, depth=60.0),
            patterned_windows(TEN + 6 * HALF_HOUR, 60, slope=0.05, wobble=0.0, depth=20.0),
            # From 13:10, after the end of the stretch asked for: a very different line and depth.
            patterned_windows(TEN + 6 * HALF_HOUR + 600 * SECOND, 120, slope=-1.0, wobble=0.0, depth=9_999.0),
        ],
        ignore_index=True,
    )


def test_windows_between_keeps_whole_windows_with_a_known_price_change() -> None:
    table = made_up_windows(10, seed=1)
    kept = regressions.windows_between(table, KEPT_START, KEPT_END)
    assert len(kept) == 360
    assert kept["start_ns"].iloc[0] == KEPT_START and kept["end_ns"].iloc[-1] == KEPT_END
    # A stretch that starts mid-window leaves that window out. The first window of the day has no price change.
    assert len(regressions.windows_between(table, KEPT_START + SECOND, KEPT_END)) == 359
    assert len(regressions.windows_between(table, TEN, TEN + 100 * SECOND)) == 9


def test_a_window_that_runs_past_the_end_of_the_stretch_is_left_out() -> None:
    table = made_up_windows(10, seed=1)
    # The stretch ends at 11:29:59, in the middle of the window from 11:29:50 to 11:30:00.
    kept = regressions.windows_between(table, KEPT_START, KEPT_END - SECOND)
    assert len(kept) == 359
    assert kept["end_ns"].iloc[-1] == KEPT_END - 10 * SECOND
    # A stretch that ends one second into the next window takes in no more than the 360 whole windows.
    assert len(regressions.windows_between(table, KEPT_START, KEPT_END + SECOND)) == 360


def test_the_line_report_is_built_from_the_statistics() -> None:
    table = regressions.windows_between(made_up_windows(10, seed=2), KEPT_START, KEPT_END)
    x, y = table["ofi"].to_numpy(), table["mid_change_ticks"].to_numpy()
    report = regressions.line_report(x, y, 10)
    fit = stats.ols(x, y)
    assert report["windows"] == 360 and report["newey_west_lags"] == stats.newey_west_lags(360) == 5
    assert report["slope_ticks_per_share"] == fit.slope and report["r_squared"] == fit.r_squared
    assert report["slope_ticks_per_share"] == pytest.approx(0.002, rel=0.05)  # the slope that was planted
    intercept_error, slope_error = stats.hac_standard_errors(x, fit.residuals, 5)
    assert report["slope_standard_error"] == slope_error
    assert report["slope_interval_95"] == list(stats.interval_95(fit.slope, slope_error))
    assert report["intercept_interval_95"] == list(stats.interval_95(fit.intercept, intercept_error))
    assert report["slope_over_standard_error"] == fit.slope / slope_error
    # Blocks of five minutes are 30 windows of ten seconds.
    assert report["bootstrap_block_windows"] == 30
    expected = stats.block_bootstrap_r_squared(x, y, 30, regressions.BOOTSTRAP_DRAWS, regressions.BOOTSTRAP_SEED)
    assert report["r_squared_interval_95"] == list(expected)
    assert expected[0] < fit.r_squared < expected[1]


@pytest.mark.parametrize(("seconds", "block"), [(1, 300), (10, 30), (60, 5), (600, 1)])
def test_the_bootstrap_block_is_five_minutes_of_windows(seconds: int, block: int) -> None:
    generator = np.random.default_rng(3)
    x = generator.normal(0, 1, 400)
    report = regressions.line_report(x, x + generator.normal(0, 1, 400), seconds)
    assert report["bootstrap_block_windows"] == block


def test_the_same_window_report_adds_depth_and_can_use_the_other_measure() -> None:
    table = regressions.windows_between(made_up_windows(10, seed=4), KEPT_START, KEPT_END)
    report = regressions.same_window(table, 10)
    assert report["average_depth_shares"] == float(table["depth_shares"].mean())
    assert report["slope_times_average_depth"] == report["slope_ticks_per_share"] * report["average_depth_shares"]
    other = regressions.same_window(table, 10, column="ofi_by_row")
    assert other["slope_ticks_per_share"] == stats.ols(table["ofi_by_row"], table["mid_change_ticks"]).slope
    assert other["slope_ticks_per_share"] != report["slope_ticks_per_share"]


def test_each_half_hour_gets_its_own_line() -> None:
    table = made_up_windows(10, seed=5, slope=0.002)
    second_half = table["start_ns"] >= TEN + 3_600 * SECOND
    table.loc[second_half, "mid_change_ticks"] = 0.006 * table.loc[second_half, "ofi"]  # an exact, steeper line
    report = regressions.half_hours(table, KEPT_START, KEPT_END)
    first, second = report["half_hours"]
    assert (first["start"], second["start"]) == ("10:30", "11:00")
    assert first["windows"] == second["windows"] == 180
    assert first["slope_ticks_per_share"] == pytest.approx(0.002, rel=0.05)
    assert second["slope_ticks_per_share"] == pytest.approx(0.006) and second["r_squared"] == pytest.approx(1.0)
    assert report["half_hours_fitted"] == 2 and report["half_hours_with_slope_above_zero"] == 2
    both = (first["slope_ticks_per_share"] + second["slope_ticks_per_share"]) / 2
    assert report["average_slope_ticks_per_share"] == pytest.approx(both)
    assert report["average_r_squared"] == pytest.approx((first["r_squared"] + second["r_squared"]) / 2)


def test_a_half_hour_in_which_nothing_moves_is_listed_but_not_fitted() -> None:
    table = made_up_windows(10, seed=6)
    table.loc[table["start_ns"] >= TEN + 3_600 * SECOND, "mid_change_ticks"] = 0.0
    report = regressions.half_hours(table, KEPT_START, KEPT_END)
    assert report["half_hours_fitted"] == 1
    assert "slope_ticks_per_share" not in report["half_hours"][1] and report["half_hours"][1]["windows"] == 180
    assert report["average_slope_ticks_per_share"] == report["half_hours"][0]["slope_ticks_per_share"]


def test_a_falling_line_is_counted_as_not_above_zero() -> None:
    table = made_up_windows(10, seed=7, slope=-0.002)
    assert regressions.half_hours(table, KEPT_START, KEPT_END)["half_hours_with_slope_above_zero"] == 0


def test_the_hours_kept_are_cut_in_the_middle() -> None:
    assert regressions.split_in_two(KEPT_START, KEPT_END) == TEN + 3_600 * SECOND
    with pytest.raises(ValueError, match="two halves of whole seconds"):
        regressions.split_in_two(0, 3 * SECOND)


def test_fit_then_test_by_hand() -> None:
    first = (np.array([1.0, 2.0, 3.0, 4.0]), np.array([2.0, 2.0, 4.0, 4.0]))  # the line y = 1 + 0.8 x, mean of y 3
    second = (np.array([5.0, 6.0, 7.0]), np.array([5.0, 7.0, 6.0]))
    report = regressions.fit_then_test(first, second)
    assert report["first_half"] == {"windows": 4, "intercept_ticks": pytest.approx(1.0),
                                    "slope_ticks_per_share": pytest.approx(0.8), "r_squared": pytest.approx(0.8)}
    # The line says 5, 5.8, 6.6: misses 0, 1.2, -0.6, squared 1.8. The benchmark 3 misses by 2, 4, 3: squared 29.
    assert report["second_half"]["r_squared_out_of_sample"] == pytest.approx(1 - 1.8 / 29)
    assert report["second_half"]["windows"] == 3
    assert report["second_half"]["slope_ticks_per_share_fitted_there"] == pytest.approx(0.5)
    assert report["second_half"]["r_squared_fitted_there"] == pytest.approx(0.25)


def test_pairs_one_window_ahead_skip_a_gap() -> None:
    table = made_up_windows(10, seed=8).iloc[1:8].reset_index(drop=True)  # seven windows in a row
    x, y, start = regressions.pairs(table, 0)
    assert (x.tolist(), y.tolist()) == (table["ofi"].tolist(), table["mid_change_ticks"].tolist())
    x, y, start = regressions.pairs(table, 1)
    assert x.tolist() == table["ofi"].tolist()[:-1]
    assert y.tolist() == table["mid_change_ticks"].tolist()[1:]
    assert start.tolist() == table["start_ns"].tolist()[1:]
    # With the fourth window missing, the third and the fifth do not follow each other.
    gapped = table.drop(index=3).reset_index(drop=True)
    x, y, start = regressions.pairs(gapped, 1)
    assert x.tolist() == [table["ofi"][k] for k in (0, 1, 4, 5)]
    assert y.tolist() == [table["mid_change_ticks"][k] for k in (1, 2, 5, 6)]


def test_a_planted_carry_over_is_found_one_window_ahead_and_only_there() -> None:
    table = made_up_windows(10, seed=9, slope=0.0, carry=0.003)
    kept = regressions.windows_between(table, KEPT_START, KEPT_END)
    middle = regressions.split_in_two(KEPT_START, KEPT_END)
    ahead = regressions.in_and_out_of_sample(kept, 10, 1, middle)
    assert ahead["windows"] == 359  # 360 windows make 359 pairs
    assert ahead["slope_ticks_per_share"] == pytest.approx(0.003, rel=0.05)
    assert ahead["correlation"] == pytest.approx(math.sqrt(ahead["r_squared"]))
    halves = ahead["fitted_on_first_half"]
    # The pair belongs to the half in which its price change happens: 179 before 11:00, 180 from 11:00.
    assert (halves["first_half"]["windows"], halves["second_half"]["windows"]) == (179, 180)
    assert halves["second_half"]["r_squared_out_of_sample"] > 0.8
    same = regressions.in_and_out_of_sample(kept, 10, 0, middle)
    assert same["windows"] == 360 and same["r_squared"] < 0.05
    assert same["fitted_on_first_half"]["first_half"]["windows"] == 180


def test_with_nothing_carried_over_the_forecast_is_no_better_than_the_benchmark() -> None:
    kept = regressions.windows_between(made_up_windows(10, seed=10), KEPT_START, KEPT_END)
    ahead = regressions.in_and_out_of_sample(kept, 10, 1, regressions.split_in_two(KEPT_START, KEPT_END))
    assert ahead["r_squared"] < 0.02
    assert ahead["fitted_on_first_half"]["second_half"]["r_squared_out_of_sample"] < 0.02
    low, high = ahead["slope_interval_95"]
    assert low < 0 < high


def test_an_exact_depth_law_is_recovered() -> None:
    depth = [50.0, 200.0, 1_000.0, 5_000.0]
    report = regressions.depth_relation(depth, [0.5 / value for value in depth])
    assert (report["lam"], report["c"]) == pytest.approx((1.0, 0.5))
    assert report["points"] == 4 and report["points_with_slope_not_above_zero"] == 0
    assert report["rank_correlation"] == pytest.approx(-1.0)
    assert report["interval_holds_lam_1"] and not report["interval_holds_lam_0"]


def test_slopes_not_above_zero_are_left_out_of_the_law_and_counted() -> None:
    depth = [50.0, 100.0, 200.0, 1_000.0, 5_000.0]
    slope = [0.01, -0.001, 0.0025, 0.0005, 0.0001]
    report = regressions.depth_relation(depth, slope)
    assert report["points"] == 5 and report["points_with_slope_not_above_zero"] == 1
    law = stats.power_law(np.array([50.0, 200.0, 1_000.0, 5_000.0]), np.array([0.01, 0.0025, 0.0005, 0.0001]))
    assert report["lam"] == pytest.approx(law.lam) and report["lam_interval_95"] == pytest.approx(law.lam_interval)
    # With fewer than three usable points there is no law to fit, only the rank correlation.
    few = regressions.depth_relation([50.0, 100.0, 200.0], [0.01, -0.001, 0.002])
    assert "lam" not in few and few["points_with_slope_not_above_zero"] == 1


def test_run_fits_every_stock_and_the_depth_law(short_project: Path) -> None:
    # Three stocks whose planted slopes are exactly 1 / depth.
    for ticker, seed, depth in (("AAA", 100, 250.0), ("BBB", 200, 500.0), ("CCC", 300, 1_000.0)):
        save_stock(ticker, seed, slope=1 / depth, depth=depth)
    summary = regressions.run()
    assert json.loads(regressions.summary_path().read_text()) == summary
    assert summary["analysis_window"] == ["10:30:00.000000000", "11:30:00.000000000"]
    assert summary["first_half_ends"] == "11:00:00.000000000"
    day = summary["days"]["2019-03-27"]
    assert list(day["stocks"]) == ["AAA", "BBB", "CCC"]
    for ticker, depth in (("AAA", 250.0), ("BBB", 500.0), ("CCC", 1_000.0)):
        lengths = day["stocks"][ticker]["windows"]
        assert list(lengths) == ["10s", "1s", "60s"]
        same = lengths["10s"]["same_window"]
        assert same["windows"] == 360 and same["average_depth_shares"] == depth
        assert same["slope_times_average_depth"] == pytest.approx(1.0, rel=0.05)
        assert lengths["1s"]["same_window"]["windows"] == 3_600 and lengths["60s"]["same_window"]["windows"] == 60
        assert lengths["10s"]["by_half_hour"]["half_hours_fitted"] == 2
        assert lengths["10s"]["next_window"]["windows"] == 359
        # The checks on the choices made are run for the main window length only.
        assert "imbalance_row_by_row" in lengths["10s"] and "imbalance_row_by_row" not in lengths["60s"]
        cuts = lengths["10s"]["other_cuts_of_the_session"]
        assert list(cuts) == ["0", "30"]
        assert cuts["0"]["windows"] == 719  # all 720 windows but the first, whose price change is not known
        assert cuts["30"]["slope_ticks_per_share"] == same["slope_ticks_per_share"]
    across = day["depth_relation"]["across_stocks"]
    assert across["points"] == 3 and across["lam"] == pytest.approx(1.0, abs=0.1)
    assert day["depth_relation"]["across_half_hours_of_all_stocks"]["points"] == 6
    # With one day, the relation over both days is the same as that day's.
    assert summary["depth_relation_both_days"]["across_stocks"] == across


def test_main_prints_one_line_for_each_stock(short_project: Path, capsys: pytest.CaptureFixture[str]) -> None:
    for ticker, seed, depth in (("AAA", 100, 250.0), ("BBB", 200, 500.0), ("CCC", 300, 1_000.0)):
        save_stock(ticker, seed, slope=1 / depth, depth=depth)
    regressions.main()
    printed = capsys.readouterr().out
    assert "AAA: slope 4.0" in printed and "ticks per 1,000 shares" in printed
    assert "slope = c / depth^lam across_stocks: lam 1.0" in printed


def test_the_line_report_gives_the_standard_error_with_more_lags_than_the_rule_of_thumb() -> None:
    table = regressions.windows_between(made_up_windows(10, seed=2), KEPT_START, KEPT_END)
    x, y = table["ofi"].to_numpy(), table["mid_change_ticks"].to_numpy()
    report = regressions.line_report(x, y, 10)
    fit = stats.ols(x, y)
    # 360 windows: the rule of thumb gives 5 lags, so both 15 and 30 are more.
    assert report["newey_west_lags"] == 5
    assert report["slope_standard_error_with_more_lags"] == {
        "15": stats.hac_standard_errors(x, fit.residuals, 15)[1],
        "30": stats.hac_standard_errors(x, fit.residuals, 30)[1],
    }
    assert report["slope_standard_error_with_more_lags"]["15"] != report["slope_standard_error"]


def test_twenty_windows_are_too_few_for_thirty_lags_and_are_bootstrapped_in_one_block() -> None:
    generator = np.random.default_rng(11)
    x = generator.normal(0, 1, 20)
    y = x + generator.normal(0, 1, 20)
    report = regressions.line_report(x, y, 10)
    # 4 * (20 / 100)^(2/9) = 4 * 0.699... = 2.79..., whole part 2. Of 15 and 30 only 15 is below 20.
    assert report["newey_west_lags"] == 2
    assert report["slope_standard_error_with_more_lags"] == {
        "15": stats.hac_standard_errors(x, stats.ols(x, y).residuals, 15)[1]
    }
    # Five minutes are 30 windows of ten seconds, more than there are: the block is all 20.
    assert report["bootstrap_block_windows"] == 20
    assert report["r_squared_interval_95"] == list(
        stats.block_bootstrap(x, y, 20, regressions.BOOTSTRAP_DRAWS, regressions.BOOTSTRAP_SEED)["r_squared"]
    )


def test_a_number_of_lags_the_rule_of_thumb_already_gives_is_not_repeated(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(regressions, "BOOTSTRAP_DRAWS", 100)
    generator = np.random.default_rng(12)
    x = generator.normal(0, 1, 40_000)
    y = x + generator.normal(0, 1, 40_000)
    report = regressions.line_report(x, y, 1)
    # 4 * (40,000 / 100)^(2/9) = 4 * 3.786... = 15.1..., whole part 15: only 30 is more.
    assert report["newey_west_lags"] == 15
    assert list(report["slope_standard_error_with_more_lags"]) == ["30"]
    assert report["slope_standard_error"] == stats.hac_standard_errors(x, stats.ols(x, y).residuals, 15)[1]


def test_the_line_report_gives_the_bootstrap_range_of_the_slope() -> None:
    table = regressions.windows_between(made_up_windows(10, seed=2), KEPT_START, KEPT_END)
    x, y = table["ofi"].to_numpy(), table["mid_change_ticks"].to_numpy()
    report = regressions.line_report(x, y, 10)
    ranges = stats.block_bootstrap(x, y, 30, regressions.BOOTSTRAP_DRAWS, regressions.BOOTSTRAP_SEED)
    assert report["slope_interval_95_bootstrap"] == list(ranges["slope"])
    assert report["r_squared_interval_95"] == list(ranges["r_squared"])
    low, high = report["slope_interval_95_bootstrap"]
    assert low < report["slope_ticks_per_share"] < high


def test_the_share_of_the_imbalance_spread_in_the_most_extreme_window_by_hand() -> None:
    # x = 0, 0, 0, 4 has mean 1. Squared distances from it: 1, 1, 1, 9, which sum to 12. The largest is 9 / 12.
    report = regressions.line_report(np.array([0.0, 0.0, 0.0, 4.0]), np.array([1.0, 2.0, 0.0, 5.0]), 10)
    assert report["largest_share_of_imbalance_spread_in_one_window"] == pytest.approx(0.75)
    # Four windows: the rule of thumb gives 1 lag, and neither 15 nor 30 is below 4.
    assert report["newey_west_lags"] == 1 and report["slope_standard_error_with_more_lags"] == {}
    assert report["bootstrap_block_windows"] == 4


def test_half_hours_with_different_lines_are_averaged_by_hand() -> None:
    # The stretch runs from 10:00 to 13:10. See patterned_windows for the slope and R squared of each half hour.
    #   10:00  slope  0.01, no wobble: R2 1                              depth 100
    #   10:30  slope  0.02, wobble 1:  R2 = 40 / (40 + 4) = 10/11        depth 300
    #   11:00  slope  0.06, wobble 6:  R2 = 360 / (360 + 144) = 5/7      depth 800
    #   11:30  slope  0,    wobble 1:  R2 0                              depth 50
    #   12:00  slope -0.01, no wobble: R2 1                              depth 70
    #   12:30  28 windows only: not fitted
    #   13:00  cut short at 13:10, 60 windows: slope 0.05, R2 1          depth 20
    report = regressions.half_hours(seven_half_hours(), TEN, TEN + 6 * HALF_HOUR + 600 * SECOND)
    rows = report["half_hours"]
    assert [row["start"] for row in rows] == ["10:00", "10:30", "11:00", "11:30", "12:00", "12:30", "13:00"]
    assert [row["windows"] for row in rows] == [180, 180, 180, 180, 180, 28, 60]
    assert rows[5] == {"start": "12:30", "windows": 28}
    fitted = rows[:5] + rows[6:]
    assert [row["slope_ticks_per_share"] for row in fitted] == pytest.approx([0.01, 0.02, 0.06, 0.0, -0.01, 0.05])
    assert [row["r_squared"] for row in fitted] == pytest.approx([1.0, 10 / 11, 5 / 7, 0.0, 1.0, 1.0])
    assert [row["average_depth_shares"] for row in fitted] == [100.0, 300.0, 800.0, 50.0, 70.0, 20.0]
    assert report["half_hours_fitted"] == 6
    # The averages are means: (0.01 + 0.02 + 0.06 + 0 - 0.01 + 0.05) / 6 = 0.13 / 6 = 0.02166...
    # and (1 + 10/11 + 5/7 + 0 + 1 + 1) / 6 = 0.7705... The middle values would be 0.015 and 0.9545...
    assert report["average_slope_ticks_per_share"] == pytest.approx(0.13 / 6)
    assert report["average_r_squared"] == pytest.approx((3 + 10 / 11 + 5 / 7) / 6)
    # Above zero: 0.01, 0.02, 0.06 and 0.05. The slope of exactly 0 and the falling line are not.
    assert rows[3]["slope_ticks_per_share"] == 0
    assert report["half_hours_with_slope_above_zero"] == 4


def test_the_last_half_hour_stops_where_the_stretch_stops() -> None:
    table = seven_half_hours()
    # Up to 13:10 the last half hour holds 60 windows of slope 0.05 and depth 20.
    cut = regressions.half_hours(table, TEN + 6 * HALF_HOUR, TEN + 6 * HALF_HOUR + 600 * SECOND)
    assert cut["half_hours"] == [{"start": "13:00", "windows": 60, "slope_ticks_per_share": pytest.approx(0.05),
                                  "r_squared": pytest.approx(1.0), "average_depth_shares": 20.0}]
    # Up to 13:30 it also holds the 120 windows of slope -1 and depth 9,999:
    # the depth averages (60 * 20 + 120 * 9,999) / 180 = 6,672.666...
    whole = regressions.half_hours(table, TEN + 6 * HALF_HOUR, TEN + 7 * HALF_HOUR)
    assert whole["half_hours"][0]["windows"] == 180
    assert whole["half_hours"][0]["average_depth_shares"] == pytest.approx(6_672 + 2 / 3)
    assert whole["half_hours"][0]["slope_ticks_per_share"] < 0


def test_a_half_hour_is_fitted_from_the_fewest_windows_allowed_and_not_from_one_fewer() -> None:
    fewest = regressions.FEWEST_WINDOWS
    assert fewest == 30
    enough = regressions.half_hours(patterned_windows(TEN, fewest, 0.01, 1.0, 100.0), TEN, TEN + HALF_HOUR)
    assert enough["half_hours_fitted"] == 1 and enough["half_hours"][0]["windows"] == fewest
    assert "slope_ticks_per_share" in enough["half_hours"][0]
    short = regressions.half_hours(patterned_windows(TEN, fewest - 1, 0.01, 1.0, 100.0), TEN, TEN + HALF_HOUR)
    assert short["half_hours_fitted"] == 0 and short["half_hours"] == [{"start": "10:00", "windows": fewest - 1}]


def test_with_no_half_hour_fitted_there_are_no_averages_and_no_warning() -> None:
    table = made_up_windows(10, seed=6)
    table["mid_change_ticks"] = 0.0  # the price never moves, so no half hour has a line
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        report = regressions.half_hours(table, KEPT_START, KEPT_END)
    assert report == {
        "half_hours": [{"start": "10:30", "windows": 180}, {"start": "11:00", "windows": 180}],
        "half_hours_fitted": 0,
        "half_hours_with_slope_above_zero": 0,
    }
    assert "average_slope_ticks_per_share" not in report and "average_r_squared" not in report


def test_a_falling_relation_keeps_its_sign_in_the_correlation() -> None:
    kept = regressions.windows_between(made_up_windows(10, seed=7, slope=-0.002), KEPT_START, KEPT_END)
    report = regressions.in_and_out_of_sample(kept, 10, 0, regressions.split_in_two(KEPT_START, KEPT_END))
    assert report["slope_ticks_per_share"] < 0
    assert report["correlation"] < 0
    assert report["correlation"] == pytest.approx(-math.sqrt(report["r_squared"]))
    assert report["correlation"] == pytest.approx(np.corrcoef(kept["ofi"], kept["mid_change_ticks"])[0, 1])


def test_the_depth_relation_reports_the_rank_correlation_and_how_its_chance_was_found() -> None:
    depth = [50.0, 100.0, 200.0, 1_000.0, 5_000.0]
    report = regressions.depth_relation(depth, [0.5 / value for value in depth])
    # Five points in perfectly reversed order: 2 of the 120 orderings are as far from 0.
    assert report["rank_correlation"] == pytest.approx(-1.0)
    assert report["rank_correlation_p_value"] == pytest.approx(2 / 120)
    assert report["rank_correlation_p_value_method"] == "exact"
    # With more points than every ordering is tried for, the chance is the large-sample one.
    many = [50.0 * 1.5**power for power in range(stats.MOST_POINTS_FOR_EXACT_CHANCE + 1)]
    report = regressions.depth_relation(many, [0.5 / value for value in many])
    assert report["rank_correlation_p_value_method"] == "approximate"


def test_a_depth_that_never_changes_has_no_rank_correlation_and_is_written_as_null() -> None:
    report = regressions.depth_relation([100.0, 100.0, 100.0], [0.1, 0.2, -0.3])
    assert report["rank_correlation"] is None and report["rank_correlation_p_value"] is None
    assert report["rank_correlation_p_value_method"].startswith("undefined")
    assert report["points"] == 3 and "lam" not in report
    assert json.loads(json.dumps(report, allow_nan=False)) == report


def test_a_slope_of_exactly_zero_is_left_out_of_the_law_and_counted() -> None:
    depth = [50.0, 100.0, 200.0, 400.0, 1_000.0, 5_000.0]
    slope = [0.01, 0.0, 0.0025, -0.002, 0.0005, 0.0001]
    report = regressions.depth_relation(depth, slope)
    assert report["points"] == 6 and report["points_with_slope_not_above_zero"] == 2
    # The four points left follow slope = 0.5 / depth exactly.
    assert (report["lam"], report["c"]) == pytest.approx((1.0, 0.5))
    only_zero = regressions.depth_relation([50.0, 100.0, 200.0, 1_000.0], [0.01, 0.0, 0.0025, 0.0005])
    assert only_zero["points_with_slope_not_above_zero"] == 1 and only_zero["lam"] == pytest.approx(1.0)


def test_the_rank_correlation_uses_every_point_including_those_left_out_of_the_law() -> None:
    # Ranks of the slopes over all five points: 5, 4, 3, 1, 2, against depth ranks 1 to 5. The differences
    # -4, -2, 0, 3, 3 have squares summing to 38: 1 - 6 * 38 / 120 = -0.9, reached by 10 of 120 orderings.
    # Without the fourth point the other four would be in perfectly reversed order, -1.
    report = regressions.depth_relation([1.0, 2.0, 3.0, 4.0, 5.0], [5.0, 4.0, 3.0, -1.0, 2.0])
    assert report["points_with_slope_not_above_zero"] == 1
    assert report["rank_correlation"] == pytest.approx(-0.9)
    assert report["rank_correlation_p_value"] == pytest.approx(10 / 120)
    assert report["rank_correlation_p_value_method"] == "exact"


# Six depths, and slopes a few percent off an exact law so that the interval has some width.
SIX_DEPTHS = np.array([50.0, 100.0, 200.0, 500.0, 1_000.0, 5_000.0])
A_FEW_PERCENT_OFF = np.array([1.02, 0.97, 1.03, 0.98, 1.01, 0.99])


@pytest.mark.parametrize(
    ("planted", "holds_0", "holds_1"),
    [
        (-0.5, False, False),  # the interval lies wholly below 0
        (0.0, True, False),  # holds 0, wholly below 1
        (0.5, False, False),  # wholly above 0 and wholly below 1
        (1.0, False, True),  # holds 1, wholly above 0
        (1.5, False, False),  # wholly above 1
    ],
)
def test_the_report_says_whether_the_interval_holds_an_exponent_of_0_and_of_1(
    planted: float, holds_0: bool, holds_1: bool
) -> None:
    slope = 0.5 / SIX_DEPTHS**planted * A_FEW_PERCENT_OFF
    low, high = stats.power_law(SIX_DEPTHS, slope).lam_interval
    assert planted - 0.03 < low < planted < high < planted + 0.03  # the case is what its comment says
    report = regressions.depth_relation(list(SIX_DEPTHS), list(slope))
    assert report["lam_interval_95"] == [low, high]
    assert report["interval_holds_lam_0"] is holds_0
    assert report["interval_holds_lam_1"] is holds_1


def stock_entry(same: tuple[float, float], rows: list[dict[str, Any]]) -> dict[str, Any]:
    """The part of one stock's results for one window length that the depth relation reads."""
    return {
        "same_window": {"average_depth_shares": same[0], "slope_ticks_per_share": same[1]},
        "by_half_hour": {"half_hours": rows},
    }


def made_up_results() -> dict[str, Any]:
    """Two stocks whose results differ between window lengths, with half hours of every kind."""
    return {
        "AAA": {
            "windows": {
                "10s": stock_entry((100.0, 0.02), [
                    {"start": "10:30", "windows": 180, "slope_ticks_per_share": 0.03, "average_depth_shares": 90.0},
                    {"start": "11:00", "windows": 5},  # not fitted
                    {"start": "11:30", "windows": 180, "slope_ticks_per_share": -0.01, "average_depth_shares": 120.0},
                ]),
                "60s": stock_entry((101.0, 0.04), [
                    {"start": "10:30", "windows": 30, "slope_ticks_per_share": 0.05, "average_depth_shares": 91.0},
                ]),
            }
        },
        "BBB": {
            "windows": {
                "10s": stock_entry((400.0, 0.005), [
                    {"start": "10:30", "windows": 180, "slope_ticks_per_share": 0.0, "average_depth_shares": 380.0},
                    {"start": "11:00", "windows": 180, "slope_ticks_per_share": 0.004, "average_depth_shares": 420.0},
                ]),
                "60s": stock_entry((401.0, 0.007), [
                    {"start": "10:30", "windows": 30, "slope_ticks_per_share": 0.008, "average_depth_shares": 381.0},
                ]),
            }
        },
    }


def test_the_depth_points_are_those_of_the_window_length_asked_for() -> None:
    results = made_up_results()
    # Every fitted half hour is a point, whatever the sign of its slope. The half hour not fitted is none.
    assert regressions.depth_points(results, "10s") == {
        "across_stocks": ([100.0, 400.0], [0.02, 0.005]),
        "across_half_hours_of_all_stocks": ([90.0, 120.0, 380.0, 420.0], [0.03, -0.01, 0.0, 0.004]),
    }
    assert regressions.depth_points(results, "60s") == {
        "across_stocks": ([101.0, 401.0], [0.04, 0.007]),
        "across_half_hours_of_all_stocks": ([91.0, 381.0], [0.05, 0.008]),
    }


def test_the_half_hour_points_are_named_by_stock_and_day_and_have_slopes_above_zero() -> None:
    results = made_up_results()
    # Left out: the half hour not fitted, the falling one and the one whose slope is exactly 0.
    assert regressions.half_hour_points(results, "10s", "2019-03-27") == [
        ("AAA 2019-03-27", 90.0, 0.03),
        ("BBB 2019-03-27", 420.0, 0.004),
    ]
    assert regressions.half_hour_points(results, "60s", "2012-06-21") == [
        ("AAA 2012-06-21", 91.0, 0.05),
        ("BBB 2012-06-21", 381.0, 0.008),
    ]


def points_of_two_stocks(planted: float, off: np.ndarray = A_FEW_PERCENT_OFF) -> list[tuple[str, float, float]]:
    """Three half hours of each of two stocks on slope = c / depth^planted times `off`, with c = 1 and 100."""
    depths = (100.0, 200.0, 400.0, 1_000.0, 3_000.0, 9_000.0)
    names = ["AAA 2019-03-27"] * 3 + ["BBB 2019-03-27"] * 3
    constants = (1.0, 1.0, 1.0, 100.0, 100.0, 100.0)
    return [
        (name, depth, constant / depth**planted * factor)
        for name, depth, constant, factor in zip(names, depths, constants, off)
    ]


def test_the_exponent_within_stocks_is_reported_with_its_interval() -> None:
    # Exactly slope = c / depth^1.5, each stock with its own c.
    report = regressions.within_report(points_of_two_stocks(1.5, off=np.ones(6)))
    assert report["points"] == 6 and report["groups"] == 2
    assert report["lam"] == pytest.approx(1.5)
    assert report["lam_interval_95"] == pytest.approx([1.5, 1.5], abs=1e-9)
    assert report["r_squared_of_logs"] == pytest.approx(1.0)
    assert "not_fitted" not in report


@pytest.mark.parametrize(
    ("planted", "holds_0", "holds_1"),
    [(-0.5, False, False), (0.0, True, False), (0.5, False, False), (1.0, False, True), (1.5, False, False)],
)
def test_the_report_within_stocks_says_whether_the_interval_holds_an_exponent_of_0_and_of_1(
    planted: float, holds_0: bool, holds_1: bool
) -> None:
    points = points_of_two_stocks(planted)
    law = stats.power_law_within_groups(
        np.array([depth for _, depth, _ in points]), np.array([slope for _, _, slope in points]),
        [name for name, _, _ in points],
    )
    low, high = law.lam_interval
    assert planted - 0.06 < low < planted < high < planted + 0.06  # so the interval holds 0 or 1 only as listed
    report = regressions.within_report(points)
    assert report["lam"] == law.lam and report["lam_interval_95"] == [low, high]
    assert report["r_squared_of_logs"] == law.r_squared
    assert report["interval_holds_lam_0"] is holds_0
    assert report["interval_holds_lam_1"] is holds_1


def test_points_that_allow_no_exponent_within_stocks_are_reported_with_the_reason() -> None:
    # Two points are fewer than the three that any line here needs.
    report = regressions.within_report([("AAA 2019-03-27", 100.0, 0.01), ("AAA 2019-03-27", 200.0, 0.005)])
    assert report == {"points": 2, "groups": 1, "not_fitted": "at least 3 points are needed, not 2"}
    # Two half hours of each of three stocks, each stock with one depth throughout.
    points = [(f"{ticker} 2019-03-27", depth, slope)
              for ticker, depth in (("AAA", 250.0), ("BBB", 500.0), ("CCC", 1_000.0)) for slope in (0.004, 0.002)]
    report = regressions.within_report(points)
    assert report == {"points": 6, "groups": 3, "not_fitted": "depth or slope never changes inside a group"}
    assert "lam" not in report


def test_each_stock_gets_the_depth_relation_of_its_own_half_hours() -> None:
    points = points_of_two_stocks(1.5)
    report = regressions.within_each_stock(points)
    assert list(report) == ["AAA", "BBB"]
    assert report["AAA"] == regressions.depth_relation([100.0, 200.0, 400.0], [slope for _, _, slope in points[:3]])
    assert report["BBB"] == regressions.depth_relation([1_000.0, 3_000.0, 9_000.0],
                                                       [slope for _, _, slope in points[3:]])
    assert report["AAA"]["points"] == 3 and report["AAA"]["lam"] == pytest.approx(1.5, abs=0.06)
    assert report["AAA"]["lam"] != report["BBB"]["lam"]


def test_the_out_of_sample_fit_of_the_same_window_pairs_each_window_with_itself(short_project: Path) -> None:
    save_stock("AAA", 100, slope=0.004, depth=250.0)
    middle = regressions.split_in_two(KEPT_START, KEPT_END)
    report = regressions.stock_report("2019-03-27", "AAA")
    for seconds in imbalance.WINDOW_SECONDS:
        kept = regressions.windows_between(imbalance.load_windows("2019-03-27", "AAA", seconds), KEPT_START, KEPT_END)
        halves = report["windows"][f"{seconds}s"]["same_window"]["fitted_on_first_half"]
        assert halves == regressions.in_and_out_of_sample(kept, seconds, 0, middle)["fitted_on_first_half"]
        assert halves != regressions.in_and_out_of_sample(kept, seconds, 1, middle)["fitted_on_first_half"]
        # Half the windows of the hour kept, not one fewer as for pairs one window apart.
        assert halves["first_half"]["windows"] == 1_800 // seconds
        assert halves["second_half"]["r_squared_out_of_sample"] > 0.8  # the planted line holds in both halves


def test_the_row_by_row_check_is_fitted_on_the_row_by_row_imbalance(short_project: Path) -> None:
    # A stock whose row-by-row imbalance is twice the other measure: its slope must come out half as large.
    for seconds in imbalance.WINDOW_SECONDS:
        table = made_up_windows(seconds, 100 + seconds, slope=0.004)
        table["ofi_by_row"] = 2 * table["ofi"]
        write_table(table, imbalance.windows_path("2019-03-27", "AAA", seconds))
    entry = regressions.stock_report("2019-03-27", "AAA")["windows"]["10s"]
    kept = regressions.windows_between(imbalance.load_windows("2019-03-27", "AAA", 10), KEPT_START, KEPT_END)
    assert entry["imbalance_row_by_row"] == regressions.same_window(kept, 10, column="ofi_by_row")
    main_slope = entry["same_window"]["slope_ticks_per_share"]
    assert main_slope == pytest.approx(0.004, rel=0.05)
    assert entry["imbalance_row_by_row"]["slope_ticks_per_share"] == pytest.approx(main_slope / 2)
    assert entry["imbalance_row_by_row"]["r_squared"] == pytest.approx(entry["same_window"]["r_squared"])


def test_each_window_length_is_fitted_on_its_own_windows_with_its_own_block(short_project: Path) -> None:
    save_stock("AAA", 100, slope=0.004, depth=250.0)
    middle = regressions.split_in_two(KEPT_START, KEPT_END)
    report = regressions.stock_report("2019-03-27", "AAA")
    # One hour kept, and blocks of five minutes: 300 // seconds windows.
    for seconds, windows, block in ((10, 360, 30), (1, 3_600, 300), (60, 60, 5)):
        entry = report["windows"][f"{seconds}s"]
        table = imbalance.load_windows("2019-03-27", "AAA", seconds)
        kept = regressions.windows_between(table, KEPT_START, KEPT_END)
        same = {name: value for name, value in entry["same_window"].items() if name != "fitted_on_first_half"}
        assert same == regressions.same_window(kept, seconds)
        assert (same["windows"], same["bootstrap_block_windows"]) == (windows, block)
        assert entry["next_window"] == regressions.in_and_out_of_sample(kept, seconds, 1, middle)
        assert entry["next_window"]["windows"] == windows - 1
        assert entry["next_window"]["bootstrap_block_windows"] == block
        assert entry["by_half_hour"] == regressions.half_hours(table, KEPT_START, KEPT_END)
        assert [row["windows"] for row in entry["by_half_hour"]["half_hours"]] == [windows // 2, windows // 2]


def test_three_points_with_one_depth_or_one_slope_have_no_law_and_can_be_written() -> None:
    one_depth = regressions.depth_relation([100.0, 100.0, 100.0], [0.1, 0.2, 0.3])
    one_slope = regressions.depth_relation([100.0, 200.0, 300.0], [0.2, 0.2, 0.2])
    for report in (one_depth, one_slope):
        assert "lam" not in report and report["points"] == 3
        json.dumps(report, allow_nan=False)


def test_run_reports_the_depth_relation_within_stocks(short_project: Path) -> None:
    # Each stock follows slope = c / depth over its two half hours, with its own c: 1, 4 and 16.
    for ticker, seed, constant, depths in TWO_DAYS["2019-03-27"]:
        save_stock_by_half_hour("2019-03-27", ticker, seed, constant, depths)
    summary = regressions.run()
    day = summary["days"]["2019-03-27"]
    relations = day["depth_relation"]
    assert sorted(relations) == ["across_half_hours_of_all_stocks", "across_stocks", "within_each_stock",
                                 "within_stocks"]
    points = regressions.half_hour_points(day["stocks"], "10s", "2019-03-27")
    assert [(name, depth) for name, depth, _ in points] == [
        ("AAA 2019-03-27", 200.0), ("AAA 2019-03-27", 400.0), ("BBB 2019-03-27", 500.0), ("BBB 2019-03-27", 800.0),
        ("CCC 2019-03-27", 1_000.0), ("CCC 2019-03-27", 1_500.0),
    ]
    assert relations["within_stocks"] == regressions.within_report(points)
    assert relations["within_stocks"]["points"] == 6 and relations["within_stocks"]["groups"] == 3
    # Inside each stock the slope halves when the depth doubles, though across the stocks the deeper ones
    # have the larger slopes: c / depth is 1 / 300, 4 / 650 and 16 / 1,250 at their average depths.
    assert relations["within_stocks"]["lam"] == pytest.approx(1.0, abs=0.2)
    assert relations["across_stocks"]["lam"] < 0
    assert relations["within_each_stock"] == regressions.within_each_stock(points)
    assert list(relations["within_each_stock"]) == ["AAA", "BBB", "CCC"]
    assert relations["within_each_stock"]["BBB"]["points"] == 2
    # With one day, the relation within stocks over both days is that day's.
    assert sorted(summary["depth_relation_both_days"]) == ["across_half_hours_of_all_stocks", "across_stocks",
                                                           "within_stocks"]
    assert summary["depth_relation_both_days"]["within_stocks"] == relations["within_stocks"]
    assert json.loads(regressions.summary_path().read_text()) == summary


def test_stocks_with_one_depth_all_day_have_no_exponent_within_stocks(short_project: Path) -> None:
    for ticker, seed, depth in (("AAA", 100, 250.0), ("BBB", 200, 500.0), ("CCC", 300, 1_000.0)):
        save_stock(ticker, seed, slope=1 / depth, depth=depth)
    summary = regressions.run()
    within = summary["days"]["2019-03-27"]["depth_relation"]["within_stocks"]
    assert within == {"points": 6, "groups": 3, "not_fitted": "depth or slope never changes inside a group"}
    assert summary["depth_relation_both_days"]["within_stocks"] == within
    each = summary["days"]["2019-03-27"]["depth_relation"]["within_each_stock"]
    assert list(each) == ["AAA", "BBB", "CCC"]
    assert each["AAA"]["points"] == 2 and each["AAA"]["rank_correlation"] is None


def test_with_two_days_each_day_is_fitted_on_its_own_windows(two_days: dict[str, Any]) -> None:
    assert list(two_days["days"]) == ["2019-03-27", "2012-06-21"]
    for day, stocks in TWO_DAYS.items():
        report = two_days["days"][day]
        assert list(report["stocks"]) == ["AAA", "BBB", "CCC"]
        for ticker, _, constant, depths in stocks:
            assert report["stocks"][ticker] == regressions.stock_report(day, ticker)
            rows = report["stocks"][ticker]["windows"]["10s"]["by_half_hour"]["half_hours"]
            assert [row["average_depth_shares"] for row in rows] == list(depths)
            planted = [constant / depth for depth in depths]
            assert [row["slope_ticks_per_share"] for row in rows] == pytest.approx(planted, rel=0.1)
        points = regressions.depth_points(report["stocks"], "10s")
        assert report["depth_relation"]["across_stocks"] == regressions.depth_relation(*points["across_stocks"])
        assert report["depth_relation"]["across_half_hours_of_all_stocks"] == regressions.depth_relation(
            *points["across_half_hours_of_all_stocks"]
        )
        half_hours = regressions.half_hour_points(report["stocks"], "10s", day)
        assert all(name.endswith(day) for name, _, _ in half_hours)
        assert report["depth_relation"]["within_stocks"] == regressions.within_report(half_hours)
        assert report["depth_relation"]["within_each_stock"] == regressions.within_each_stock(half_hours)
    first, second = (two_days["days"][day]["depth_relation"] for day in TWO_DAYS)
    # First day: the deeper the stock, the larger its constant, so slopes rise with depth across the stocks.
    # Second day: one constant for all three, so slope = 3 / depth across the stocks as well.
    assert first["across_stocks"]["lam"] < 0
    assert second["across_stocks"]["lam"] == pytest.approx(1.0, abs=0.2)


def test_the_relation_over_both_days_pools_the_points_of_both_days(two_days: dict[str, Any]) -> None:
    both = two_days["depth_relation_both_days"]
    days = [two_days["days"][day] for day in TWO_DAYS]
    for name, each in (("across_stocks", 3), ("across_half_hours_of_all_stocks", 6)):
        depth: list[float] = []
        slope: list[float] = []
        for day in days:
            day_depth, day_slope = regressions.depth_points(day["stocks"], "10s")[name]
            assert day["depth_relation"][name]["points"] == each
            depth += day_depth
            slope += day_slope
        assert both[name]["points"] == 2 * each
        assert both[name] == regressions.depth_relation(depth, slope)
        assert both[name] != days[0]["depth_relation"][name] and both[name] != days[1]["depth_relation"][name]
    points = [point for day in TWO_DAYS
              for point in regressions.half_hour_points(two_days["days"][day]["stocks"], "10s", day)]
    assert both["within_stocks"] == regressions.within_report(points)
    # A stock on one day and the same stock on the other are two groups, each with its own constant.
    assert both["within_stocks"]["points"] == 12 and both["within_stocks"]["groups"] == 6
    assert both["within_stocks"]["lam"] == pytest.approx(1.0, abs=0.2)
    assert both["within_stocks"] != days[0]["depth_relation"]["within_stocks"]
    assert both["within_stocks"] != days[1]["depth_relation"]["within_stocks"]
    assert "within_each_stock" not in both


def test_main_prints_the_interval_per_thousand_shares_and_the_forecast_out_of_sample(
    short_project: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    for ticker, seed, constant, depths in TWO_DAYS["2019-03-27"]:
        save_stock_by_half_hour("2019-03-27", ticker, seed, constant, depths)
    regressions.main()
    printed = capsys.readouterr().out.splitlines()
    summary = json.loads(regressions.summary_path().read_text())
    day = summary["days"]["2019-03-27"]
    same = day["stocks"]["BBB"]["windows"]["10s"]["same_window"]
    ahead = day["stocks"]["BBB"]["windows"]["10s"]["next_window"]
    low, high = same["slope_interval_95"]
    tested = ahead["fitted_on_first_half"]["second_half"]
    # The forecast is judged by the line of the first half, not by a line fitted on the second half itself.
    assert f"{tested['r_squared_out_of_sample']:.4f}" != f"{tested['r_squared_fitted_there']:.4f}"
    assert printed[0] == "2019-03-27"
    assert printed[2] == (
        f"  BBB: slope {same['slope_ticks_per_share'] * 1000:.3f} ticks per 1,000 shares "
        f"[{low * 1000:.3f}, {high * 1000:.3f}], R2 {same['r_squared']:.3f}, "
        f"out of sample {same['fitted_on_first_half']['second_half']['r_squared_out_of_sample']:.3f}; "
        f"next window R2 {ahead['r_squared']:.4f}, out of sample {tested['r_squared_out_of_sample']:.4f}"
    )
    # The slope and both ends of its interval are in one unit: between 4 / 800 and 4 / 500 ticks a share,
    # which is 5 to 8 ticks per 1,000 shares.
    assert 5 < low * 1000 < same["slope_ticks_per_share"] * 1000 < high * 1000 < 8
    for line, name in ((printed[4], "across_stocks"), (printed[5], "within_stocks")):
        relation = day["depth_relation"][name]
        low, high = relation["lam_interval_95"]
        assert line == (f"  slope = c / depth^lam {name}: lam {relation['lam']:.2f} [{low:.2f}, {high:.2f}], "
                        f"{relation['points']} points")
    assert printed[6] == f"written to {regressions.summary_path()}" and len(printed) == 7
