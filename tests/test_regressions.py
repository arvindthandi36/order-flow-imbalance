"""Tests for the regressions, on made-up windows in which the right answer is known.

The session here runs from 10:00 to 12:00 with 30 minutes left out at each
end, so the hours kept are 10:30 to 11:30: two half hours, 360 windows of ten
seconds.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ofi import config, imbalance, regressions, stats
from ofi.files import write_table

SECOND = 10**9
TEN = 36_000 * SECOND  # 10:00:00
KEPT_START, KEPT_END = TEN + 1_800 * SECOND, TEN + 5_400 * SECOND  # 10:30 and 11:30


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


def save_stock(ticker: str, seed: int, slope: float, depth: float) -> None:
    for seconds in imbalance.WINDOW_SECONDS:
        table = made_up_windows(seconds, seed + seconds, slope=slope)
        table["depth_shares"] = depth
        write_table(table, imbalance.windows_path("2019-03-27", ticker, seconds))


def test_windows_between_keeps_whole_windows_with_a_known_price_change() -> None:
    table = made_up_windows(10, seed=1)
    kept = regressions.windows_between(table, KEPT_START, KEPT_END)
    assert len(kept) == 360
    assert kept["start_ns"].iloc[0] == KEPT_START and kept["end_ns"].iloc[-1] == KEPT_END
    # A stretch that starts mid-window leaves that window out. The first window of the day has no price change.
    assert len(regressions.windows_between(table, KEPT_START + SECOND, KEPT_END)) == 359
    assert len(regressions.windows_between(table, TEN, TEN + 100 * SECOND)) == 9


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
