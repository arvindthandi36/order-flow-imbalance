"""Tests for the two figures of the regressions, on the made-up windows of tests/test_regressions.py."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.colors import to_hex

from ofi import imbalance, regression_plots, regressions
from ofi.plots import CONTEXT, MAIN, SECOND_INK

# short_project and two_days are fixtures, used by name
from test_regressions import KEPT_END, KEPT_START, TWO_DAYS, save_stock, short_project, two_days

STOCKS = (("AAA", 100, 250.0), ("BBB", 200, 500.0), ("CCC", 300, 1_000.0))


@pytest.fixture
def fitted(short_project: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    monkeypatch.setattr(regression_plots.config, "FIGURES_DIR", short_project / "figures")
    for ticker, seed, depth in STOCKS:
        save_stock(ticker, seed, slope=1 / depth, depth=depth)
    return regressions.run()


def test_each_scatter_panel_holds_one_stocks_windows_and_its_own_line(fitted: dict[str, Any]) -> None:
    panels = regression_plots.scatter_panels(fitted)
    assert [(panel["day"], panel["ticker"]) for panel in panels] == [("2019-03-27", name) for name, _, _ in STOCKS]
    for panel, (ticker, _, depth) in zip(panels, STOCKS):
        same = fitted["days"]["2019-03-27"]["stocks"][ticker]["windows"]["10s"]["same_window"]
        assert len(panel["ticks"]) == len(panel["thousand_shares"]) == 360
        assert panel["slope_per_thousand"] == same["slope_ticks_per_share"] * 1_000
        assert panel["slope_per_thousand"] == pytest.approx(1_000 / depth, rel=0.05)
        assert panel["intercept"] == same["intercept_ticks"] and panel["r_squared"] == same["r_squared"]
        # The line drawn is the least-squares line through the very points drawn.
        slope, intercept = np.polyfit(panel["thousand_shares"], panel["ticks"], 1)
        assert (slope, intercept) == pytest.approx((panel["slope_per_thousand"], panel["intercept"]))


def test_the_scatter_figure_draws_the_dots_the_line_and_the_names(fitted: dict[str, Any]) -> None:
    panels = regression_plots.scatter_panels(fitted)
    figure = regression_plots.draw_scatter(panels)
    try:
        axes = figure.axes
        assert len(axes) == 3
        for axis, panel in zip(axes, panels):
            assert axis.get_title(loc="left") == f"{panel['ticker']}   R² {panel['r_squared']:.2f}"
            dots = axis.collections[0].get_offsets()
            assert dots.shape == (360, 2)
            assert np.array_equal(dots[:, 0], panel["thousand_shares"]) and np.array_equal(dots[:, 1], panel["ticks"])
            line = next(item for item in axis.lines if to_hex(item.get_color()) == MAIN)
            x, y = line.get_data()
            assert list(x) == [panel["thousand_shares"].min(), panel["thousand_shares"].max()]
            assert list(y) == pytest.approx(list(panel["intercept"] + panel["slope_per_thousand"] * np.array(x)))
            assert axis.get_xlabel() == "Imbalance (thousand shares)"
        assert axes[0].get_ylabel() == "Mid price change (ticks)" and axes[1].get_ylabel() == ""
    finally:
        plt.close(figure)


def test_the_depth_panel_holds_a_point_for_each_stock_and_each_half_hour(fitted: dict[str, Any]) -> None:
    (panel,) = regression_plots.depth_panels(fitted)
    assert panel["tickers"] == ["AAA", "BBB", "CCC"] and panel["stock_depth"] == [250.0, 500.0, 1_000.0]
    assert panel["stock_slope"] == pytest.approx([1 / 250, 1 / 500, 1 / 1_000], rel=0.05)
    assert sorted(panel["half_hour_depth"]) == [250.0, 250.0, 500.0, 500.0, 1_000.0, 1_000.0]
    assert panel["law"] == fitted["days"]["2019-03-27"]["depth_relation"]["across_stocks"]
    assert panel["law"]["lam"] == pytest.approx(1.0, abs=0.1)


def test_a_half_hour_whose_slope_is_not_above_zero_is_not_drawn(fitted: dict[str, Any]) -> None:
    rows = fitted["days"]["2019-03-27"]["stocks"]["AAA"]["windows"]["10s"]["by_half_hour"]["half_hours"]
    rows[0]["slope_ticks_per_share"] = -0.001  # it has no place on a logarithmic scale
    del rows[1]["slope_ticks_per_share"]  # a half hour that could not be fitted
    (panel,) = regression_plots.depth_panels(fitted)
    assert sorted(panel["half_hour_depth"]) == [500.0, 500.0, 1_000.0, 1_000.0]


def test_the_depth_figure_draws_the_points_the_law_and_the_names(fitted: dict[str, Any]) -> None:
    (panel,) = regression_plots.depth_panels(fitted)
    figure = regression_plots.draw_depth([panel])
    try:
        (axis,) = figure.axes
        assert axis.get_xscale() == axis.get_yscale() == "log"
        grey, blue = axis.collections
        assert to_hex(grey.get_facecolor()[0]) == CONTEXT and len(grey.get_offsets()) == 6
        assert to_hex(blue.get_facecolor()[0]) == MAIN
        assert blue.get_offsets().tolist() == [list(pair) for pair in zip(panel["stock_depth"], panel["stock_slope"])]
        x, y = axis.lines[0].get_data()
        assert list(x) == [250.0, 1_000.0]
        assert list(y) == pytest.approx([panel["law"]["c"] / value ** panel["law"]["lam"] for value in x])
        texts = [text.get_text() for text in axis.texts]
        assert texts[1:] == ["AAA", "BBB", "CCC"]
        low, high = panel["law"]["lam_interval_95"]
        assert texts[0] == f"slope = c / depth^λ\nλ = {panel['law']['lam']:.2f}  (95%: {low:.2f} to {high:.2f})"
        assert axis.get_ylabel() == "Slope (ticks per share of imbalance)"
    finally:
        plt.close(figure)


def test_a_name_moves_to_the_left_only_when_another_point_is_close_on_the_right() -> None:
    depths = [100.0, 140.0, 1_000.0]
    assert regression_plots.crowded_on_the_right(100.0, depths)  # 140 is within a factor of 1.5
    assert not regression_plots.crowded_on_the_right(140.0, depths)  # 1,000 is far, 100 is on the left
    assert not regression_plots.crowded_on_the_right(1_000.0, depths)


def test_close_on_the_right_means_up_to_one_and_a_half_times_as_deep() -> None:
    assert regression_plots.crowded_on_the_right(100.0, [100.0, 150.0])  # exactly 1.5 times 100
    assert not regression_plots.crowded_on_the_right(100.0, [100.0, 150.01])  # just beyond
    assert not regression_plots.crowded_on_the_right(100.0, [100.0, 180.0])
    assert not regression_plots.crowded_on_the_right(150.0, [100.0, 150.0])  # 100 is on the left
    assert not regression_plots.crowded_on_the_right(100.0, [100.0])  # a point does not crowd itself
    assert not regression_plots.crowded_on_the_right(100.0, [100.0, 100.0])


def made_up_depth_panel() -> dict[str, Any]:
    """Three stocks, the second close on the right of the first, and half hours spread wider than the stocks."""
    return {
        "day": "2019-03-27",
        "tickers": ["AAA", "BBB", "CCC"],
        "stock_depth": [100.0, 140.0, 1_000.0],
        "stock_slope": [0.01, 0.008, 0.001],
        "half_hour_depth": [10.0, 5_000.0],
        "half_hour_slope": [0.05, 0.0002],
        "law": {"lam": 0.75, "c": 2.0, "lam_interval_95": [0.5, 1.0]},
    }


def test_the_law_is_drawn_dashed_over_the_range_of_the_stock_depths() -> None:
    panel = made_up_depth_panel()
    figure = regression_plots.draw_depth([panel])
    try:
        (axis,) = figure.axes
        (line,) = axis.lines
        assert to_hex(line.get_color()) == SECOND_INK and line.get_linestyle() == "--"
        x, y = line.get_data()
        # From the shallowest stock to the deepest, not out to the half hours at 10 and 5,000 shares.
        assert list(x) == [100.0, 1_000.0]
        # 2 / 100^0.75 = 2 / 31.62... = 0.06324... and 2 / 1,000^0.75 = 2 / 177.8... = 0.011246...
        assert list(y) == pytest.approx([0.0632455532, 0.0112468265])
        assert axis.texts[0].get_text() == "slope = c / depth^λ\nλ = 0.75  (95%: 0.50 to 1.00)"
        assert axis.get_xlabel() == "Average shares at the best bid and ask (a side)"
    finally:
        plt.close(figure)


def test_a_crowded_stocks_name_is_drawn_to_its_left_and_the_others_to_their_right() -> None:
    figure = regression_plots.draw_depth([made_up_depth_panel()])
    try:
        names = {text.get_text(): text for text in figure.axes[0].texts[1:]}
        assert list(names) == ["AAA", "BBB", "CCC"]
        # BBB at 140 shares is within a factor of 1.5 on the right of AAA at 100: the name AAA would run into it.
        assert names["AAA"].get_ha() == "right" and names["AAA"].xyann == (-7, 5)
        for ticker in ("BBB", "CCC"):
            assert names[ticker].get_ha() == "left" and names[ticker].xyann == (7, 5)
        assert names["AAA"].xy == (100.0, 0.01) and names["CCC"].xy == (1_000.0, 0.001)
    finally:
        plt.close(figure)


def test_without_a_fitted_law_only_the_points_and_the_names_are_drawn() -> None:
    panel = made_up_depth_panel()
    panel["law"] = {"points": 3, "points_with_slope_not_above_zero": 1}
    figure = regression_plots.draw_depth([panel])
    try:
        (axis,) = figure.axes
        assert len(axis.lines) == 0
        assert [text.get_text() for text in axis.texts] == ["AAA", "BBB", "CCC"]
    finally:
        plt.close(figure)


def test_the_scatter_headline_names_the_main_window_length(
    fitted: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    panels = regression_plots.scatter_panels(fitted)
    figure = regression_plots.draw_scatter(panels)
    try:
        assert figure.get_suptitle() == "Price change against order flow imbalance, window by window (10 seconds)"
    finally:
        plt.close(figure)
    # The length is read from the settings: were the main window 7 seconds long, the headline would say so.
    monkeypatch.setattr(regression_plots, "WINDOW_SECONDS", (7, 1, 60))
    figure = regression_plots.draw_scatter(panels)
    try:
        assert figure.get_suptitle() == "Price change against order flow imbalance, window by window (7 seconds)"
    finally:
        plt.close(figure)


def test_with_two_days_each_scatter_panel_holds_its_own_days_windows_and_line(two_days: dict[str, Any]) -> None:
    panels = regression_plots.scatter_panels(two_days)
    assert [(panel["day"], panel["ticker"]) for panel in panels] == [
        (day, ticker) for day, stocks in TWO_DAYS.items() for ticker, _, _, _ in stocks
    ]
    for panel in panels:
        day, ticker = panel["day"], panel["ticker"]
        kept = regressions.windows_between(imbalance.load_windows(day, ticker, 10), KEPT_START, KEPT_END)
        assert np.array_equal(panel["thousand_shares"], kept["ofi"].to_numpy() / 1_000)
        assert np.array_equal(panel["ticks"], kept["mid_change_ticks"].to_numpy())
        same = two_days["days"][day]["stocks"][ticker]["windows"]["10s"]["same_window"]
        assert panel["slope_per_thousand"] == same["slope_ticks_per_share"] * 1_000
        assert panel["intercept"] == same["intercept_ticks"] and panel["r_squared"] == same["r_squared"]
        slope, intercept = np.polyfit(panel["thousand_shares"], panel["ticks"], 1)
        assert (slope, intercept) == pytest.approx((panel["slope_per_thousand"], panel["intercept"]))
    # The same stock has other windows and another line on the other day.
    assert not np.array_equal(panels[0]["ticks"], panels[3]["ticks"])
    assert panels[0]["slope_per_thousand"] != pytest.approx(panels[3]["slope_per_thousand"], rel=0.2)


def test_with_two_days_the_scatter_figure_has_a_row_for_each_day(two_days: dict[str, Any]) -> None:
    panels = regression_plots.scatter_panels(two_days)
    figure = regression_plots.draw_scatter(panels)
    try:
        assert len(figure.axes) == 6
        for axis, panel in zip(figure.axes, panels):
            assert axis.get_title(loc="left") == f"{panel['ticker']}   R² {panel['r_squared']:.2f}"
            assert np.array_equal(axis.collections[0].get_offsets()[:, 1], panel["ticks"])
        # Each row is named by its day, at its first panel; the imbalance is named under the bottom row only.
        assert [[text.get_text() for text in axis.texts] for axis in figure.axes] == [
            ["27 March 2019"], [], [], ["21 June 2012"], [], []
        ]
        assert [axis.get_xlabel() for axis in figure.axes] == [""] * 3 + ["Imbalance (thousand shares)"] * 3
    finally:
        plt.close(figure)


def test_with_two_days_each_depth_panel_holds_its_own_days_points_and_law(two_days: dict[str, Any]) -> None:
    panels = regression_plots.depth_panels(two_days)
    assert [panel["day"] for panel in panels] == list(TWO_DAYS)
    for panel in panels:
        day = two_days["days"][panel["day"]]
        assert panel["tickers"] == ["AAA", "BBB", "CCC"]
        assert panel["law"] == day["depth_relation"]["across_stocks"]
        same = [day["stocks"][ticker]["windows"]["10s"]["same_window"] for ticker in panel["tickers"]]
        assert panel["stock_depth"] == [each["average_depth_shares"] for each in same]
        assert panel["stock_slope"] == [each["slope_ticks_per_share"] for each in same]
        # The two half hours of each stock, in the order of TWO_DAYS.
        assert panel["half_hour_depth"] == [depth for _, _, _, depths in TWO_DAYS[panel["day"]] for depth in depths]
        points = regressions.half_hour_points(day["stocks"], "10s", panel["day"])
        assert panel["half_hour_slope"] == [slope for _, _, slope in points]
    # Depths 200 and 400 average 300 on the first day; 300 and 450 average 375 on the second.
    assert panels[0]["stock_depth"][0] == pytest.approx(300.0) and panels[1]["stock_depth"][0] == pytest.approx(375.0)
    first, second = panels[0]["law"], panels[1]["law"]
    assert first["lam"] < 0 < second["lam"]
    both = two_days["depth_relation_both_days"]["across_stocks"]
    assert first != both and second != both


def test_with_two_days_the_depth_figure_draws_each_days_own_law_side_by_side(two_days: dict[str, Any]) -> None:
    panels = regression_plots.depth_panels(two_days)
    figure = regression_plots.draw_depth(panels)
    try:
        assert len(figure.axes) == 2
        for axis, panel in zip(figure.axes, panels):
            law = panel["law"]
            x, y = axis.lines[0].get_data()
            assert list(x) == [min(panel["stock_depth"]), max(panel["stock_depth"])]
            assert list(y) == pytest.approx([law["c"] / value ** law["lam"] for value in x])
            low, high = law["lam_interval_95"]
            assert axis.texts[0].get_text() == (
                f"slope = c / depth^λ\nλ = {law['lam']:.2f}  (95%: {low:.2f} to {high:.2f})"
            )
            assert axis.get_xlabel() == "Average shares at the best bid and ask (a side)"
        assert [axis.get_title(loc="left") for axis in figure.axes] == ["27 March 2019", "21 June 2012"]
        assert figure.axes[0].texts[0].get_text() != figure.axes[1].texts[0].get_text()
    finally:
        plt.close(figure)


def test_run_writes_both_pictures_and_says_what_it_drew(fitted: dict[str, Any]) -> None:
    drawn = regression_plots.run()
    assert drawn == {
        "price_change_vs_imbalance.png": {"panels": 3, "windows_drawn": 1_080},
        "slope_vs_depth.png": {"panels": 1, "stock_points": 3, "half_hour_points": 6},
    }
    for path in (regression_plots.scatter_path(), regression_plots.depth_path()):
        assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
        assert not path.with_name(path.name + ".partial").exists()


def test_a_figure_that_cannot_be_saved_leaves_the_earlier_one_whole(
    fitted: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    regression_plots.run()
    before = regression_plots.depth_path().read_bytes()

    def fails(self: object, *args: object, **kwargs: object) -> None:
        raise OSError("the disk is full")

    monkeypatch.setattr("matplotlib.figure.Figure.savefig", fails)
    with pytest.raises(OSError, match="disk is full"):
        regression_plots.run()
    assert regression_plots.depth_path().read_bytes() == before
