"""Tests for the two figures of the regressions, on the made-up windows of tests/test_regressions.py."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.colors import to_hex

from ofi import regression_plots, regressions
from ofi.plots import CONTEXT, MAIN

from test_regressions import save_stock, short_project  # short_project is a fixture, used by name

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
    assert panel["law"] == fitted["days"]["2019-03-27"]["depth_relation"]["across_half_hours_of_all_stocks"]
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
