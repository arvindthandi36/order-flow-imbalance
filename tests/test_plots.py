"""Tests for the numbers behind the figures, and that the figures get drawn."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import to_hex, to_rgb
from matplotlib.figure import Figure

from ofi import config
from ofi.plots import (
    CONTEXT,
    MAIN,
    SHADE,
    Panel,
    binned,
    draw_session_profile,
    minute_of_day,
    multiple_label,
    relative_to_window,
    session_profile_figure,
    session_profile_panels,
    standing_alone,
    values_not_drawn,
)


def per_minute(rows: list[tuple[str, float, float, float, int, float]]) -> pd.DataFrame:
    """A per-minute table: (minute, seconds quoted, spread, depth, shares executed, mid change)."""
    return pd.DataFrame(
        rows,
        columns=["minute", "seconds_quoted", "spread_ticks", "depth_shares", "shares_executed", "mid_change_ticks"],
    )


NAN = float("nan")
FOUR_MINUTES = per_minute(
    [
        ("10:00", 60, 1.0, 100, 500, -0.5),
        ("10:01", 20, 4.0, 400, 100, 1.5),
        ("10:02", 60, 2.0, 200, 0, NAN),  # the mid price was not known at one end of this minute
        ("10:03", 0, NAN, NAN, 300, 2.0),  # nothing was quoted in this minute
    ]
)


def test_tick_labels_are_written_as_multiples() -> None:
    assert [multiple_label(value, 0) for value in (8, 2, 1, 0.5, 0.25, 0.0625)] == [
        "8×", "2×", "1×", "1/2×", "1/4×", "1/16×",
    ]  # fmt: skip


def test_minute_of_day_counts_minutes_from_midnight() -> None:
    assert minute_of_day(pd.Series(["09:30", "10:00", "15:59", "00:07"])).tolist() == [570, 600, 959, 7]


def test_minutes_are_combined_into_steps_by_the_time_each_was_quoted() -> None:
    steps = binned(FOUR_MINUTES, bin_minutes=2, open_minute=600)
    assert steps["middle_minute"].tolist() == [601.0, 603.0]  # the middles of 10:00-10:02 and 10:02-10:04
    # Step 1: 60 s at spread 1 and 20 s at spread 4 -> (1 x 60 + 4 x 20) / 80 = 1.75, not the plain average 2.5.
    #         depth (100 x 60 + 400 x 20) / 80 = 175; shares (500 + 100) / 2 minutes = 300 a minute;
    #         moves of 0.5 and 1.5 -> 1.0
    # Step 2: only the first minute was quoted -> spread 2, depth 200; shares (0 + 300) / 2 = 150;
    #         one move is unknown, so the average is over the other one -> 2.0
    assert steps["spread_ticks"].tolist() == pytest.approx([1.75, 2.0])
    assert steps["depth_shares"].tolist() == pytest.approx([175, 200])
    assert steps["shares_executed_per_minute"].tolist() == [300.0, 150.0]
    assert steps["abs_mid_change_ticks_per_minute"].tolist() == [1.0, 2.0]


def test_the_move_of_a_step_is_the_average_of_its_one_minute_moves_not_the_middle_one() -> None:
    # Moves of 0, 0 and -3 ticks: their sizes average 1. The middle one is 0.
    quiet = per_minute(
        [("10:00", 60, 1.0, 100, 0, 0.0), ("10:01", 60, 1.0, 100, 0, 0.0), ("10:02", 60, 1.0, 100, 0, -3.0)]
    )
    assert binned(quiet, bin_minutes=3, open_minute=600)["abs_mid_change_ticks_per_minute"].tolist() == [1.0]


def test_shares_are_averaged_over_the_minutes_a_step_has() -> None:
    # Without the line for 10:01 the first step holds one minute: 500 shares in one minute, not 250 a minute.
    steps = binned(FOUR_MINUTES.iloc[[0, 2, 3]], bin_minutes=2, open_minute=600)
    assert steps["shares_executed_per_minute"].tolist() == [500.0, 150.0]


def test_a_step_with_no_quote_at_all_has_no_spread() -> None:
    steps = binned(FOUR_MINUTES.iloc[3:], bin_minutes=1, open_minute=603)
    assert steps["spread_ticks"].isna().all()
    assert steps["depth_shares"].isna().all()
    assert steps["shares_executed_per_minute"].tolist() == [300.0]


def test_each_step_is_divided_by_the_average_over_the_window() -> None:
    # The window is 10:01-10:03. Over it: spread (4 x 20 + 2 x 60) / 80 = 2.5, depth 250,
    # shares (100 + 0) / 2 = 50 a minute, and one known move, of 1.5.
    relative = relative_to_window(FOUR_MINUTES, bin_minutes=2, open_minute=600, start_minute=601, end_minute=603)
    assert relative["middle_minute"].tolist() == [601.0, 603.0]
    assert relative["spread_ticks"].tolist() == pytest.approx([1.75 / 2.5, 2.0 / 2.5])
    assert relative["depth_shares"].tolist() == pytest.approx([175 / 250, 200 / 250])
    assert relative["shares_executed_per_minute"].tolist() == pytest.approx([300 / 50, 150 / 50])
    assert relative["abs_mid_change_ticks_per_minute"].tolist() == pytest.approx([1.0 / 1.5, 2.0 / 1.5])
    # With one-minute steps, a step that is the whole window is exactly 1.
    whole = relative_to_window(FOUR_MINUTES, bin_minutes=1, open_minute=600, start_minute=600, end_minute=601)
    assert whole.iloc[0].tolist() == [600.5, 1.0, 1.0, 1.0, 1.0]


def test_a_stock_with_an_average_of_zero_has_no_multiples() -> None:
    # No shares were executed between 10:02 and 10:03, so no step is a multiple of that average.
    relative = relative_to_window(FOUR_MINUTES, bin_minutes=1, open_minute=600, start_minute=602, end_minute=603)
    assert relative["shares_executed_per_minute"].isna().all()
    assert relative["spread_ticks"].tolist()[:3] == [0.5, 2.0, 1.0]  # the other measures are not affected


# --- the session figure ------------------------------------------------------
# A session of four minutes from 10:00:00 with one minute left out at each end, so the minutes
# kept are 10:01 and 10:02. Three stocks on two days, every minute quoted throughout. For each
# stock, minute by minute: (spread, depth, shares executed, change in the mid price).
FIGURE_DAYS: dict[str, dict[str, list[tuple[float, float, int, float]]]] = {
    "2019-03-27": {
        "AAA": [(3, 400, 100, 2), (1, 300, 100, -1), (3, 100, 100, 1), (4, 300, 0, 3)],
        "BBB": [(2, 100, 300, NAN), (2, 100, 100, 2), (2, 100, 100, -2), (8, 100, 100, 1)],
        "CCC": [(8, 50, 100, 1), (4, 50, 50, 1), (4, 150, 150, 3), (4, 150, 150, -4)],
    },
    "2012-06-21": {
        "AAA": [(1, 100, 100, 1), (1, 100, 100, 1), (1, 100, 100, 1), (1, 100, 100, 1)],
        "BBB": [(4, 100, 200, 3), (2, 200, 100, 1), (2, 200, 100, 1), (1, 400, 400, 2)],
        "CCC": [(1, 600, 50, 4), (2, 200, 100, 2), (2, 200, 100, 2), (6, 100, 100, 1)],
    },
}
# What each line should be: the minute's value over the stock's average of 10:01 and 10:02.
# AAA on the first day, for example: spreads of 3, 1, 3, 4 against an average of (1 + 3) / 2 = 2.
EXPECTED_LINES: dict[str, dict[str, dict[str, list[float]]]] = {
    "2019-03-27": {
        "spread_ticks": {"AAA": [1.5, 0.5, 1.5, 2], "BBB": [1, 1, 1, 4], "CCC": [2, 1, 1, 1]},
        "depth_shares": {"AAA": [2, 1.5, 0.5, 1.5], "BBB": [1, 1, 1, 1], "CCC": [0.5, 0.5, 1.5, 1.5]},
        "shares_executed_per_minute": {"AAA": [1, 1, 1, 0], "BBB": [3, 1, 1, 1], "CCC": [1, 0.5, 1.5, 1.5]},
        # The sizes of the moves: AAA 2, 1, 1, 3 against 1; BBB unknown, 2, 2, 1 against 2; CCC 1, 1, 3, 4 against 2.
        "abs_mid_change_ticks_per_minute": {"AAA": [2, 1, 1, 3], "BBB": [NAN, 1, 1, 0.5], "CCC": [0.5, 0.5, 1.5, 2]},
    },
    "2012-06-21": {
        "spread_ticks": {"AAA": [1, 1, 1, 1], "BBB": [2, 1, 1, 0.5], "CCC": [0.5, 1, 1, 3]},
        "depth_shares": {"AAA": [1, 1, 1, 1], "BBB": [0.5, 1, 1, 2], "CCC": [3, 1, 1, 0.5]},
        "shares_executed_per_minute": {"AAA": [1, 1, 1, 1], "BBB": [2, 1, 1, 4], "CCC": [0.5, 1, 1, 1]},
        "abs_mid_change_ticks_per_minute": {"AAA": [1, 1, 1, 1], "BBB": [3, 1, 1, 2], "CCC": [2, 1, 1, 0.5]},
    },
}
# The middle one of the three stocks at each minute. It is not their average (first day, spread at
# 10:01: the middle of 0.5, 1 and 1 is 1, their average 0.83), and not the first stock's line.
# A value of zero takes part like any other (shares at 10:03: the middle of 0, 1 and 1.5 is 1).
# Where one stock's value is unknown, it is the middle of the others (moves at 10:00: 2 and 0.5).
EXPECTED_MEDIANS: dict[str, dict[str, list[float]]] = {
    "2019-03-27": {
        "spread_ticks": [1.5, 1, 1, 2],
        "depth_shares": [1, 1, 1, 1.5],
        "shares_executed_per_minute": [1, 1, 1, 1],
        "abs_mid_change_ticks_per_minute": [1.25, 1, 1, 2],
    },
    "2012-06-21": {
        "spread_ticks": [1, 1, 1, 1],
        "depth_shares": [1, 1, 1, 1],
        "shares_executed_per_minute": [1, 1, 1, 1],
        "abs_mid_change_ticks_per_minute": [2, 1, 1, 1],
    },
}
TITLES: dict[str, str] = {
    "spread_ticks": "Quoted spread",
    "depth_shares": "Shares at the best bid and ask",
    "shares_executed_per_minute": "Shares traded against displayed orders",
    "abs_mid_change_ticks_per_minute": "Size of one-minute moves in the mid price",
}
MINUTE_MIDDLES = [10 + 0.5 / 60, 10 + 1.5 / 60, 10 + 2.5 / 60, 10 + 3.5 / 60]  # in hours after midnight


def figure_table() -> pd.DataFrame:
    """The per-minute table of FIGURE_DAYS, laid out as ofi.profile writes it."""
    clock = ["10:00", "10:01", "10:02", "10:03"]
    parts = [
        per_minute([(minute, 60, *values) for minute, values in zip(clock, minutes)]).assign(day=day, ticker=ticker)
        for day, stocks in FIGURE_DAYS.items()
        for ticker, minutes in stocks.items()
    ]
    return pd.concat(parts, ignore_index=True)


@pytest.fixture
def four_minute_session(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "MARKET_OPEN_S", 36_000)  # 10:00:00
    monkeypatch.setattr(config, "MARKET_CLOSE_S", 36_240)  # 10:04:00
    monkeypatch.setattr(config, "SESSION_TRIM_MINUTES", 1)


def test_each_panel_holds_every_stock_against_its_own_average_and_the_middle_stock(four_minute_session: None) -> None:
    panels = session_profile_panels(figure_table(), bin_minutes=1)
    # One panel per measure and day: measure by measure from the top, and the two days side by side.
    assert [(panel.measure, panel.day) for panel in panels] == [
        (measure, day) for measure in TITLES for day in ("2019-03-27", "2012-06-21")
    ]
    for panel in panels:
        assert panel.title == TITLES[panel.measure]
        assert panel.hours.tolist() == pytest.approx(MINUTE_MIDDLES)
        assert list(panel.stocks.columns) == ["AAA", "BBB", "CCC"]
        for ticker, expected in EXPECTED_LINES[panel.day][panel.measure].items():
            np.testing.assert_allclose(panel.stocks[ticker], expected, rtol=1e-12, equal_nan=True)
        np.testing.assert_allclose(panel.median, EXPECTED_MEDIANS[panel.day][panel.measure], rtol=1e-12)
    # One value is zero (AAA traded no shares at 10:03 on the first day) and one is not known
    # (BBB's first move on the first day).
    assert values_not_drawn(panels) == {"values_of_zero_not_drawn": 1, "values_not_known": 1}


def test_longer_steps_are_averages_over_their_minutes(four_minute_session: None) -> None:
    panels = session_profile_panels(figure_table(), bin_minutes=2)
    spread = panels[0]
    assert spread.hours.tolist() == pytest.approx([10 + 1 / 60, 10 + 3 / 60])
    # AAA on the first day: (3 + 1) / 2 = 2 and (3 + 4) / 2 = 3.5, against its average of 2.
    assert spread.stocks["AAA"].tolist() == pytest.approx([1.0, 1.75])


def test_every_value_that_cannot_be_drawn_is_counted() -> None:
    hours = pd.Series([10.0, 10.5, 11.0])
    stocks = pd.DataFrame({"AAA": [0.0, 0.0, 1.0], "BBB": [1.0, NAN, NAN]})  # two zeros in one stock, two unknown
    panel = Panel("spread_ticks", "Quoted spread", "2019-03-27", hours, stocks, stocks.median(axis=1))
    assert values_not_drawn([panel, panel]) == {"values_of_zero_not_drawn": 4, "values_not_known": 4}
    assert values_not_drawn([]) == {"values_of_zero_not_drawn": 0, "values_not_known": 0}


def test_the_figure_draws_what_the_panels_hold(four_minute_session: None) -> None:
    panels = session_profile_panels(figure_table(), bin_minutes=1)
    figure = draw_session_profile(panels, bin_minutes=1)
    try:
        assert len(figure.axes) == len(panels) == 8  # four measures down, two days across
        for panel, axis in zip(panels, figure.axes):
            assert axis.get_yscale() == "log"
            assert axis.get_xlim() == pytest.approx((10.0, 10 + 4 / 60))  # the whole session
            reference, *stock_lines, median_line = axis.lines
            # The dashed line at 1: the stock's own average.
            assert (list(reference.get_ydata()), reference.is_dashed()) == ([1, 1], True)
            # One grey line per stock, with nothing drawn where the value is zero.
            assert [line.get_color() for line in stock_lines] == [CONTEXT] * 3
            for ticker, line in zip(panel.stocks, stock_lines):
                np.testing.assert_array_equal(line.get_xdata(), panel.hours)
                np.testing.assert_array_equal(line.get_ydata(), panel.stocks[ticker].where(panel.stocks[ticker] > 0))
            # The blue line is the median.
            assert (median_line.get_color(), median_line.is_dashed()) == (MAIN, False)
            np.testing.assert_array_equal(median_line.get_ydata(), panel.median)
            # The minutes left out are shaded: 10:00 to 10:01 and 10:03 to 10:04.
            shaded = [(patch.get_x(), patch.get_x() + patch.get_width()) for patch in axis.patches]
            assert shaded == [pytest.approx((10.0, 10 + 1 / 60)), pytest.approx((10 + 3 / 60, 10 + 4 / 60))]
        # The zero is left out of AAA's line of shares on the first day, the fifth panel.
        assert np.isnan(figure.axes[4].lines[1].get_ydata()[3])
        # Each row is titled on its left panel, and each day is named above its column.
        assert [figure.axes[2 * row].get_title(loc="left") for row in range(4)] == list(TITLES.values())
        assert figure.axes[0].texts[0].get_text().startswith("27 March 2019")
        assert figure.axes[1].texts[0].get_text().startswith("21 June 2012")
        note = figure.texts[1].get_text()
        assert "1-minute steps" in note and "between 10:01 and 10:03" in note
    finally:
        plt.close(figure)


def one_day_panels(hours: list[float], stocks: pd.DataFrame, median: pd.Series | None = None) -> list[Panel]:
    """The same lines in each of the four rows of the figure, for one day."""
    middle = stocks.median(axis=1) if median is None else median
    return [Panel(measure, title, "2019-03-27", pd.Series(hours), stocks, middle) for measure, title in TITLES.items()]


def test_values_with_no_neighbour_to_be_joined_to_are_found() -> None:
    assert standing_alone(pd.Series([1.0, 2.0, NAN, 3.0, 0.0, 4.0, 5.0])) == [3]  # between an unknown and a zero
    assert standing_alone(pd.Series([1.0, NAN, 2.0, 3.0, 0.0, 4.0])) == [0, 5]  # the two ends
    assert standing_alone(pd.Series([2.0])) == [0]  # a series of one step
    assert standing_alone(pd.Series([1.0, 2.0, 3.0])) == []
    assert standing_alone(pd.Series([0.0, NAN, 0.0])) == []  # a zero is not drawn, alone or not
    assert standing_alone(pd.Series([], dtype=float)) == []


def ink_near(figure: Figure, axis: Axes, hour: float, value: float, colour: str) -> bool:
    """Whether the picture has the colour within three pixels of where the value belongs."""
    canvas = FigureCanvasAgg(figure)
    canvas.draw()
    picture = np.asarray(canvas.buffer_rgba())[::-1, :, :3]  # row 0 at the bottom, as matplotlib counts
    across, up = (int(round(place)) for place in axis.transData.transform((hour, value)))
    wanted = np.array(to_rgb(colour)) * 255
    nearby = picture[up - 3 : up + 4, across - 3 : across + 4].reshape(-1, 3)
    return bool((np.abs(nearby - wanted).max(axis=1) <= 2).any())


def test_a_value_with_no_neighbour_is_drawn_as_a_dot() -> None:
    # AAA's 2 at 11:00 stands between an unknown value and a zero. Its 0.5 at 14:00 is the last
    # value, after a zero. BBB is known and above zero throughout.
    hours = [10.0, 11.0, 12.0, 13.0, 14.0]
    stocks = pd.DataFrame({"AAA": [NAN, 2.0, 0.0, 0.0, 0.5], "BBB": [1.0, 1.0, 1.0, 1.0, 1.0]})
    # The median is cut in the same way: only its value at 12:00 can be drawn.
    median = pd.Series([0.0, NAN, 1.5, 0.0, NAN])
    figure = draw_session_profile(one_day_panels(hours, stocks, median), bin_minutes=60)
    try:
        for axis in figure.axes:
            _, first, second, median_line = axis.lines
            assert [line.get_marker() for line in (first, second, median_line)] == ["o", "o", "o"]
            assert first.get_markevery() == [1, 4]
            assert second.get_markevery() == []  # a value that is part of a line gets no dot
            assert median_line.get_markevery() == [2]
            assert first.get_markerfacecolor() == CONTEXT and median_line.get_markerfacecolor() == MAIN
        axis = figure.axes[0]
        assert ink_near(figure, axis, 11.0, 2.0, CONTEXT)
        assert ink_near(figure, axis, 14.0, 0.5, CONTEXT)
        assert ink_near(figure, axis, 12.0, 1.5, MAIN)
        # BBB's line passes 13:00 at 1, and there is nothing at 13:00 at 2.
        assert not ink_near(figure, axis, 13.0, 2.0, CONTEXT)
    finally:
        plt.close(figure)


def test_the_hours_of_the_real_session_are_labelled_and_the_legend_names_what_is_drawn() -> None:
    hours = [9.75, 12.0, 15.75]
    stocks = pd.DataFrame({"AAA": [2.0, 1.0, 2.0], "BBB": [4.0, 1.0, 1.0]})
    figure = draw_session_profile(one_day_panels(hours, stocks), bin_minutes=30)
    try:
        figure.canvas.draw()
        bottom = figure.axes[-1]
        # The session runs from 09:30 to 16:00: every second hour in it is marked, as a time of day.
        assert bottom.get_xlim() == pytest.approx((9.5, 16.0))
        assert bottom.get_xticks().tolist() == [10, 12, 14, 16]
        assert [label.get_text() for label in bottom.get_xticklabels()] == ["10:00", "12:00", "14:00", "16:00"]
        assert bottom.get_xlabel() == "Time of day (New York)"
        (legend,) = figure.legends
        assert [text.get_text() for text in legend.get_texts()] == [
            "the middle one of the stocks (median)",
            "each stock",
            "the stock's own average (1×)",
            "left out of the analysis",
        ]
        # Each name stands beside a sample of what it names: the blue line, a grey line, the dashed line, the shade.
        median_key, stock_key, average_key, shade_key = legend.legend_handles
        assert (median_key.get_color(), stock_key.get_color()) == (MAIN, CONTEXT)
        assert average_key.is_dashed() and not median_key.is_dashed() and not stock_key.is_dashed()
        assert to_hex(shade_key.get_facecolor()) == SHADE
        assert to_hex(figure.axes[0].patches[0].get_facecolor()) == SHADE
    finally:
        plt.close(figure)


def test_a_row_with_nothing_to_draw_still_gets_a_scale(four_minute_session: None) -> None:
    table = figure_table()
    table["shares_executed"] = 0  # nobody traded: every multiple of the average is unknown
    panels = session_profile_panels(table, bin_minutes=1)
    assert values_not_drawn(panels)["values_not_known"] == 1 + 6 * 4  # BBB's first move, and all 24 share values
    figure = draw_session_profile(panels, bin_minutes=1)
    try:
        assert figure.axes[4].get_ylim() == pytest.approx((0.5, 2.0))  # the row of shares
        assert figure.axes[0].get_ylim() == pytest.approx((0.5, 4.0))  # the row of spreads is as before
    finally:
        plt.close(figure)


def test_the_session_figure_is_written_as_a_picture_and_reports_what_it_could_not_show(
    tmp_path: Path, four_minute_session: None
) -> None:
    target = tmp_path / "figures" / "profile.png"
    assert session_profile_figure(figure_table(), target, bin_minutes=1) == {
        "step_minutes": 1,
        "values_of_zero_not_drawn": 1,
        "values_not_known": 1,
    }
    assert target.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert [entry.name for entry in target.parent.iterdir()] == ["profile.png"]  # no half-written file is left
    assert plt.get_fignums() == []  # and no figure is left open
    # In two-minute steps no value is zero or unknown. The step length reported is the one drawn.
    assert session_profile_figure(figure_table(), target, bin_minutes=2) == {
        "step_minutes": 2,
        "values_of_zero_not_drawn": 0,
        "values_not_known": 0,
    }


def test_a_figure_that_cannot_be_saved_leaves_the_earlier_one_whole(
    tmp_path: Path, four_minute_session: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "profile.png"
    session_profile_figure(figure_table(), target, bin_minutes=1)
    earlier = target.read_bytes()

    def interrupted(self: Figure, destination: Path, **settings: object) -> None:
        Path(destination).write_bytes(b"half a picture")
        raise OSError("the disk is full")

    monkeypatch.setattr(Figure, "savefig", interrupted)
    with pytest.raises(OSError, match="the disk is full"):
        session_profile_figure(figure_table(), target, bin_minutes=2)
    assert target.read_bytes() == earlier  # the picture under the final name is untouched
    assert plt.get_fignums() == []  # the figure that could not be saved is not left open
