"""Tests for the numbers behind the figures, and that the figures get drawn."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from ofi import config
from ofi.plots import binned, minute_of_day, multiple_label, relative_to_window, session_profile_figure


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


def test_the_session_figure_is_drawn_and_reports_what_it_could_not_show(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(config, "MARKET_OPEN_S", 36_000)  # a session of four minutes from 10:00:00
    monkeypatch.setattr(config, "MARKET_CLOSE_S", 36_240)
    monkeypatch.setattr(config, "SESSION_TRIM_MINUTES", 1)
    table = pd.concat(
        [FOUR_MINUTES.assign(day=day, ticker=ticker) for day in config.DAYS for ticker in ("AAA", "BBB")],
        ignore_index=True,
    )
    target = tmp_path / "figures" / "profile.png"
    # In one-minute steps each stock has one value of zero: no shares were executed at 10:02.
    assert session_profile_figure(table, target, bin_minutes=1) == {"values_of_zero_not_drawn": 4}
    assert target.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert [entry.name for entry in target.parent.iterdir()] == ["profile.png"]  # no half-written file is left
    # In two-minute steps no value is zero.
    assert session_profile_figure(table, target, bin_minutes=2) == {"values_of_zero_not_drawn": 0}
