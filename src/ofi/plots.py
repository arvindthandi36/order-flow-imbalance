"""The figures of the report. Each is drawn from numbers a step of the analysis has produced.

One look for every figure: a white surface, grey hairlines for the grid, grey
for context, and one blue for the thing the figure is about.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # draw straight to a file: no window is opened

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

from ofi import config
from ofi.session import NS, analysis_window_ns, regular_hours_ns

INK = "#191919"  # titles
SECOND_INK = "#666666"  # axis labels, notes, reference lines
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
CONTEXT = "#c2c2c2"  # lines that are background to the main one
SHADE = "#efefef"  # stretches of time that are left out
MAIN = "#257de0"  # the line the figure is about

# How a value is drawn that has no neighbour to be joined to by a line: a dot in the line's colour.
LONE_DOT: dict[str, Any] = {"marker": "o", "markersize": 4, "markeredgewidth": 0}

STYLE: dict[Any, Any] = {  # matplotlib settings, by name
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 9.5,
    "text.color": INK,
    "axes.edgecolor": AXIS,
    "axes.labelcolor": SECOND_INK,
    "axes.linewidth": 0.8,
    "axes.titlesize": 10,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "xtick.color": SECOND_INK,
    "ytick.color": SECOND_INK,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "grid.linestyle": "-",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "lines.solid_capstyle": "round",
    "lines.solid_joinstyle": "round",
}

DAY_TITLES: dict[str, str] = {
    config.ITCH_DAY: "27 March 2019\nbooks rebuilt here from Nasdaq's file",
    config.LOBSTER_DAY: "21 June 2012\nbooks rebuilt by LOBSTER",
}

# The measures drawn, top to bottom: the name of the column made by `binned`, and its title.
PROFILE_ROWS: tuple[tuple[str, str], ...] = (
    ("spread_ticks", "Quoted spread"),
    ("depth_shares", "Shares at the best bid and ask"),
    ("shares_executed_per_minute", "Shares traded against displayed orders"),
    ("abs_mid_change_ticks_per_minute", "Size of one-minute moves in the mid price"),
)


def multiple_label(value: float, _position: int) -> str:
    """A power of two as a multiple: 4 -> '4×', 1 -> '1×', 0.25 -> '1/4×'."""
    return f"{value:g}×" if value >= 1 else f"1/{1 / value:g}×"


def minute_of_day(clock_text: pd.Series) -> pd.Series:
    """'09:30' -> 570: minutes after midnight."""
    parts = clock_text.str.split(":", expand=True).astype(int)
    return parts[0] * 60 + parts[1]


def binned(minutes: pd.DataFrame, bin_minutes: int, open_minute: int) -> pd.DataFrame:
    """Combine one stock's per-minute table into steps of `bin_minutes` minutes.

    Spread and depth are averaged with each minute weighted by the seconds it
    was quoted, which gives the time-weighted average over the whole step.
    Shares are averaged per minute. The size of the mid-price move is the
    average of the one-minute moves, whatever their direction, over the minutes
    where it is known.
    """
    minute = minute_of_day(minutes["minute"])
    step = (minute - open_minute) // bin_minutes
    weight = minutes["seconds_quoted"]
    grouped = pd.DataFrame(
        {
            "step": step,
            "weight": weight,
            "spread_x_weight": minutes["spread_ticks"].fillna(0) * weight,
            "depth_x_weight": minutes["depth_shares"].fillna(0) * weight,
            "shares": minutes["shares_executed"],
            "move": minutes["mid_change_ticks"].abs(),
        }
    ).groupby("step")
    totals = grouped[["weight", "spread_x_weight", "depth_x_weight", "shares"]].sum()
    return pd.DataFrame(
        {
            "middle_minute": open_minute + (totals.index + 0.5) * bin_minutes,
            "spread_ticks": totals["spread_x_weight"] / totals["weight"],
            "depth_shares": totals["depth_x_weight"] / totals["weight"],
            "shares_executed_per_minute": totals["shares"] / grouped["shares"].count(),
            "abs_mid_change_ticks_per_minute": grouped["move"].mean(),  # the mean leaves out unknown minutes
        }
    ).reset_index(drop=True)


def relative_to_window(
    minutes: pd.DataFrame, bin_minutes: int, open_minute: int, start_minute: int, end_minute: int
) -> pd.DataFrame:
    """One stock's measures in steps of `bin_minutes`, each divided by its average over [start, end).

    The average over the window is worked out from the same per-minute table,
    by the same rules as each step: it is the single step that spans the window.
    Where that average is zero or not known, no multiple of it exists, and the
    measure is "not a number" at every step.
    """
    steps = binned(minutes, bin_minutes, open_minute)
    minute = minute_of_day(minutes["minute"])
    inside = minutes[(minute >= start_minute) & (minute < end_minute)]
    window = binned(inside, end_minute - start_minute, start_minute).iloc[0]
    measures = [name for name, _ in PROFILE_ROWS]
    baseline = window[measures].astype(float)
    relative = steps[measures] / baseline.where(baseline > 0)
    relative.insert(0, "middle_minute", steps["middle_minute"])
    return relative


@dataclasses.dataclass(frozen=True)
class Panel:
    """What one panel of the session figure shows: one measure on one day."""

    measure: str  # the name of the column made by `binned`
    title: str
    day: str
    hours: pd.Series  # the middle of each step, in hours after midnight
    stocks: pd.DataFrame  # one column per stock: each step as a multiple of the stock's own average
    median: pd.Series  # the middle value of the stocks at each step


def session_minutes() -> tuple[int, int, int, int]:
    """The open, the start of the hours kept, their end, and the close, in minutes after midnight."""
    open_minute, close_minute = (int(edge // (60 * NS)) for edge in regular_hours_ns())
    start_minute, end_minute = (int(edge // (60 * NS)) for edge in analysis_window_ns())
    return open_minute, start_minute, end_minute, close_minute


def session_profile_panels(profile: pd.DataFrame, bin_minutes: int) -> list[Panel]:
    """The numbers the session figure shows: one panel per measure (top to bottom) and day (left to right).

    `profile` is the per-minute table of ofi.profile. Every line is one stock,
    in steps of `bin_minutes` minutes, divided by that stock's own average over
    the hours the analysis keeps, so stocks with very different prices and
    sizes share one scale. The median is the middle value of the stocks at
    each step, among those whose value is known there. A value of zero is a
    value like any other and takes part in the median, although the figure
    cannot show it.
    """
    open_minute, start_minute, end_minute, _ = session_minutes()
    days = [day for day in config.DAYS if day in set(profile["day"])]
    relative: dict[str, dict[str, pd.DataFrame]] = {day: {} for day in days}
    for (day, ticker), minutes in profile.groupby(["day", "ticker"], sort=False):
        if day in relative:
            relative[str(day)][str(ticker)] = relative_to_window(
                minutes, bin_minutes, open_minute, start_minute, end_minute
            )
    panels = []
    for measure, title in PROFILE_ROWS:
        for day in days:
            stocks = pd.DataFrame({ticker: steps[measure] for ticker, steps in relative[day].items()})
            hours = next(iter(relative[day].values()))["middle_minute"] / 60
            panels.append(Panel(measure, title, day, hours, stocks, stocks.median(axis=1)))
    return panels


def standing_alone(values: pd.Series) -> list[int]:
    """The positions of the values that can be drawn but have no neighbour that can.

    A value can be drawn if it is known and above zero. A line joins each such
    value to the next one. One with nothing drawn on either side of it, or at
    an end of the series with nothing drawn beside it, is joined to nothing,
    so a line alone would leave it out of the picture.
    """
    drawn = (values > 0).to_numpy()
    beside = np.concatenate(([False], drawn, [False]))
    return [int(place) for place in np.flatnonzero(drawn & ~beside[:-2] & ~beside[2:])]


def values_not_drawn(panels: list[Panel]) -> dict[str, int]:
    """How many of the stocks' values the figure cannot show, by reason.

    A value of zero has no place on a logarithmic scale. A value that is not
    known has no place on any: nothing was quoted in the step, no change in
    the mid price is known in it, or the stock's own average is zero or unknown.
    Every other value is shown: as part of a line, or as a dot where it has no
    neighbour to be joined to (standing_alone).
    """
    return {
        "values_of_zero_not_drawn": sum(int((panel.stocks == 0).sum().sum()) for panel in panels),
        "values_not_known": sum(int(panel.stocks.isna().sum().sum()) for panel in panels),
    }


def draw_session_profile(panels: list[Panel], bin_minutes: int) -> Figure:
    """Draw the panels of session_profile_panels as one figure.

    The vertical scale is logarithmic: half and double are the same distance
    from 1. Values of zero cannot be placed on it and are left out. A value
    with nothing drawn on either side of it is drawn as a dot, because a line
    needs two points. That holds for the stocks' lines and for the median.
    """
    open_minute, start_minute, end_minute, close_minute = session_minutes()
    days = list(dict.fromkeys(panel.day for panel in panels))  # each day once, in the order of the panels
    with plt.rc_context(STYLE):
        figure, axes = plt.subplots(
            len(PROFILE_ROWS), len(days), figsize=(9, 10.6), sharex=True, sharey="row", squeeze=False
        )
        for row in range(len(PROFILE_ROWS)):
            lowest, highest = np.inf, -np.inf
            for column in range(len(days)):
                axis = axes[row][column]
                panel = panels[row * len(days) + column]
                lines = panel.stocks.where(panel.stocks > 0)
                # What is left out of the analysis, behind everything else.
                for left, right in ((open_minute, start_minute), (end_minute, close_minute)):
                    if right > left:
                        axis.axvspan(left / 60, right / 60, color=SHADE, linewidth=0, zorder=0)
                axis.axhline(1, color=SECOND_INK, linewidth=1.5, dashes=(4, 2.7), zorder=1)
                # A dot (LONE_DOT) is drawn only at the places standing_alone names.
                for ticker in lines.columns:
                    alone = standing_alone(lines[ticker])
                    axis.plot(
                        panel.hours, lines[ticker], color=CONTEXT, linewidth=1, zorder=2, markevery=alone, **LONE_DOT
                    )
                median = panel.median.where(panel.median > 0)
                alone = standing_alone(median)
                axis.plot(panel.hours, median, color=MAIN, linewidth=2, zorder=3, markevery=alone, **LONE_DOT)
                lowest = min(lowest, float(lines.min().min()))
                highest = max(highest, float(lines.max().max()))
                axis.grid(True, axis="y", zorder=0)
                axis.set_axisbelow(True)
                for side in ("top", "right", "left"):
                    axis.spines[side].set_visible(False)
                if column == 0:
                    axis.set_title(panel.title, pad=6)
                if row == 0:
                    axis.annotate(
                        DAY_TITLES.get(panel.day, panel.day),
                        xy=(0.5, 1.0),
                        xycoords="axes fraction",
                        xytext=(0, 26),
                        textcoords="offset points",
                        ha="center",
                        va="bottom",
                        color=SECOND_INK,
                    )
            # One scale for the whole row: powers of two that cover every line, and at least 1/2x to 2x.
            if not (np.isfinite(lowest) and np.isfinite(highest)):
                lowest = highest = 1.0  # nothing could be drawn in this row
            low_power = min(int(np.floor(np.log2(lowest))), -1)
            high_power = max(int(np.ceil(np.log2(highest))), 1)
            ticks = [2.0**power for power in range(low_power, high_power + 1)]
            for axis in axes[row]:
                axis.set_yscale("log")
                axis.set_ylim(ticks[0], ticks[-1])
                axis.yaxis.set_major_locator(FixedLocator(ticks))
                axis.yaxis.set_minor_locator(NullLocator())
                axis.yaxis.set_major_formatter(FuncFormatter(multiple_label))
        hours = [hour for hour in range(10, 17, 2) if open_minute <= hour * 60 <= close_minute]
        for axis in axes[-1]:
            axis.set_xlim(open_minute / 60, close_minute / 60)
            axis.xaxis.set_major_locator(FixedLocator(hours))
            axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{int(value):02d}:00"))
            axis.set_xlabel("Time of day (New York)")

        figure.suptitle(
            "The first and last half hours of the session against the rest of the day",
            x=0.012,
            y=0.995,
            ha="left",
            va="top",
            fontsize=13,
            fontweight="bold",
        )
        figure.text(
            0.012,
            0.968,
            f"Each stock in {bin_minutes}-minute steps, as a multiple of its own average between "
            f"{start_minute // 60:02d}:{start_minute % 60:02d} and {end_minute // 60:02d}:{end_minute % 60:02d}. "
            "The vertical scale is logarithmic.",
            ha="left",
            va="top",
            color=SECOND_INK,
        )
        figure.legend(
            handles=[
                Line2D([], [], color=MAIN, linewidth=2, label="the middle one of the stocks (median)"),
                Line2D([], [], color=CONTEXT, linewidth=1, label="each stock"),
                Line2D([], [], color=SECOND_INK, linewidth=1.5, dashes=(4, 2.7), label="the stock's own average (1×)"),
                Patch(facecolor=SHADE, edgecolor="none", label="left out of the analysis"),
            ],
            loc="upper left",
            bbox_to_anchor=(0.005, 0.952),
            ncols=4,
            frameon=False,
            handlelength=1.8,
            columnspacing=1.4,
            labelcolor=SECOND_INK,
        )
        figure.subplots_adjust(left=0.065, right=0.97, top=0.855, bottom=0.055, hspace=0.3, wspace=0.07)
    return figure


def session_profile_figure(profile: pd.DataFrame, path: Path, bin_minutes: int) -> dict[str, int]:
    """Draw how spread, depth, trading and price moves change through the session on each day.

    The numbers come from session_profile_panels and the drawing from
    draw_session_profile. Returns the step length drawn, in minutes, and how
    many values could not be drawn, by reason (values_not_drawn).
    """
    panels = session_profile_panels(profile, bin_minutes)
    figure = draw_session_profile(panels, bin_minutes)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Written under a temporary name and renamed when complete, so that a run that stops
    # half way leaves no cut-off picture under the final name.
    partial = path.with_name(path.name + ".partial")
    try:
        with plt.rc_context(STYLE):
            figure.savefig(partial, dpi=200, format=path.suffix.lstrip("."))
    finally:
        plt.close(figure)
    partial.replace(path)
    return {"step_minutes": bin_minutes, **values_not_drawn(panels)}
