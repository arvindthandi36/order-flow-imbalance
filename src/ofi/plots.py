"""The figures of the report. Each is drawn from numbers a step of the analysis has produced.

One look for every figure: a white surface, grey hairlines for the grid, grey
for context, and one blue for the thing the figure is about.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # draw straight to a file: no window is opened

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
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
    """
    steps = binned(minutes, bin_minutes, open_minute)
    minute = minute_of_day(minutes["minute"])
    inside = minutes[(minute >= start_minute) & (minute < end_minute)]
    window = binned(inside, end_minute - start_minute, start_minute).iloc[0]
    measures = [name for name, _ in PROFILE_ROWS]
    relative = steps[measures] / window[measures]
    relative.insert(0, "middle_minute", steps["middle_minute"])
    return relative


def session_profile_figure(profile: pd.DataFrame, path: Path, bin_minutes: int = 5) -> dict[str, int]:
    """Draw how spread, depth, trading and price moves change through the session on each day.

    `profile` is the per-minute table of ofi.profile. Every line is one stock,
    in steps of `bin_minutes` minutes, divided by that stock's own average over
    the hours the analysis keeps, so stocks with very different prices and
    sizes share one scale. The scale is logarithmic: half and double are the
    same distance from 1.

    Returns how many values could not be drawn because they are zero, which a
    logarithmic scale has no place for.
    """
    open_minute, close_minute = (int(edge // (60 * NS)) for edge in regular_hours_ns())
    start_minute, end_minute = (int(edge // (60 * NS)) for edge in analysis_window_ns())
    days = [day for day in config.DAYS if day in set(profile["day"])]
    relative: dict[tuple[str, str], pd.DataFrame] = {}
    for (day, ticker), minutes in profile.groupby(["day", "ticker"], sort=False):
        relative[(str(day), str(ticker))] = relative_to_window(
            minutes, bin_minutes, open_minute, start_minute, end_minute
        )

    not_drawn = 0
    with plt.rc_context(STYLE):
        figure, axes = plt.subplots(
            len(PROFILE_ROWS), len(days), figsize=(9, 10.6), sharex=True, sharey="row", squeeze=False
        )
        for row, (measure, title) in enumerate(PROFILE_ROWS):
            lowest, highest = np.inf, -np.inf
            for column, day in enumerate(days):
                axis = axes[row][column]
                tickers = [ticker for (a_day, ticker) in relative if a_day == day]
                lines = pd.DataFrame({ticker: relative[(day, ticker)][measure] for ticker in tickers})
                middle = relative[(day, tickers[0])]["middle_minute"] / 60  # in hours, for the horizontal axis
                not_drawn += int((lines == 0).sum().sum())
                lines = lines.where(lines > 0)
                # What is left out of the analysis, behind everything else.
                for left, right in ((open_minute, start_minute), (end_minute, close_minute)):
                    if right > left:
                        axis.axvspan(left / 60, right / 60, color=SHADE, linewidth=0, zorder=0)
                axis.axhline(1, color=SECOND_INK, linewidth=1.5, dashes=(4, 2.7), zorder=1)
                for ticker in tickers:
                    axis.plot(middle, lines[ticker], color=CONTEXT, linewidth=1, zorder=2)
                axis.plot(middle, lines.median(axis=1), color=MAIN, linewidth=2, zorder=3)
                lowest = min(lowest, float(lines.min().min()))
                highest = max(highest, float(lines.max().max()))
                axis.grid(True, axis="y", zorder=0)
                axis.set_axisbelow(True)
                for side in ("top", "right", "left"):
                    axis.spines[side].set_visible(False)
                if column == 0:
                    axis.set_title(title, pad=6)
                if row == 0:
                    axis.annotate(
                        DAY_TITLES.get(day, day),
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
                Line2D([], [], color=MAIN, linewidth=2, label="the middle one of the five stocks (median)"),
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
        path.parent.mkdir(parents=True, exist_ok=True)
        # Written under a temporary name and renamed when complete, like every other output.
        partial = path.with_name(path.name + ".partial")
        figure.savefig(partial, dpi=200, format=path.suffix.lstrip("."))
        plt.close(figure)
        partial.replace(path)
    return {"values_of_zero_not_drawn": not_drawn}
