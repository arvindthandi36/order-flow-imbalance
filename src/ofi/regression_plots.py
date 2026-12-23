"""The two figures of the regressions, drawn from the window tables and results/regressions.json.

Run with:  python -m ofi.regression_plots

1. figures/price_change_vs_imbalance.png: every window of the hours kept as a
   dot (imbalance across, price change up), with the fitted line, for each
   stock on each day.
2. figures/slope_vs_depth.png: the fitted slope against the average depth, on
   logarithmic scales, where slope = c / depth^lam is a straight line that
   falls by lam for each step to the right.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # draw straight to a file: no window is opened

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from ofi import config
from ofi.imbalance import WINDOW_SECONDS, load_windows
from ofi.plots import CONTEXT, DAY_TITLES, INK, MAIN, SECOND_INK, STYLE
from ofi.regressions import summary_path, windows_between
from ofi.session import analysis_window_ns

DOT = "#8fb8ea"  # the windows: a lighter step of the main blue, so that the line stands out


def scatter_path() -> Path:
    return config.FIGURES_DIR / "price_change_vs_imbalance.png"


def depth_path() -> Path:
    return config.FIGURES_DIR / "slope_vs_depth.png"


def save(figure: Figure, path: Path) -> None:
    """Write a figure under a temporary name and rename it when complete."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    try:
        with plt.rc_context(STYLE):
            figure.savefig(partial, dpi=200, format=path.suffix.lstrip("."))
    finally:
        plt.close(figure)
    partial.replace(path)


def scatter_panels(summary: dict[str, Any]) -> list[dict[str, Any]]:
    """What each panel of the first figure shows: the windows of one stock and day, and its fitted line."""
    seconds = WINDOW_SECONDS[0]
    start_ns, end_ns = analysis_window_ns()
    panels = []
    for day in config.DAYS:
        for ticker in config.TICKERS:
            kept = windows_between(load_windows(day, ticker, seconds), start_ns, end_ns)
            fit = summary["days"][day]["stocks"][ticker]["windows"][f"{seconds}s"]["same_window"]
            panels.append(
                {
                    "day": day,
                    "ticker": ticker,
                    "thousand_shares": kept["ofi"].to_numpy() / 1_000,
                    "ticks": kept["mid_change_ticks"].to_numpy(),
                    "intercept": fit["intercept_ticks"],
                    "slope_per_thousand": fit["slope_ticks_per_share"] * 1_000,
                    "r_squared": fit["r_squared"],
                }
            )
    return panels


def draw_scatter(panels: list[dict[str, Any]]) -> Figure:
    """Draw the panels of scatter_panels: one row for each day, one column for each stock."""
    days = list(dict.fromkeys(panel["day"] for panel in panels))
    columns = len(panels) // len(days)
    with plt.rc_context(STYLE):
        figure, axes = plt.subplots(len(days), columns, figsize=(11.5, 6.0), squeeze=False)
        for position, panel in enumerate(panels):
            row, column = divmod(position, columns)
            axis = axes[row][column]
            x, y = panel["thousand_shares"], panel["ticks"]
            axis.scatter(x, y, s=5, color=DOT, alpha=0.55, linewidths=0, zorder=2, rasterized=True)
            ends = np.array([x.min(), x.max()])
            axis.plot(ends, panel["intercept"] + panel["slope_per_thousand"] * ends, color=MAIN, linewidth=2,
                      zorder=3)
            axis.axhline(0, color=CONTEXT, linewidth=0.8, zorder=1)
            axis.axvline(0, color=CONTEXT, linewidth=0.8, zorder=1)
            axis.set_title(f"{panel['ticker']}   R² {panel['r_squared']:.2f}", pad=5)
            axis.grid(True, zorder=0)
            axis.set_axisbelow(True)
            for side in ("top", "right"):
                axis.spines[side].set_visible(False)
            if column == 0:
                axis.set_ylabel("Mid price change (ticks)")
                day_title = DAY_TITLES.get(panel["day"], panel["day"]).split("\n")[0]
                axis.annotate(day_title, xy=(0, 1), xycoords="axes fraction", xytext=(-38, 22),
                              textcoords="offset points", ha="left", va="bottom", color=INK, fontweight="bold")
            if row == len(days) - 1:
                axis.set_xlabel("Imbalance (thousand shares)")
        figure.suptitle(
            f"Price change against order flow imbalance, window by window ({WINDOW_SECONDS[0]} seconds)",
            x=0.012, y=0.995, ha="left", va="top", fontsize=13, fontweight="bold",
        )
        figure.text(0.012, 0.953, "Each dot is one window of the hours kept. The line is the least-squares fit. "
                    "Every panel has its own scales.", ha="left", va="top", color=SECOND_INK)
        figure.subplots_adjust(left=0.06, right=0.985, top=0.8, bottom=0.085, hspace=0.55, wspace=0.3)
    return figure


def depth_panels(summary: dict[str, Any]) -> list[dict[str, Any]]:
    """What each panel of the second figure shows: one point per stock, one per half hour, and the fitted law."""
    length = f"{WINDOW_SECONDS[0]}s"
    panels = []
    for day in config.DAYS:
        stocks = summary["days"][day]["stocks"]
        half_hours = [
            (row["average_depth_shares"], row["slope_ticks_per_share"])
            for ticker in stocks
            for row in stocks[ticker]["windows"][length]["by_half_hour"]["half_hours"]
            if row.get("slope_ticks_per_share", 0) > 0
        ]
        panels.append(
            {
                "day": day,
                "tickers": list(stocks),
                "stock_depth": [stocks[t]["windows"][length]["same_window"]["average_depth_shares"] for t in stocks],
                "stock_slope": [stocks[t]["windows"][length]["same_window"]["slope_ticks_per_share"] for t in stocks],
                "half_hour_depth": [depth for depth, _ in half_hours],
                "half_hour_slope": [slope for _, slope in half_hours],
                "law": summary["days"][day]["depth_relation"]["across_half_hours_of_all_stocks"],
            }
        )
    return panels


def crowded_on_the_right(depth: float, all_depths: list[float]) -> bool:
    """True if another point lies to the right of this one within a factor of 1.5, where its name would go."""
    return any(depth < other <= 1.5 * depth for other in all_depths)


def draw_depth(panels: list[dict[str, Any]]) -> Figure:
    """Draw the panels of depth_panels side by side, on shared logarithmic scales."""
    with plt.rc_context(STYLE):
        figure, axes = plt.subplots(1, len(panels), figsize=(9.5, 4.6), sharex=True, sharey=True, squeeze=False)
        for axis, panel in zip(axes[0], panels):
            axis.scatter(panel["half_hour_depth"], panel["half_hour_slope"], s=14, color=CONTEXT, linewidths=0,
                         zorder=2)
            law = panel["law"]
            if "lam" in law:
                ends = np.array([min(panel["half_hour_depth"]), max(panel["half_hour_depth"])])
                axis.plot(ends, law["c"] / ends ** law["lam"], color=SECOND_INK, linewidth=1.5, dashes=(4, 2.7),
                          zorder=3)
                low, high = law["lam_interval_95"]
                axis.annotate(f"slope = c / depth^λ\nλ = {law['lam']:.2f}  (95%: {low:.2f} to {high:.2f})",
                              xy=(0.97, 0.95), xycoords="axes fraction", ha="right", va="top", color=SECOND_INK)
            axis.scatter(panel["stock_depth"], panel["stock_slope"], s=46, color=MAIN, edgecolors="white",
                         linewidths=1.2, zorder=4)
            for ticker, depth, slope in zip(panel["tickers"], panel["stock_depth"], panel["stock_slope"]):
                # A name goes to the right of its point, or to the left if another stock sits close on the right.
                left = crowded_on_the_right(depth, panel["stock_depth"])
                axis.annotate(ticker, xy=(depth, slope), xytext=(-7 if left else 7, 5), textcoords="offset points",
                              ha="right" if left else "left", color=INK, fontsize=8.5, zorder=5)
            axis.set_xscale("log")
            axis.set_yscale("log")
            axis.set_title(DAY_TITLES.get(panel["day"], panel["day"]).split("\n")[0], pad=6)
            axis.set_xlabel("Average shares at the best bid and ask (a side)")
            axis.grid(True, zorder=0)
            axis.set_axisbelow(True)
            for side in ("top", "right"):
                axis.spines[side].set_visible(False)
        axes[0][0].set_ylabel("Slope (ticks per share of imbalance)")
        figure.suptitle("The deeper the book, the less an imbalance moves the price", x=0.012, y=0.995, ha="left",
                        va="top", fontsize=13, fontweight="bold")
        figure.text(0.012, 0.945, "Blue: each stock over the hours kept. Grey: each half hour of each stock. "
                    "Dashed: the law fitted through the half hours. Both scales are logarithmic.",
                    ha="left", va="top", color=SECOND_INK)
        figure.subplots_adjust(left=0.085, right=0.98, top=0.82, bottom=0.12, wspace=0.06)
    return figure


def run() -> dict[str, Any]:
    """Draw both figures from the saved results. Returns what was drawn, for the record."""
    summary = json.loads(summary_path().read_text())
    scatter = scatter_panels(summary)
    depth = depth_panels(summary)
    save(draw_scatter(scatter), scatter_path())
    save(draw_depth(depth), depth_path())
    return {
        scatter_path().name: {"panels": len(scatter), "windows_drawn": sum(len(panel["ticks"]) for panel in scatter)},
        depth_path().name: {
            "panels": len(depth),
            "stock_points": sum(len(panel["stock_slope"]) for panel in depth),
            "half_hour_points": sum(len(panel["half_hour_slope"]) for panel in depth),
        },
    }


def main() -> None:
    for name, drawn in run().items():
        print(f"{name}: {drawn}")


if __name__ == "__main__":
    main()
