"""The regressions: does order flow imbalance explain, and does it predict, the price change?

Run with:  python -m ofi.regressions

For each stock, day and window length, the windows of the hours kept give
pairs (imbalance in shares, mid price change in ticks). ofi.stats explains
every statistic used here. Four questions are asked of them.

1. Same window (the paper's main regression)
       price change of window k = a + b * imbalance of window k + miss
   reported with the slope b, its Newey-West 95% interval, R squared and its
   bootstrap 95% interval. The same line is also fitted inside each half hour,
   as the paper does, and the half hours are averaged.

2. Depth (the paper's second claim)
   In a book holding D shares at every price on both sides, an imbalance of
   2 D moves the mid price one tick, so the slope would be 0.5 / D. The paper
   fits the looser slope = c / D^lam: deeper books, smaller slope. Here it is
   fitted three ways, which answer different questions:
   * across the stocks of a day, one point per stock (few points);
   * within stocks, one point per half hour, each stock with its own c: does
     the same stock move less when its own book is deeper?
   * through the half hours of all stocks as if they were unrelated points.
     Nearly all the spread of depth in that set is between stocks, so it
     repeats the first comparison with an interval that is too narrow. It is
     kept in the results for the record and is not the one to quote.

3. Out of sample
   The line fitted on the first half of the hours kept is used, unchanged, on
   the second half.

4. Prediction
       price change of window k + 1 = a + b * imbalance of window k + miss
   The same-window regression explains a price move by the orders that arrived
   WHILE it happened. That is not a forecast. This one uses only what was
   known when window k ended. It is reported in sample and out of sample,
   whatever it shows.

Checks that the answer does not hang on a choice made here: other window
lengths (1 and 60 seconds), other cuts of the session (0, 15 and 60 minutes
off each end instead of 30), and the imbalance computed row by row.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from ofi import config
from ofi.files import write_json
from ofi.imbalance import WINDOW_SECONDS, load_windows
from ofi.session import NS, analysis_window_ns, clock, regular_hours_ns
from ofi.stats import (
    Fit,
    block_bootstrap,
    hac_standard_errors,
    interval_95,
    newey_west_lags,
    ols,
    out_of_sample_r_squared,
    power_law,
    power_law_within_groups,
    rank_correlation,
)

# The bootstrap: how many artificial days, the seed of its random numbers, and
# the length of the blocks it draws (five minutes of windows, whatever their length).
BOOTSTRAP_DRAWS: int = 2_000
BOOTSTRAP_SEED: int = 20190327
BLOCK_SECONDS: int = 300

HALF_HOUR_NS: int = 30 * 60 * NS

# Minutes cut off each end of the session in the sensitivity check. The setting in force is among them.
TRIM_MINUTES: tuple[int, ...] = (0, 15, 30, 60)

# A line is fitted only through at least this many windows.
FEWEST_WINDOWS: int = 30
# Newey-West standard errors are also reported with these many lags, beside the rule of thumb's.
MORE_LAGS: tuple[int, ...] = (15, 30)


def summary_path() -> Path:
    return config.RESULTS_DIR / "regressions.json"


def windows_between(windows: pd.DataFrame, start_ns: int, end_ns: int) -> pd.DataFrame:
    """The windows lying wholly inside [start_ns, end_ns) whose price change is known."""
    inside = (windows["start_ns"] >= start_ns) & (windows["end_ns"] <= end_ns)
    return windows[inside & windows["mid_change_ticks"].notna()]


def line_report(x: np.ndarray, y: np.ndarray, seconds: int) -> dict[str, Any]:
    """Fit y = a + b x and report it with its intervals. `seconds` is the window length."""
    fit = ols(x, y)
    lags = newey_west_lags(fit.n)
    intercept_error, slope_error = hac_standard_errors(x, fit.residuals, lags)
    block = max(1, min(fit.n, BLOCK_SECONDS // seconds))
    ranges = block_bootstrap(x, y, block, BOOTSTRAP_DRAWS, BOOTSTRAP_SEED)
    low, high = ranges["r_squared"]
    off = x - x.mean()
    return {
        "windows": fit.n,
        "intercept_ticks": fit.intercept,
        "intercept_interval_95": list(interval_95(fit.intercept, intercept_error)),
        "slope_ticks_per_share": fit.slope,
        "slope_standard_error": slope_error,
        "slope_interval_95": list(interval_95(fit.slope, slope_error)),
        "slope_over_standard_error": fit.slope / slope_error,
        "newey_west_lags": lags,
        # The same standard error if misses are allowed to be related further apart than the rule of thumb says.
        "slope_standard_error_with_more_lags": {
            str(more): hac_standard_errors(x, fit.residuals, more)[1] for more in MORE_LAGS if lags < more < fit.n
        },
        # A second interval for the slope, from the bootstrap: it does not assume an even spread around the slope.
        "slope_interval_95_bootstrap": list(ranges["slope"]),
        # How much of the spread of the imbalance, sum of (x - mean)^2, sits in the one most extreme window.
        "largest_share_of_imbalance_spread_in_one_window": float((off**2).max() / (off @ off)),
        "r_squared": fit.r_squared,
        "r_squared_interval_95": [low, high],
        "bootstrap_block_windows": block,
    }


def same_window(windows: pd.DataFrame, seconds: int, column: str = "ofi") -> dict[str, Any]:
    """Question 1 for one table of windows: price change on the imbalance of the same window."""
    report = line_report(windows[column].to_numpy(), windows["mid_change_ticks"].to_numpy(), seconds)
    depth = float(windows["depth_shares"].mean())
    report["average_depth_shares"] = depth
    # If slope = c / depth, this product is c: the price move, in ticks, when the imbalance equals the depth.
    report["slope_times_average_depth"] = report["slope_ticks_per_share"] * depth
    return report


def half_hours(windows: pd.DataFrame, start_ns: int, end_ns: int) -> dict[str, Any]:
    """The same-window line fitted inside each half hour of [start_ns, end_ns), and their averages."""
    rows: list[dict[str, Any]] = []
    for half_start in range(start_ns, end_ns, HALF_HOUR_NS):
        part = windows_between(windows, half_start, min(half_start + HALF_HOUR_NS, end_ns))
        row: dict[str, Any] = {"start": clock(half_start)[:5], "windows": int(len(part))}
        x, y = part["ofi"].to_numpy(), part["mid_change_ticks"].to_numpy()
        if len(part) >= FEWEST_WINDOWS and np.ptp(x) > 0 and np.ptp(y) > 0:
            fit = ols(x, y)
            row.update(slope_ticks_per_share=fit.slope, r_squared=fit.r_squared,
                       average_depth_shares=float(part["depth_shares"].mean()))
        rows.append(row)
    fitted = [row for row in rows if "slope_ticks_per_share" in row]
    report: dict[str, Any] = {"half_hours": rows, "half_hours_fitted": len(fitted)}
    if fitted:  # with none fitted there is nothing to average
        report["average_slope_ticks_per_share"] = float(np.mean([row["slope_ticks_per_share"] for row in fitted]))
        report["average_r_squared"] = float(np.mean([row["r_squared"] for row in fitted]))
    report["half_hours_with_slope_above_zero"] = sum(row["slope_ticks_per_share"] > 0 for row in fitted)
    return report


def split_in_two(start_ns: int, end_ns: int) -> int:
    """The instant halfway through [start_ns, end_ns), which must fall on a whole second."""
    if (end_ns - start_ns) % (2 * NS):
        raise ValueError("the hours kept cannot be cut into two halves of whole seconds")
    return start_ns + (end_ns - start_ns) // 2


def fit_then_test(first: tuple[np.ndarray, np.ndarray], second: tuple[np.ndarray, np.ndarray]) -> dict[str, Any]:
    """Fit a line on the first stretch and judge it, unchanged, on the second."""
    fit: Fit = ols(*first)
    own: Fit = ols(*second)
    benchmark = float(first[1].mean())
    return {
        "first_half": {"windows": fit.n, "intercept_ticks": fit.intercept, "slope_ticks_per_share": fit.slope,
                       "r_squared": fit.r_squared},
        "second_half": {
            "windows": own.n,
            "r_squared_out_of_sample": out_of_sample_r_squared(fit, benchmark, *second),
            # For comparison: the line fitted on the second half itself, which no forecaster could have had.
            "slope_ticks_per_share_fitted_there": own.slope,
            "r_squared_fitted_there": own.r_squared,
        },
    }


def pairs(windows: pd.DataFrame, lead: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(imbalance of window k, price change of window k + lead, start of window k + lead).

    Only pairs whose two windows follow each other without a gap are kept.
    """
    start = windows["start_ns"].to_numpy()
    x, y = windows["ofi"].to_numpy(), windows["mid_change_ticks"].to_numpy()
    if lead == 0:
        return x, y, start
    step = int(windows["end_ns"].iloc[0] - windows["start_ns"].iloc[0])
    joined = start[lead:] - start[:-lead] == lead * step
    return x[:-lead][joined], y[lead:][joined], start[lead:][joined]


def in_and_out_of_sample(windows: pd.DataFrame, seconds: int, lead: int, middle_ns: int) -> dict[str, Any]:
    """One regression over the hours kept, and the same fitted on the first half and tested on the second."""
    x, y, start = pairs(windows, lead)
    first = start < middle_ns
    report = line_report(x, y, seconds)
    report["correlation"] = float(np.corrcoef(x, y)[0, 1])
    report["fitted_on_first_half"] = fit_then_test((x[first], y[first]), (x[~first], y[~first]))
    return report


def stock_report(day: str, ticker: str) -> dict[str, Any]:
    """Every regression for one stock on one day."""
    start_ns, end_ns = analysis_window_ns()
    open_ns, close_ns = regular_hours_ns()
    middle_ns = split_in_two(start_ns, end_ns)
    report: dict[str, Any] = {"windows": {}}
    for seconds in WINDOW_SECONDS:
        table = load_windows(day, ticker, seconds)
        kept = windows_between(table, start_ns, end_ns)
        same = same_window(kept, seconds)
        same["fitted_on_first_half"] = in_and_out_of_sample(kept, seconds, 0, middle_ns)["fitted_on_first_half"]
        entry: dict[str, Any] = {
            "same_window": same,
            "by_half_hour": half_hours(table, start_ns, end_ns),
            "next_window": in_and_out_of_sample(kept, seconds, 1, middle_ns),
        }
        if seconds == WINDOW_SECONDS[0]:
            entry["imbalance_row_by_row"] = same_window(kept, seconds, column="ofi_by_row")
            entry["other_cuts_of_the_session"] = {
                str(minutes): same_window(
                    windows_between(table, open_ns + minutes * 60 * NS, close_ns - minutes * 60 * NS), seconds
                )
                for minutes in TRIM_MINUTES
            }
        report["windows"][f"{seconds}s"] = entry
    return report


def depth_relation(depth: list[float], slope: list[float]) -> dict[str, Any]:
    """Fit slope = c / depth^lam through the points whose slope is above zero, and rank-correlate all of them."""
    depths, slopes = np.array(depth, dtype=float), np.array(slope, dtype=float)
    usable = slopes > 0
    report: dict[str, Any] = {"points": int(len(slopes)), "points_with_slope_not_above_zero": int((~usable).sum())}
    correlation, chance, method = rank_correlation(depths, slopes)
    # Where depth or slope never changes there is no rank correlation: written as null, not as a number.
    report["rank_correlation"] = correlation if np.isfinite(correlation) else None
    report["rank_correlation_p_value"] = chance if np.isfinite(chance) else None
    report["rank_correlation_p_value_method"] = method
    # No law without three points, nor where every depth or every slope is the same number.
    if usable.sum() >= 3 and np.ptp(depths[usable]) > 0 and np.ptp(slopes[usable]) > 0:
        law = power_law(depths[usable], slopes[usable])
        report.update(
            lam=law.lam,
            lam_interval_95=list(law.lam_interval),
            c=law.c,
            c_interval_95=list(law.c_interval),
            r_squared_of_logs=law.r_squared,
            interval_holds_lam_0=bool(law.lam_interval[0] <= 0 <= law.lam_interval[1]),
            interval_holds_lam_1=bool(law.lam_interval[0] <= 1 <= law.lam_interval[1]),
        )
    return report


def half_hour_points(stocks: dict[str, Any], length: str, day: str) -> list[tuple[str, float, float]]:
    """(stock and day, depth, slope) for every fitted half hour of every stock whose slope is above zero."""
    return [
        (f"{ticker} {day}", row["average_depth_shares"], row["slope_ticks_per_share"])
        for ticker in stocks
        for row in stocks[ticker]["windows"][length]["by_half_hour"]["half_hours"]
        if row.get("slope_ticks_per_share", 0) > 0
    ]


def within_report(points: list[tuple[str, float, float]]) -> dict[str, Any]:
    """One exponent for all the half-hour points, every stock-day with its own constant; or why there is none."""
    groups = [name for name, _, _ in points]
    report: dict[str, Any] = {"points": len(points), "groups": len(set(groups))}
    try:
        law = power_law_within_groups(
            np.array([depth for _, depth, _ in points]), np.array([slope for _, _, slope in points]), groups
        )
    except ValueError as problem:
        report["not_fitted"] = str(problem)
        return report
    report.update(
        lam=law.lam,
        lam_interval_95=list(law.lam_interval),
        r_squared_of_logs=law.r_squared,
        interval_holds_lam_0=bool(law.lam_interval[0] <= 0 <= law.lam_interval[1]),
        interval_holds_lam_1=bool(law.lam_interval[0] <= 1 <= law.lam_interval[1]),
    )
    return report


def within_each_stock(points: list[tuple[str, float, float]]) -> dict[str, Any]:
    """The depth relation fitted separately through the half hours of each stock-day."""
    names = list(dict.fromkeys(name for name, _, _ in points))
    return {
        name.split(" ")[0]: depth_relation(
            [depth for owner, depth, _ in points if owner == name],
            [slope for owner, _, slope in points if owner == name],
        )
        for name in names
    }


def depth_points(stocks: dict[str, Any], length: str) -> dict[str, tuple[list[float], list[float]]]:
    """(depths, slopes) with one point per stock, and with one point per half hour of every stock."""
    by_stock = [stocks[ticker]["windows"][length]["same_window"] for ticker in stocks]
    by_half_hour = [
        row
        for ticker in stocks
        for row in stocks[ticker]["windows"][length]["by_half_hour"]["half_hours"]
        if "slope_ticks_per_share" in row
    ]
    return {
        "across_stocks": ([row["average_depth_shares"] for row in by_stock],
                          [row["slope_ticks_per_share"] for row in by_stock]),
        "across_half_hours_of_all_stocks": ([row["average_depth_shares"] for row in by_half_hour],
                                            [row["slope_ticks_per_share"] for row in by_half_hour]),
    }


def run() -> dict[str, Any]:
    """Fit every regression on both days and write the results."""
    start_ns, end_ns = analysis_window_ns()
    summary: dict[str, Any] = {
        "analysis_window": [clock(start_ns), clock(end_ns)],
        "first_half_ends": clock(split_in_two(start_ns, end_ns)),
        "window_seconds": list(WINDOW_SECONDS),
        "bootstrap": {"draws": BOOTSTRAP_DRAWS, "seed": BOOTSTRAP_SEED, "block_seconds": BLOCK_SECONDS},
        "days": {},
        "depth_relation_both_days": {},
    }
    main_length = f"{WINDOW_SECONDS[0]}s"
    pooled: dict[str, tuple[list[float], list[float]]] = {}
    all_half_hours: list[tuple[str, float, float]] = []
    for day in config.DAYS:
        stocks = {ticker: stock_report(day, ticker) for ticker in config.TICKERS}
        relations: dict[str, Any] = {}
        for name, (depth, slope) in depth_points(stocks, main_length).items():
            relations[name] = depth_relation(depth, slope)
            pooled.setdefault(name, ([], []))
            pooled[name][0].extend(depth)
            pooled[name][1].extend(slope)
        points = half_hour_points(stocks, main_length, day)
        relations["within_stocks"] = within_report(points)
        relations["within_each_stock"] = within_each_stock(points)
        all_half_hours.extend(points)
        summary["days"][day] = {"stocks": stocks, "depth_relation": relations}
    for name, (depth, slope) in pooled.items():
        summary["depth_relation_both_days"][name] = depth_relation(depth, slope)
    summary["depth_relation_both_days"]["within_stocks"] = within_report(all_half_hours)
    write_json(summary_path(), summary)
    return summary


def main() -> None:
    summary = run()
    main_length = f"{WINDOW_SECONDS[0]}s"
    for day, report in summary["days"].items():
        print(day)
        for ticker, stock in report["stocks"].items():
            same = stock["windows"][main_length]["same_window"]
            ahead = stock["windows"][main_length]["next_window"]
            low, high = same["slope_interval_95"]
            print(
                f"  {ticker}: slope {same['slope_ticks_per_share'] * 1000:.3f} ticks per 1,000 shares "
                f"[{low * 1000:.3f}, {high * 1000:.3f}], R2 {same['r_squared']:.3f}, "
                f"out of sample {same['fitted_on_first_half']['second_half']['r_squared_out_of_sample']:.3f}; "
                f"next window R2 {ahead['r_squared']:.4f}, "
                f"out of sample {ahead['fitted_on_first_half']['second_half']['r_squared_out_of_sample']:.4f}"
            )
        for name in ("across_stocks", "within_stocks"):
            relation = report["depth_relation"][name]
            if "lam" in relation:
                low, high = relation["lam_interval_95"]
                print(f"  slope = c / depth^lam {name}: lam {relation['lam']:.2f} [{low:.2f}, {high:.2f}], "
                      f"{relation['points']} points")
    print(f"written to {summary_path()}")


if __name__ == "__main__":
    main()
