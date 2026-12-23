"""Part 1: what each minute of the session looks like, on both days.

Run with:  python -m ofi.profile

The analysis leaves out the first and last half hour of the session
(ofi.session explains why). This step measures how different those half hours
are. For every stock on both days and every minute of the regular session:

  seconds_quoted     seconds of the minute with a quote on both sides
  spread_ticks       average quoted spread, weighted by the time each quote stood
  depth_shares       average of (best bid size + best ask size) / 2, weighted
                     the same way
  executions         trades in which a displayed order traded, each trade once
                     (ofi.days.trades_with_displayed_orders says how a trade
                     that Nasdaq's feed reports in two rows is counted)
  shares_executed    their total size
  hidden_executions  trades against orders that were not displayed. A trade
                     between a displayed order and a hidden one is counted
                     here and under executions as well: 10 trades in the
                     regular session of 27 March 2019
  mid_change_ticks   the mid price as the minute ends, minus as it begins

It writes

  results/session_profile.csv    one line per day, stock and minute
  results/session_profile.json   the same measures over three periods (the
                                 first half hour, the hours kept, the last half
                                 hour) and each half hour relative to the hours kept
  figures/session_profile.png    the picture (ofi.plots)

Both days are measured by the same code, from the rows of the regular session
only. LOBSTER's files hold no others. The tables rebuilt here do, but the
quote standing at 09:30:00 on that day was set before the open, in pre-market
trading, and using it would measure the two days differently. So on both days
nothing is known before the first event of the session, shortly after
09:30:00, and the first minute's change in the mid price is missing. The
average move in the first half hour therefore rests on 29 minutes on both days
(minutes_with_mid_change_known in the summary).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ofi import config
from ofi.build import HIDDEN_EXECUTION
from ofi.days import load_tables, trades_with_displayed_orders
from ofi.files import write_json
from ofi.plots import session_profile_figure
from ofi.quotes import depth_at_best, mid_ticks, spread_ticks
from ofi.session import (
    NS,
    analysis_window_ns,
    clock,
    in_force_at,
    interval_sums,
    regular_hours_ns,
    regular_session_rows,
    time_weighted_means,
)

MINUTE_NS: int = 60 * NS

# The figure shows each measure in steps of this many minutes: single minutes are too jumpy to read.
FIGURE_STEP_MINUTES: int = 10

# The measures compared between periods. period_summary works each one out.
MEASURES: tuple[str, ...] = (
    "spread_ticks",
    "depth_shares",
    "shares_executed_per_minute",
    "executions_per_minute",
    "abs_mid_change_ticks_per_minute",
)


def csv_path() -> Path:
    return config.RESULTS_DIR / "session_profile.csv"


def summary_path() -> Path:
    return config.RESULTS_DIR / "session_profile.json"


def figure_path() -> Path:
    return config.FIGURES_DIR / "session_profile.png"


def minute_edges() -> np.ndarray:
    """The start of every minute of the regular session, and the session's end, in nanoseconds."""
    open_ns, close_ns = regular_hours_ns()
    if (close_ns - open_ns) % MINUTE_NS:
        raise ValueError("the regular session is not a whole number of minutes")
    edges: np.ndarray = np.arange(open_ns, close_ns + 1, MINUTE_NS, dtype=np.int64)
    return edges


def periods() -> dict[str, tuple[int, int]]:
    """The periods compared, each as [start, end) in nanoseconds: what is left out, and what is kept."""
    open_ns, close_ns = regular_hours_ns()
    start_ns, end_ns = analysis_window_ns()
    named = {"first_part": (open_ns, start_ns), "kept": (start_ns, end_ns), "last_part": (end_ns, close_ns)}
    return {name: (start, end) for name, (start, end) in named.items() if end > start}


def known(value: float) -> float | None:
    """The number itself, or None if it is "not a number" (not known)."""
    return None if np.isnan(value) else float(value)


def ratio(value: float | None, base: float | None) -> float | None:
    """value / base, or None if either is not known or the base is zero."""
    return None if value is None or base is None or base == 0 else value / base


def interval_profile(messages: pd.DataFrame, book: pd.DataFrame, edges_ns: np.ndarray) -> pd.DataFrame:
    """Measure one stock's day over each interval [edges[i], edges[i + 1]). One row per interval."""
    time_ns = messages["time_ns"].to_numpy()
    event = messages["event"].to_numpy()
    size = messages["size"].to_numpy()
    spread, seconds_quoted = time_weighted_means(time_ns, spread_ticks(book), edges_ns)
    depth, _ = time_weighted_means(time_ns, depth_at_best(book), edges_ns)
    executed = trades_with_displayed_orders(messages)
    mid_at_edge = in_force_at(time_ns, mid_ticks(book), edges_ns)
    return pd.DataFrame(
        {
            "start_ns": edges_ns[:-1],
            "end_ns": edges_ns[1:],
            "seconds_quoted": seconds_quoted,
            "spread_ticks": spread,
            "depth_shares": depth,
            "executions": interval_sums(time_ns, executed, edges_ns),
            "shares_executed": interval_sums(time_ns, np.where(executed, size, 0), edges_ns),
            "hidden_executions": interval_sums(time_ns, event == HIDDEN_EXECUTION, edges_ns),
            "mid_change_ticks": np.diff(mid_at_edge),
        }
    )


def period_summary(messages: pd.DataFrame, book: pd.DataFrame, minutes: pd.DataFrame) -> dict[str, Any]:
    """The measures over each period, and the left-out periods relative to the one kept.

    Spread and depth are averaged over the whole period, weighted by time,
    straight from the tables. The other measures are per minute of the period:
    `minutes` is the stock's per-minute table from interval_profile.
    """
    summary: dict[str, Any] = {}
    for name, (start_ns, end_ns) in periods().items():
        whole = interval_profile(messages, book, np.array([start_ns, end_ns], dtype=np.int64)).iloc[0]
        inside = minutes[(minutes["start_ns"] >= start_ns) & (minutes["end_ns"] <= end_ns)]
        moves = inside["mid_change_ticks"].abs().dropna()
        summary[name] = {
            "from": clock(start_ns),
            "to": clock(end_ns),
            "minutes": len(inside),
            "seconds_quoted": float(whole["seconds_quoted"]),
            "spread_ticks": known(whole["spread_ticks"]),
            "depth_shares": known(whole["depth_shares"]),
            "executions": int(whole["executions"]),
            "shares_executed": int(whole["shares_executed"]),
            "hidden_executions": int(whole["hidden_executions"]),
            "executions_per_minute": int(whole["executions"]) / len(inside),
            "shares_executed_per_minute": int(whole["shares_executed"]) / len(inside),
            "minutes_with_mid_change_known": len(moves),
            "abs_mid_change_ticks_per_minute": known(moves.mean()) if len(moves) else None,
        }
    kept = summary["kept"]
    summary["relative_to_kept"] = {
        name: {measure: ratio(summary[name][measure], kept[measure]) for measure in MEASURES}
        for name in summary
        if name != "kept"
    }
    return summary


def median_of_known(values: list[float | None]) -> float | None:
    """The middle value of those that are known, or None if none is."""
    numbers = [value for value in values if value is not None]
    return float(np.median(numbers)) if numbers else None


def run() -> dict[str, Any]:
    """Measure every stock on both days; write the per-minute table, the summary and the figure."""
    edges = minute_edges()
    tables = []
    summary: dict[str, Any] = {
        "regular_hours": [clock(edge) for edge in regular_hours_ns()],
        "periods": {name: [clock(start), clock(end)] for name, (start, end) in periods().items()},
        "days": {},
    }
    for day in config.DAYS:
        stocks: dict[str, Any] = {}
        for ticker in config.TICKERS:
            # Only the rows of the regular session, so that both days start from nothing known.
            messages, book = regular_session_rows(*load_tables(day, ticker, levels=1))
            minutes = interval_profile(messages, book, edges)
            stocks[ticker] = period_summary(messages, book, minutes)
            minutes.insert(0, "minute", [clock(start)[:5] for start in minutes["start_ns"]])
            minutes.insert(0, "ticker", ticker)
            minutes.insert(0, "day", day)
            tables.append(minutes.drop(columns=["start_ns", "end_ns"]))
        # The middle stock of the five, measure by measure: half the stocks are above it, half below.
        left_out = [name for name in periods() if name != "kept"]
        medians = {
            name: {
                measure: median_of_known([stocks[t]["relative_to_kept"][name][measure] for t in config.TICKERS])
                for measure in MEASURES
            }
            for name in left_out
        }
        summary["days"][day] = {"stocks": stocks, "median_across_stocks_relative_to_kept": medians}

    profile = pd.concat(tables, ignore_index=True)
    csv_path().parent.mkdir(parents=True, exist_ok=True)
    partial = csv_path().with_name(csv_path().name + ".partial")
    profile.to_csv(partial, index=False)
    partial.replace(csv_path())

    # The step length written down is the one the figure reports having drawn.
    summary["figure"] = {
        "file": figure_path().name,
        **session_profile_figure(profile, figure_path(), FIGURE_STEP_MINUTES),
    }
    write_json(summary_path(), summary)
    return summary


def main() -> None:
    summary = run()
    for day, report in summary["days"].items():
        print(day)
        for name, ratios in report["median_across_stocks_relative_to_kept"].items():
            start, end = summary["periods"][name]
            parts = ", ".join(
                f"{measure} {'unknown' if multiple is None else f'x{multiple:.2f}'}"
                for measure, multiple in ratios.items()
            )
            print(f"  {start[:5]}-{end[:5]} relative to the hours kept (median of the stocks): {parts}")
    print(f"written to {csv_path()}, {summary_path()} and {figure_path()}")


if __name__ == "__main__":
    main()
