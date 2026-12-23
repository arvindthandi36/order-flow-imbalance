"""The same measurement on a simulated exchange: one run of QuantLab with its default settings.

Run with:  python -m ofi.quantlab_run

QuantLab is a separate project with a simulated exchange: made-up traders
send orders to a matching engine that fills them by price, then time, like
Nasdaq's. It is expected in a folder named quantlab beside this repository
and is only read: it is imported from there and nothing is written into it.

The run is whatever `run_simulation()` does when given no settings. Every
event of the session is turned into the best bid and ask after it, and the
steps of ofi.imbalance and ofi.regressions are then applied as far as they can
be:

* an event's imbalance needs a best bid and a best ask both before and after it;
* a window's price change needs a mid price in force at its start and at its end;
* a line needs at least `regressions.FEWEST_WINDOWS` windows with both, in which
  the imbalance and the price change each vary.

Where a step cannot be taken the results say so, with the counts that show
why. Nothing is tuned to make the simulation look like a market.
"""

from __future__ import annotations

import contextlib
import dataclasses
import subprocess
import sys
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np

from ofi import config
from ofi.files import write_json
from ofi.imbalance import WINDOW_SECONDS, event_imbalance
from ofi.regressions import FEWEST_WINDOWS
from ofi.stats import ols

MICROSECONDS: int = 1_000_000


def quantlab_folder() -> Path:
    """Where QuantLab is expected: beside this repository."""
    return config.REPO_ROOT.parent / "quantlab"


def summary_path() -> Path:
    return config.RESULTS_DIR / "quantlab.json"


@contextlib.contextmanager
def importable(source: Path) -> Iterator[None]:
    """Let Python import from `source` for a while, without writing compiled files beside its code."""
    if not source.is_dir():
        raise FileNotFoundError(
            f"QuantLab was not found at {source.parent}. Clone it beside this repository: "
            "git clone https://github.com/arvindthandi36/quantlab"
        )
    before = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(source))
    try:
        yield
    finally:
        sys.path.remove(str(source))
        sys.dont_write_bytecode = before


def git_says(folder: Path, *words: str) -> str | None:
    """What `git <words>` prints in `folder`, or None if git cannot say."""
    try:
        done = subprocess.run(["git", "-C", str(folder), *words], capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return done.stdout.strip()


def commit_of(folder: Path) -> str | None:
    """The commit QuantLab's folder is at, or None if git cannot say."""
    return git_says(folder, "rev-parse", "HEAD")


def files_as_committed(folder: Path) -> bool | None:
    """True if no tracked file in the folder differs from the commit, so that the commit names the code run."""
    changed = git_says(folder, "status", "--porcelain", "--untracked-files=no")
    return None if changed is None else changed == ""


def best_quotes(book: Any) -> tuple[int, int, int, int] | None:
    """(best bid, its size, best ask, its size) of a QuantLab book, or None if a side is empty."""
    if not book.bids or not book.asks:
        return None
    bid, ask = book.bids[0], book.asks[0]
    return (
        int(bid.price_ticks),
        sum(int(order.remaining_quantity) for order in bid.orders),
        int(ask.price_ticks),
        sum(int(order.remaining_quantity) for order in ask.orders),
    )


def quote_states(session: Any) -> tuple[np.ndarray, list[tuple[int, int, int, int] | None]]:
    """The time (microseconds) and the best quotes after every event of a session, in order."""
    time_us = np.array([record.event.time_us for record in session.events], dtype=np.int64)
    return time_us, [best_quotes(record.book_after) for record in session.events]


def event_imbalances(states: list[tuple[int, int, int, int] | None]) -> np.ndarray:
    """e_n for each event, in shares: NaN where the quotes before or after it lack a side.

    The book is empty before the first event, so the first event has NaN.
    """
    result = np.full(len(states), np.nan)
    for position in range(1, len(states)):
        before, after = states[position - 1], states[position]
        if before is not None and after is not None:
            columns = (np.array(column) for column in zip(before, after))
            result[position] = event_imbalance(*columns)[1]
    return result


def windows(
    time_us: np.ndarray, states: list[tuple[int, int, int, int] | None], seconds: int, duration_us: int
) -> dict[str, np.ndarray]:
    """The whole windows of `seconds` that fit in the session: imbalance and mid price change of each.

    As in ofi.imbalance, a window is [start, end), and the mid price in force
    at an instant is the one after the last event strictly before it. Either
    number is NaN where it is not defined.
    """
    step = seconds * MICROSECONDS
    edges = np.arange(0, duration_us + 1, step, dtype=np.int64)
    count = max(len(edges) - 1, 0)
    mids = np.array([np.nan if state is None else (state[0] + state[2]) / 2 for state in states])
    imbalance = event_imbalances(states)
    last_before = np.searchsorted(time_us, edges, side="left") - 1
    mid_at_edge = np.array([np.nan if row < 0 else mids[row] for row in last_before])
    ofi = np.zeros(count)
    for window in range(count):
        inside = (time_us >= edges[window]) & (time_us < edges[window + 1])
        ofi[window] = imbalance[inside].sum()  # NaN if any event inside has no imbalance
    return {
        "start_us": edges[:-1] if count else np.zeros(0, dtype=np.int64),
        "ofi": ofi,
        "mid_change_ticks": mid_at_edge[1:] - mid_at_edge[:-1] if count else np.zeros(0),
    }


def regression(table: dict[str, np.ndarray]) -> dict[str, Any]:
    """The same-window line through the windows that have both numbers, or the reason there is none."""
    usable = np.isfinite(table["ofi"]) & np.isfinite(table["mid_change_ticks"])
    x, y = table["ofi"][usable], table["mid_change_ticks"][usable]
    report: dict[str, Any] = {
        "whole_windows_in_the_session": int(len(table["ofi"])),
        "windows_with_imbalance_defined": int(np.isfinite(table["ofi"]).sum()),
        "windows_with_price_change_defined": int(np.isfinite(table["mid_change_ticks"]).sum()),
        "windows_with_both": int(usable.sum()),
    }
    if len(x) < FEWEST_WINDOWS:
        report.update(fitted=False, reason=f"fewer than {FEWEST_WINDOWS} windows have both numbers")
    elif np.ptp(x) == 0 or np.ptp(y) == 0:
        report.update(fitted=False, reason="the imbalance or the price change never varies")
    else:
        fit = ols(x, y)
        report.update(fitted=True, slope_ticks_per_share=fit.slope, intercept_ticks=fit.intercept,
                      r_squared=fit.r_squared)
    return report


def describe(session: Any) -> dict[str, Any]:
    """What one finished session looked like, and the regression as far as it can be taken."""
    time_us, states = quote_states(session)
    duration_us = int(session.end_time_us)
    two_sided = np.array([state is not None for state in states], dtype=bool)
    # How long the book showed both a bid and an ask: each state lasts until the next event, or the end.
    lasts_us = np.diff(np.concatenate([time_us, [duration_us]])) if len(time_us) else np.zeros(0)
    orders = [record for record in session.events if record.order is not None]
    imbalance = event_imbalances(states)
    return {
        "session_seconds": duration_us / MICROSECONDS,
        "events": len(session.events),
        "events_by_kind": dict(sorted(Counter(record.event.kind.value for record in session.events).items())),
        "orders_submitted": len(orders),
        # An order with a price is a limit order; one without is a market order, which never rests in the book.
        "limit_orders_submitted": sum(getattr(record.order, "price_ticks", None) is not None for record in orders),
        "orders_per_second": len(orders) / (duration_us / MICROSECONDS),
        "trades": sum(len(record.report.trades) for record in orders if record.report is not None),
        "states_with_bid_and_ask": int(two_sided.sum()),
        "share_of_time_with_bid_and_ask": float(lasts_us[two_sided].sum() / duration_us),
        "events_with_imbalance_defined": int(np.isfinite(imbalance).sum()),
        "windows": {
            f"{seconds}s": regression(windows(time_us, states, seconds, duration_us)) for seconds in WINDOW_SECONDS
        },
    }


def run() -> dict[str, Any]:
    """Run QuantLab's simulated exchange once with its default settings and write what it showed."""
    folder = quantlab_folder()
    with importable(folder / "src"):
        from quantlab.market.simulation import run_simulation

        session = run_simulation()
    summary: dict[str, Any] = {
        "quantlab": {
            "commit": commit_of(folder),
            "files_as_committed": files_as_committed(folder),
            "simulator_version": session.simulator_version,
            "settings": "the defaults of quantlab.market.config.SimulationConfig",
            "default_settings": {
                name: list(value) if isinstance(value, tuple) else value
                for name, value in dataclasses.asdict(session.config).items()
            },
        },
        "run": describe(session),
    }
    write_json(summary_path(), summary)
    return summary


def main() -> None:
    report = run()["run"]
    print(
        f"QuantLab default run: {report['session_seconds']:g} seconds, {report['orders_submitted']} orders, "
        f"{report['trades']} trades, bid and ask both present for "
        f"{report['share_of_time_with_bid_and_ask']:.1%} of the time"
    )
    for length, result in report["windows"].items():
        outcome = (
            f"slope {result['slope_ticks_per_share']:.4f}, R2 {result['r_squared']:.3f}"
            if result["fitted"]
            else f"no line: {result['reason']}"
        )
        print(f"  {length}: {result['whole_windows_in_the_session']} whole windows, "
              f"{result['windows_with_both']} usable; {outcome}")
    print(f"written to {summary_path()}")


if __name__ == "__main__":
    main()
