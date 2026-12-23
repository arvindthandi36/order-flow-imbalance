"""The same measurement on a simulated exchange: the market of QuantLab's market-making study.

Run with:  python -m ofi.quantlab_run

QuantLab is a separate project with a simulated exchange: made-up traders
send orders to a matching engine that fills them by price, then time, like
Nasdaq's. It is expected in a folder named quantlab beside this repository
and is only read: it is imported from there, settings are passed to its own
functions, and nothing is written into it.

The market measured is the one of QuantLab's own market-making study (its
docs/learning/phase_05_report.md): a market maker that cancels and re-places
a bid and an ask every second, noise traders sending limit orders around
the public mid price, liquidity traders sending market orders, and informed
traders who see a noisy measurement of a hidden value and send one-unit
orders priced at the best quote opposite, which trade at once. Every session
starts from an empty book. The settings come from the study's own function
(`maker_configuration`), and both of the study's quoting policies are run.
Two sets of sessions are measured:

* the study's own: the 1,000 sessions of 30 seconds it registered for its
  evaluation, with the same seeds, read from its registration file. Each is
  compared with the study's record of it by its number of events, which
  checks the seeds, the arrival rates and the length of the session but not
  the quoting policy;
* long sessions: the same settings with only the length of the session
  changed, to 600 seconds, for the first `LONG_SESSIONS` of those seeds. A
  session of 30 seconds holds three windows of 10 seconds, of which the first
  cannot be used; long sessions give enough windows for the comparison with
  a real stock-day (1,980) and windows of 60 seconds.

Every event of a session is turned into the best bid and ask after it, and
the steps of ofi.imbalance and ofi.regressions are then applied, with the
windows of all sessions of a set in one regression. (The intervals treat
those windows as one series, as for a real day; the sessions are in fact
independent.) Two rules are reported for instants at which the book has no
bid or no ask, which the real data never has in the hours kept:

* the rule used for the real data: an event's imbalance needs a best bid and
  a best ask both before and after it, so a window with any one-sided instant
  has no imbalance and is left out;
* an extension made here: an empty side counts as a quote of no shares at a
  price worse than any other (a bid below every price, an ask above), which
  is what the formula for e_n gives if the missing quote is read that way.
  A side that empties then subtracts its last size and a side that reappears
  adds its new size. A window then needs only a mid price at each end.

Two things follow from keeping the conventions of the real data. A window's
edges fall on whole seconds, which is also when the market maker re-quotes,
and the mid price in force at an edge is the one after the last event
strictly before it: the book just before a refresh, when a side is most
often empty. And the first window of every session is left out under both
rules, because nothing is in force before the opening quotes at time 0.

The default run (`run_simulation()` with no settings) is measured once by
the first rule and reported in one line.

A step that cannot be taken is reported with the reason:

* an event's imbalance needs a best bid and a best ask both before and after it;
* a window's price change needs a mid price in force at its start and at its end;
* a line needs at least `regressions.FEWEST_WINDOWS` windows with both, in which
  the imbalance and the price change each vary.
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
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
from ofi.regressions import FEWEST_WINDOWS, line_report
from ofi.stats import ols

MICROSECONDS: int = 1_000_000

# QuantLab's market-making study: where it registered its evaluation sessions, and how long each one is.
STUDY_FOLDER: tuple[str, ...] = ("docs", "learning", "phase_05", "evaluation")
STUDY_SECONDS: int = 30
STUDY_POLICIES: tuple[str, ...] = ("fixed", "inventory")
# The long sessions: the same settings with only the length changed. 45 sessions hold 2,700 windows of 10 seconds.
LONG_SECONDS: int = 600
LONG_SESSIONS: int = 45
RULES: tuple[str, ...] = ("rule_of_the_real_data", "empty_side_counted_as_no_shares")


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
        # --no-optional-locks: git only reads; without it `git status` may rewrite its index file.
        done = subprocess.run(
            ["git", "--no-optional-locks", "-C", str(folder), *words], capture_output=True, text=True, check=True
        )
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
    mids = np.array([np.nan if state is None else (state[0] + state[2]) / 2 for state in states])
    return window_sums(time_us, event_imbalances(states), mids, seconds, duration_us)


def window_sums(
    time_us: np.ndarray, imbalance: np.ndarray, mids: np.ndarray, seconds: int, duration_us: int
) -> dict[str, np.ndarray]:
    """Windows from each event's time, imbalance and the mid price after it (NaN where there is none)."""
    step = seconds * MICROSECONDS
    edges = np.arange(0, duration_us + 1, step, dtype=np.int64)
    count = max(len(edges) - 1, 0)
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


# An empty side as a quote: no shares, at a price below every bid (prices are positive) or above every ask.
NO_BID: tuple[int, int] = (0, 0)
NO_ASK: tuple[int, int] = (2**62, 0)


def side_quotes(book: Any) -> tuple[int, int, int, int]:
    """(best bid, its size, best ask, its size), an empty side being no shares at a price worse than any."""
    bid_price, bid_size = NO_BID
    ask_price, ask_size = NO_ASK
    if book.bids:
        bid_price = int(book.bids[0].price_ticks)
        bid_size = sum(int(order.remaining_quantity) for order in book.bids[0].orders)
    if book.asks:
        ask_price = int(book.asks[0].price_ticks)
        ask_size = sum(int(order.remaining_quantity) for order in book.asks[0].orders)
    return bid_price, bid_size, ask_price, ask_size


def two_sided(quotes: tuple[int, int, int, int]) -> bool:
    return quotes[0] != NO_BID[0] and quotes[2] != NO_ASK[0]


def imbalances_with_empty_sides(quotes: list[tuple[int, int, int, int]]) -> np.ndarray:
    """e_n for each event, an empty side counted as no shares. The book before the first event is empty."""
    if not quotes:
        return np.zeros(0)
    columns = [np.array(column, dtype=np.int64) for column in zip((*NO_BID, *NO_ASK), *quotes)]
    return np.asarray(event_imbalance(*columns)[1:], dtype=float)


def session_windows(
    time_us: np.ndarray, quotes: list[tuple[int, int, int, int]], seconds: int, duration_us: int
) -> dict[str, dict[str, np.ndarray]]:
    """The windows of one session under each of the two rules for one-sided instants (see the module docstring)."""
    states = [q if two_sided(q) else None for q in quotes]
    mids = np.array([(q[0] + q[2]) / 2 if two_sided(q) else np.nan for q in quotes])
    return {
        RULES[0]: windows(time_us, states, seconds, duration_us),
        RULES[1]: window_sums(time_us, imbalances_with_empty_sides(quotes), mids, seconds, duration_us),
    }


def pooled_line(tables: list[dict[str, np.ndarray]], seconds: int, depth: float) -> dict[str, Any]:
    """One regression through the windows of many sessions, with the counts of windows that could be used."""
    if not tables:
        return {"fitted": False, "reason": "no whole window of this length fits in a session"}
    table = {name: np.concatenate([each[name] for each in tables]) for name in ("ofi", "mid_change_ticks")}
    report = regression(table)
    report["whole_windows_in_all_sessions"] = report.pop("whole_windows_in_the_session")
    if report["fitted"]:
        usable = np.isfinite(table["ofi"]) & np.isfinite(table["mid_change_ticks"])
        report.update(line_report(table["ofi"][usable], table["mid_change_ticks"][usable], seconds))
        report["price_change_standard_deviation_ticks"] = float(table["mid_change_ticks"][usable].std(ddof=1))
        # If slope = c / depth, this product is c; the stylised model of the paper gives 0.5. The depth is the
        # average over the time the book had both sides, also for the rule that keeps windows where it had not.
        report["slope_times_average_depth"] = report["slope_ticks_per_share"] * depth
    return report


def study_seeds(folder: Path) -> dict[str, Any]:
    """The study's registration of its evaluation: the seeds of its sessions and what identifies the design."""
    path = folder.joinpath(*STUDY_FOLDER, "registration.json")
    registration = json.loads(path.read_text())
    return {
        "registration_file": "/".join((*STUDY_FOLDER, "registration.json")),
        "design_digest": registration["design_digest"],
        "seeds": registration["spec"]["seeds"],
        "simulation_seeds": [int(seed) for seed in registration["simulation_seeds"]],
    }


def study_event_counts(folder: Path) -> dict[tuple[int, str], int]:
    """How many events the study itself recorded for each (session number, policy)."""
    counts: dict[tuple[int, str], int] = {}
    with folder.joinpath(*STUDY_FOLDER, "runs.jsonl").open() as lines:
        for line in lines:
            row = json.loads(line)
            counts[(int(row["run_index"]), str(row["variant"]))] = int(row["coverage"]["observed_records"])
    return counts


MAKER: str = "market_maker"


class SessionNotes:
    """What is kept of one session as it runs: the time and best quotes after each event, and a few counts."""

    def __init__(self) -> None:
        self.time_us: list[int] = []
        self.quotes: list[tuple[int, int, int, int]] = []
        self.orders: Counter[str] = Counter()  # by who sent them: the market maker, or the kind of arrival
        self.limit_orders = 0
        self.market_orders = 0
        self.trades = 0

    def __call__(self, record: Any) -> None:
        self.time_us.append(int(record.time_us))
        self.quotes.append(side_quotes(record.book_after))
        self.limit_orders += len(record.placed)  # the market maker's own quotes
        self.orders[MAKER] += len(record.placed)
        event = record.market
        if event is not None and event.order is not None:
            self.orders[str(event.event.kind.value)] += 1
            if getattr(event.order, "price_ticks", None) is not None:
                self.limit_orders += 1
            else:
                self.market_orders += 1
            if event.report is not None:
                self.trades += len(event.report.trades)


def policy_report(
    sessions: list[SessionNotes], seconds_each: int, window_seconds: tuple[int, ...] = WINDOW_SECONDS
) -> dict[str, Any]:
    """The pooled description and regressions of the sessions run under one quoting policy."""
    duration_us = seconds_each * MICROSECONDS
    total_us = both_us = 0.0
    depth_sum = spread_sum = 0.0
    tables: dict[int, dict[str, list[dict[str, np.ndarray]]]] = {
        seconds: {rule: [] for rule in RULES} for seconds in window_seconds
    }
    for notes in sessions:
        time_us = np.array(notes.time_us, dtype=np.int64)
        lasts_us = np.diff(np.concatenate([time_us, [duration_us]])) if len(time_us) else np.zeros(0)
        total_us += duration_us
        for quotes, lasts in zip(notes.quotes, lasts_us):
            if two_sided(quotes):
                both_us += lasts
                depth_sum += lasts * (quotes[1] + quotes[3]) / 2
                spread_sum += lasts * (quotes[2] - quotes[0])
        for seconds in window_seconds:
            if seconds <= seconds_each:
                for rule, table in session_windows(time_us, notes.quotes, seconds, duration_us).items():
                    tables[seconds][rule].append(table)
    depth = depth_sum / both_us if both_us else float("nan")
    seconds_in_all = total_us / MICROSECONDS
    return {
        "sessions": len(sessions),
        "seconds_in_all": seconds_in_all,
        "events": sum(len(notes.time_us) for notes in sessions),
        "limit_orders_per_second": sum(notes.limit_orders for notes in sessions) / seconds_in_all,
        "market_orders_per_second": sum(notes.market_orders for notes in sessions) / seconds_in_all,
        "orders_per_second_by_sender": {
            sender: count / seconds_in_all
            for sender, count in sorted(sum((notes.orders for notes in sessions), Counter()).items())
        },
        "trades": sum(notes.trades for notes in sessions),
        "share_of_time_with_bid_and_ask": both_us / total_us,
        # Both averages are over the time the book showed a bid and an ask, weighted by how long each state lasted.
        "average_depth_shares": depth,
        "average_spread_ticks": spread_sum / both_us if both_us else float("nan"),
        "windows": {
            f"{seconds}s": {rule: pooled_line(tables[seconds][rule], seconds, depth) for rule in RULES}
            for seconds in window_seconds
        },
    }


def study(folder: Path, sessions: int | None = None, seconds: int = STUDY_SECONDS) -> dict[str, Any]:
    """Run sessions of QuantLab's market-making study under both policies and measure them.

    The seeds are the first `sessions` of the study's registered ones (all of
    them if None). With the study's own length of session each run is compared
    with the study's record of it; with another length there is no record.
    """
    source = study_seeds(folder)
    seeds = source.pop("simulation_seeds")[:sessions]
    recorded = study_event_counts(folder) if seconds == STUDY_SECONDS else None
    report: dict[str, Any] = {"source": source, "session_seconds": seconds, "policies": {}}
    with importable(folder / "src"):
        from quantlab.market_making.lab import MarketMakingLab
        from quantlab.research.adapters.maker import configurations, maker_configuration

        for policy in STUDY_POLICIES:
            settings = maker_configuration(duration_us=seconds * MICROSECONDS, strategy=policy)
            kept: list[SessionNotes] = []
            for seed in seeds:
                market, maker = configurations(seed, settings)
                notes = SessionNotes()
                MarketMakingLab(market, maker, retain_records=False, record_sink=notes).run_to_completion()
                kept.append(notes)
            result = policy_report(kept, seconds)
            result["settings"] = settings
            if recorded is not None:
                result["sessions_with_the_number_of_events_the_study_recorded"] = sum(
                    recorded.get((number, policy)) == len(notes.time_us) for number, notes in enumerate(kept)
                )
            report["policies"][policy] = result
    return report


def run(sessions: int | None = None, long_seconds: int = LONG_SECONDS) -> dict[str, Any]:
    """Run the sessions of QuantLab's study, and its default run once, and write what they showed.

    `sessions` limits both sets of sessions to their first so many; the results in the repository use
    all the study's sessions and `LONG_SESSIONS` long ones of `LONG_SECONDS` seconds.
    """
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
        "study": study(folder, sessions),
        "long_sessions": study(folder, LONG_SESSIONS if sessions is None else sessions, long_seconds),
    }
    write_json(summary_path(), summary)
    return summary


def main() -> None:
    summary = run()
    report = summary["run"]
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
    for name in ("study", "long_sessions"):
        for policy, result in summary[name]["policies"].items():
            print(f"QuantLab {name}, {policy} policy: {result['sessions']} sessions of "
                  f"{summary[name]['session_seconds']} s, bid and ask both present for "
                  f"{result['share_of_time_with_bid_and_ask']:.1%} of the time, depth "
                  f"{result['average_depth_shares']:.2f}")
            for length, rules in result["windows"].items():
                for rule, line in rules.items():
                    outcome = (
                        f"{line['windows_with_both']} of {line['whole_windows_in_all_sessions']} windows, slope "
                        f"{line['slope_ticks_per_share']:.4f}, R2 {line['r_squared']:.3f}, slope x depth "
                        f"{line['slope_times_average_depth']:.3f}"
                        if line.get("fitted")
                        else f"no line: {line['reason']}"
                    )
                    print(f"  {length} {rule}: {outcome}")
    print(f"written to {summary_path()}")


if __name__ == "__main__":
    main()
