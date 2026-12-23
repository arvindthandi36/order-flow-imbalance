"""Part 1: put both days' tables through the same checks.

Run with:  python -m ofi.day_checks

The tables of 27 March 2019 were rebuilt here from Nasdaq's messages. Those of
21 June 2012 were rebuilt by LOBSTER. Before anything is estimated from them,
both are put through one set of checks that needs only the columns the two
days share (ofi.book_checks.check_rows):

* a displayed order trades only at the best price on its side;
* the book is never crossed or locked, and both sides are quoted;
* price levels are in order and sizes are positive;
* the best bid and ask sit on whole cents;
* each row's book is the previous row's book changed by exactly that row's
  event, as far as the visible levels can tell.

One more count is not a fault but a difference between the days: the order
events that change no visible level, which are events deeper in the book than
the table shows. The tables rebuilt here have a row for every event. LOBSTER's
files leave those events out, so numbers of rows cannot be compared between
the days.

The counts are made twice: over the regular session [09:30, 16:00), and over
the part of it that the analysis uses, [10:00, 15:30) (see ofi.session).

Everything is written to results/day_checks.json. Nothing is repaired or left
out here: a count above zero is reported as it is.
"""

from __future__ import annotations

import dataclasses
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import pandas as pd

from ofi import config
from ofi.book_checks import check_rows, rows_not_explained
from ofi.days import DESCRIPTIONS, STARTS_EMPTY, events_by_type, table_paths
from ofi.files import write_json
from ofi.session import analysis_window_ns, clock, regular_hours_ns


def results_path() -> Path:
    """The summary of the checks that is kept in version control."""
    return config.RESULTS_DIR / "day_checks.json"


def stretches() -> dict[str, tuple[int, int]]:
    """The stretches of the day the checks are counted over, each as [start, end) in nanoseconds."""
    return {"regular_hours": regular_hours_ns(), "analysis_window": analysis_window_ns()}


@dataclasses.dataclass(frozen=True)
class DayJob:
    """Everything needed to check one stock's tables for one day.

    The jobs run in separate processes, and a new process starts from the
    settings written in ofi/config.py. Handing each one its settings
    explicitly makes sure it uses the ones in force in the program that
    started it.
    """

    day: str
    ticker: str
    message_path: Path
    book_path: Path
    starts_empty: bool  # is the book before the first row known to be empty?
    stretches: tuple[tuple[str, int, int], ...]  # name, start and end in nanoseconds
    tick: int  # the smallest price step, in price units


def day_job(day: str, ticker: str) -> DayJob:
    """The job for one stock on one day under the current settings."""
    message_path, book_path = table_paths(day, ticker)
    return DayJob(
        day=day,
        ticker=ticker,
        message_path=message_path,
        book_path=book_path,
        starts_empty=STARTS_EMPTY[day],
        stretches=tuple((name, start, end) for name, (start, end) in stretches().items()),
        tick=config.TICK,
    )


def check_stock(job: DayJob) -> dict[str, Any]:
    """Read one stock's two tables for one day and check them."""
    messages = pd.read_parquet(job.message_path)
    book = pd.read_parquet(job.book_path)
    time_ns = messages["time_ns"].to_numpy()
    # The row-by-row check is the slow one, so it is worked out once for the whole table.
    not_explained = rows_not_explained(messages, book, job.starts_empty)
    result: dict[str, Any] = {
        "rows_in_table": len(messages),
        "first_time": clock(time_ns[0]),
        "last_time": clock(time_ns[-1]),
    }
    for name, start_ns, end_ns in job.stretches:
        inside = (time_ns >= start_ns) & (time_ns < end_ns)
        result[name] = {
            "checks": check_rows(messages, book, start_ns, end_ns, not_explained, job.tick),
            "events_by_type": events_by_type(messages[inside]),
        }
    return result


def totals(stocks: dict[str, dict[str, Any]], stretch: str) -> dict[str, dict[str, int]]:
    """Add up each count over the stocks, for one stretch of the day."""
    summed: dict[str, dict[str, int]] = {"checks": {}, "events_by_type": {}}
    for report in stocks.values():
        for group, counts in summed.items():
            for name, count in report[stretch][group].items():
                counts[name] = counts.get(name, 0) + count
    return summed


def run(workers: int | None = None) -> dict[str, Any]:
    """Check every stock on every day and write the summary."""
    started = time.perf_counter()
    jobs = [day_job(day, ticker) for day in config.DAYS for ticker in config.TICKERS]
    workers = len(jobs) if workers is None else workers
    if workers == 1:
        reports = [check_stock(job) for job in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            reports = list(pool.map(check_stock, jobs))
    print(f"both days checked in {time.perf_counter() - started:.0f} s")

    summary: dict[str, Any] = {
        "stretches": {name: [clock(start), clock(end)] for name, (start, end) in stretches().items()},
        "days": {},
    }
    for day in config.DAYS:
        stocks = {job.ticker: report for job, report in zip(jobs, reports) if job.day == day}
        summary["days"][day] = {
            "description": DESCRIPTIONS[day],
            "book_known_to_start_empty": STARTS_EMPTY[day],
            "levels": len(pd.read_parquet(table_paths(day, config.TICKERS[0])[1]).columns) // 4,
            "stocks": stocks,
            "all_stocks": {name: totals(stocks, name) for name in stretches()},
        }
    write_json(results_path(), summary)
    return summary


def main() -> None:
    summary = run()
    for day, report in summary["days"].items():
        print(f"{day}: {report['description']}")
        for name in summary["stretches"]:
            checks = report["all_stocks"][name]["checks"]
            # An execution in the very first row of a table has no book before it to be compared with.
            first_rows = checks["executions_with_no_row_before"]
            print(
                f"  {name}: {checks['rows']:,} rows, of which {checks['order_events_that_change_no_visible_level']:,} "
                f"are order events that change no visible level; executions at the best price "
                f"{checks['executions_at_best']:,} of the {checks['executions'] - first_rows:,} that can be compared "
                f"({first_rows:,} more are the first row of a table); "
                f"rows not explained by their event {checks['rows_not_explained_by_their_event']:,}; "
                f"crossed {checks['rows_crossed']:,}; locked {checks['rows_locked']:,}; "
                f"best quote off the tick {checks['rows_with_best_quote_off_the_tick']:,}"
            )
    print(f"written to {results_path()}")


if __name__ == "__main__":
    main()
