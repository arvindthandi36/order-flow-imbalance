"""Part 0: from Nasdaq's file to order book tables for the five stocks.

Run with:  python -m ofi.prepare          (add --force to split the day's file again)

Stages:

1. download  data/raw/itch/<day>.NASDAQ_ITCH50.gz            (ofi.download)
2. split     data/interim/<TICKER>.itch and market.itch      (ofi.itch)
3. build     data/processed/<day>/<TICKER>_message.parquet and
             data/processed/<day>/<TICKER>_orderbook.parquet (ofi.build)
4. check     results/order_books.json                        (ofi.book_checks)

The download and the split are slow (minutes), so their results are kept and
reused: the download if the file on disk matches its recorded checksum, the
split if it was made from the same file, for the same stocks, by the same
code, and if the files it wrote and the numbers it reported still have the
fingerprints recorded when they were written. The build and the check take seconds and are redone on
every run, so the tables and the numbers in the summary always come from the
current code.

Only the summary is small enough to keep in version control. Everything else
is rebuilt from Nasdaq's file by this script.
"""

from __future__ import annotations

import argparse
import dataclasses
import gzip
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pandas as pd

from ofi import config, itch
from ofi.book_checks import check_tables
from ofi.build import CROSS, build_from_file
from ofi.days import events_by_type, table_paths
from ofi.download import fetch_itch_file, file_digests, read_manifest
from ofi.files import write_json, write_table

def stock_file(ticker: str) -> Path:
    """Where the split stage puts one stock's raw ITCH messages."""
    return config.INTERIM_DIR / f"{ticker}.itch"


def split_report_path() -> Path:
    """Where the split stage records what it saw in the whole file."""
    return config.INTERIM_DIR / "split_report.json"


def results_path() -> Path:
    """The summary of Part 0 that is kept in version control."""
    return config.RESULTS_DIR / "order_books.json"


def split_settings() -> dict[str, Any]:
    """The settings the split stage depends on."""
    return {"file": config.ITCH_FILENAME, "tickers": list(config.TICKERS)}


def code_checksum(module: ModuleType) -> str:
    """SHA-256 of a module's source file: it changes whenever the code does."""
    return hashlib.sha256(Path(str(module.__file__)).read_bytes()).hexdigest()


# Taken once, when this program starts, so that it describes the code that is
# actually running (a file edited while the program runs would not be).
SPLIT_CODE_SHA256: str = code_checksum(itch)


def source_record() -> dict[str, Any] | None:
    """What the manifest records about the day's file, or None if it holds no record of it.

    The manifest is a file that can be edited by hand. If it does not have the
    shape the download step writes, the run stops with an error that names it.
    """
    path = config.MANIFEST_PATH
    manifest = read_manifest(path)
    files = manifest.get("files") if isinstance(manifest, dict) else None
    if not isinstance(files, dict):
        raise ValueError(
            f'{path} does not have the shape of a manifest: it should hold "files", with one entry for each '
            "downloaded file. Restore the last committed version, then run again."
        )
    recorded = files.get(config.ITCH_FILENAME)
    if recorded is None:
        return None
    if not isinstance(recorded, dict) or not isinstance(recorded.get("sha256"), str):
        raise ValueError(
            f'{path}: the entry for {config.ITCH_FILENAME} should hold the fingerprint of that file as "sha256". '
            "Restore the last committed version, then run again."
        )
    return recorded


def split_made_with() -> dict[str, Any]:
    """What a split depends on: the day's file as the manifest records it, the stocks, and the code."""
    recorded = source_record()
    return {
        "settings": split_settings(),
        "source_sha256": None if recorded is None else recorded["sha256"],
        "code_sha256": SPLIT_CODE_SHA256,
    }


def report_fingerprint(report: dict[str, Any]) -> str:
    """SHA-256 of a split's numbers, written as JSON in one fixed way (sorted names, no spaces)."""
    text = json.dumps(report, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def fingerprints(paths: list[Path]) -> dict[str, dict[str, Any]]:
    """The size and the SHA-256 fingerprint of each file, by its name."""
    return {path.name: {"bytes": path.stat().st_size, "sha256": file_digests(path)["sha256"]} for path in paths}


def earlier_split(outputs: list[Path]) -> dict[str, Any] | None:
    """The numbers of the split already on disk, or None if that split cannot be reused.

    An earlier split is reused only if it was made from the same file, for the
    same stocks, by the same code, and if its numbers and the files it wrote
    still have the fingerprints recorded when they were written. A report that
    is damaged, or that does not have the shape this program writes, says
    nothing: the split is done again.
    """
    if not split_report_path().exists() or not all(path.exists() for path in outputs):
        return None
    try:
        cached = json.loads(split_report_path().read_text())
    except ValueError:  # not text, or not JSON
        return None
    if not isinstance(cached, dict) or cached.get("made_with") != split_made_with():
        return None
    report = cached.get("report")
    try:
        # The numbers are checked before the files: they take no time to check.
        numbers_as_written = isinstance(report, dict) and cached.get("report_sha256") == report_fingerprint(report)
    except ValueError:  # a number that JSON cannot hold, which this program never writes
        numbers_as_written = False
    if not isinstance(report, dict) or not numbers_as_written:
        print("the numbers of the earlier split are not as they were written: splitting again", flush=True)
        return None
    if cached.get("files") != fingerprints(outputs):
        print("a file of the earlier split is not as it was written: splitting again", flush=True)
        return None
    return report


def split_stage(force: bool = False) -> dict[str, Any]:
    """Stream the day's file once and keep only the five stocks' messages."""
    outputs = [stock_file(name) for name in (itch.MARKET, *config.TICKERS)]
    # A manifest of the wrong shape stops the run here, before the minutes that
    # a split takes are spent on a result that could not be recorded.
    source_record()
    if not force:
        earlier = earlier_split(outputs)
        if earlier is not None:
            return earlier
    # The report is written last and removed first, so that a run that is
    # interrupted part-way is never mistaken for a finished one.
    split_report_path().unlink(missing_ok=True)
    raw_path = fetch_itch_file()
    started = time.perf_counter()
    # gzip.open unpacks the file as it is read. The uncompressed bytes exist
    # only in memory, a chunk at a time. Reading to the end also verifies the
    # checksum that every gzip file carries of its own contents.
    with gzip.open(raw_path, "rb") as source:
        report = dataclasses.asdict(itch.split_by_stock(source, config.INTERIM_DIR, config.TICKERS))
    report["settings"] = split_settings()
    # split_made_with is read now, after the download: the download is what
    # writes the manifest's record of the day's file.
    write_json(
        split_report_path(),
        {
            "made_with": split_made_with(),
            "files": fingerprints(outputs),
            "report_sha256": report_fingerprint(report),
            "report": report,
        },
    )
    print(f"split {report['total_messages']:,} messages in {time.perf_counter() - started:.0f} s")
    return report


def system_events() -> list[dict[str, Any]]:
    """The day's market-wide System Event messages: code and time."""
    events = []
    with stock_file(itch.MARKET).open("rb") as source:
        for message in itch.read_messages(source):
            if message[:1] == itch.SYSTEM_EVENT:
                fields = itch.LAYOUTS[itch.SYSTEM_EVENT].unpack(message)
                events.append({"code": fields[4].decode("ascii"), "time_ns": itch.timestamp_ns(fields[3])})
    return events


@dataclasses.dataclass(frozen=True)
class StockJob:
    """Everything needed to build and check one stock's tables.

    The stocks are processed in separate processes, and a new process starts
    from the settings written in ofi/config.py. Handing each one its settings
    explicitly makes sure that it uses the same ones as the program that
    started it and that are written into the summary.
    """

    ticker: str
    source: Path  # the stock's ITCH messages
    message_path: Path  # where to save its message table
    book_path: Path  # where to save its order book table
    levels: int
    open_ns: int  # the regular session, in nanoseconds after midnight
    close_ns: int


def stock_job(ticker: str) -> StockJob:
    """The job for one stock under the current settings."""
    message_path, book_path = table_paths(config.ITCH_DAY, ticker)
    return StockJob(
        ticker=ticker,
        source=stock_file(ticker),
        message_path=message_path,
        book_path=book_path,
        levels=config.BOOK_LEVELS,
        open_ns=config.MARKET_OPEN_S * config.NS_PER_SECOND,
        close_ns=config.MARKET_CLOSE_S * config.NS_PER_SECOND,
    )


def build_stage(job: StockJob) -> dict[str, Any]:
    """Rebuild one stock's order book and save its two tables."""
    builder = build_from_file(job.source, job.ticker, job.levels)
    for table, path in zip(builder.tables(), (job.message_path, job.book_path)):
        write_table(table, path)
    return builder.report()


def check_stage(job: StockJob, report: dict[str, Any]) -> dict[str, Any]:
    """Read one stock's two tables back from disk and check them.

    `report` is what the build stage returned. The checks run on the files as
    saved, which are the files every later part of the project reads.
    """
    messages = pd.read_parquet(job.message_path)
    book = pd.read_parquet(job.book_path)
    return {
        "events_by_type": events_by_type(messages),
        "crosses": crosses_with_quotes(report["crosses"], messages, book),
        "checks": check_tables(
            messages, book, report["shares_left_bid"], report["shares_left_ask"], job.open_ns, job.close_ns
        ),
    }


def prepare_stock(job: StockJob) -> dict[str, Any]:
    """Build, save and check one stock's tables, and return all that was learned."""
    report = build_stage(job)
    return {**report, **check_stage(job, report)}


def crosses_with_quotes(
    crosses: list[dict[str, Any]], messages: pd.DataFrame, book: pd.DataFrame
) -> list[dict[str, Any]]:
    """Add to each auction print the best bid and ask displayed at that moment."""
    rows = np.flatnonzero(messages["event"].to_numpy() == CROSS)
    if len(rows) != len(crosses):
        raise ValueError("cross events and cross records do not line up")
    return [
        {
            **cross,
            "best_bid": int(book["bid_price_1"].iloc[row]),
            "best_ask": int(book["ask_price_1"].iloc[row]),
        }
        for cross, row in zip(crosses, rows)
    ]


def run(force: bool = False, workers: int | None = None) -> dict[str, Any]:
    """Run every stage and write the summary that the report is built from."""
    split_report = split_stage(force)
    started = time.perf_counter()
    workers = len(config.TICKERS) if workers is None else workers
    jobs = [stock_job(ticker) for ticker in config.TICKERS]
    if workers == 1:
        reports = [prepare_stock(job) for job in jobs]
    else:
        # The five books are independent of each other, so they are rebuilt at
        # the same time, each in its own process.
        with ProcessPoolExecutor(max_workers=workers) as pool:
            reports = list(pool.map(prepare_stock, jobs))
    print(f"order books built and checked in {time.perf_counter() - started:.0f} s")

    # Cross-check of the split: the stock's file was filled by stock locate
    # code. Counting Add Order messages by the ticker they carry is a second,
    # independent way to find a stock's orders, and the two must agree.
    add_orders = {}
    for ticker, report in zip(config.TICKERS, reports):
        by_type = report["itch_messages_by_type"]
        in_stock_file = by_type.get("A", 0) + by_type.get("F", 0)
        named_in_whole_file = split_report["add_orders_by_symbol"][ticker]
        if in_stock_file != named_in_whole_file:
            raise ValueError(
                f"{ticker}: {named_in_whole_file} Add Order messages name it in the day's file "
                f"but its own file holds {in_stock_file}"
            )
        add_orders[ticker] = {"named_in_whole_file": named_in_whole_file, "in_stock_file": in_stock_file}

    # Is the day complete? Nasdaq's last message of every day is the System
    # Event "C" (end of messages). A file cut short would not reach it.
    # (The zero-length record that can close a file is no help here: the day
    # file ends without one, as `ended_with_marker` in the summary shows.)
    events = system_events()
    if not events or events[-1]["code"] != "C":
        raise ValueError("the file does not end with the 'end of messages' System Event: it is incomplete")

    summary = {
        "source": source_record(),
        "file": split_report,
        "add_orders_cross_check": add_orders,
        "system_events": events,
        "regular_hours": {"open_s": config.MARKET_OPEN_S, "close_s": config.MARKET_CLOSE_S},
        "book_levels": config.BOOK_LEVELS,
        "stocks": dict(zip(config.TICKERS, reports)),
    }
    write_json(results_path(), summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Rebuild the five order books from Nasdaq's file.")
    parser.add_argument("--force", action="store_true", help="split the day's file again even if that was done")
    summary = run(parser.parse_args().force)
    for ticker, report in summary["stocks"].items():
        checks = report["checks"]
        print(
            f"{ticker}: {report['itch_messages']:,} messages -> {report['events']:,} events; "
            f"executions at the best price in regular hours: "
            f"{checks['executions_at_best_regular_hours']:,} of {checks['executions_regular_hours']:,}; "
            f"book rows that differ from a replay of the messages: "
            f"{checks['rows_differing_from_replayed_messages']:,}; "
            f"did not fit the book: {sum(report['messages_that_did_not_fit_the_book'].values())}"
        )
    print(f"wrote {results_path()}")


if __name__ == "__main__":
    main()
