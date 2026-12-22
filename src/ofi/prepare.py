"""Part 0: from Nasdaq's file to order book tables for the five stocks.

Run with:  python -m ofi.prepare          (add --force to split the day's file again)

Stages:

1. download  data/raw/itch/<day>.NASDAQ_ITCH50.gz            (ofi.download)
2. split     data/interim/<TICKER>.itch and market.itch      (ofi.itch)
3. build     data/processed/<TICKER>_message.parquet and
             data/processed/<TICKER>_orderbook.parquet       (ofi.build)
4. check     results/order_books.json                        (ofi.book_checks)

The download and the split are slow (minutes), so their results are kept and
reused: the download if the file on disk matches its recorded checksum, the
split if it was made from the same file, for the same stocks, by the same
code. The build and the check take seconds and are redone on every run, so
the tables and the numbers in the summary always come from the current code.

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
from ofi.download import fetch_itch_file, read_manifest

EVENT_NAMES: dict[int, str] = {
    1: "new_order",
    2: "partial_cancel",
    3: "delete",
    4: "execution",
    5: "hidden_execution",
    6: "cross",
    7: "trading_action",
}


def stock_file(ticker: str) -> Path:
    """Where the split stage puts one stock's raw ITCH messages."""
    return config.INTERIM_DIR / f"{ticker}.itch"


def split_report_path() -> Path:
    """Where the split stage records what it saw in the whole file."""
    return config.INTERIM_DIR / "split_report.json"


def table_paths(ticker: str) -> tuple[Path, Path]:
    """Where the build stage puts a stock's message table and order book table."""
    return (
        config.PROCESSED_DIR / f"{ticker}_message.parquet",
        config.PROCESSED_DIR / f"{ticker}_orderbook.parquet",
    )


def results_path() -> Path:
    """The summary of Part 0 that is kept in version control."""
    return config.RESULTS_DIR / "order_books.json"


def split_settings() -> dict[str, Any]:
    """The settings the split stage depends on."""
    return {"file": config.ITCH_FILENAME, "tickers": list(config.TICKERS)}


def code_checksum(module: ModuleType) -> str:
    """SHA-256 of a module's source file: it changes whenever the code does."""
    return hashlib.sha256(Path(str(module.__file__)).read_bytes()).hexdigest()


def split_stage(force: bool = False) -> dict[str, Any]:
    """Stream the day's file once and keep only the five stocks' messages."""
    # An earlier result is reused only if it was made from the same file, for
    # the same stocks, by the same code.
    made_with = {"settings": split_settings(), "code_sha256": code_checksum(itch)}
    outputs = [stock_file(name) for name in (itch.MARKET, *config.TICKERS)]
    if not force and split_report_path().exists() and all(path.exists() for path in outputs):
        cached: dict[str, Any] = json.loads(split_report_path().read_text())
        if cached.get("made_with") == made_with:
            earlier: dict[str, Any] = cached["report"]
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
    split_report_path().write_text(json.dumps({"made_with": made_with, "report": report}, indent=2) + "\n")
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


def build_stage(ticker: str) -> dict[str, Any]:
    """Rebuild one stock's order book and save its two tables."""
    builder = build_from_file(stock_file(ticker), ticker, config.BOOK_LEVELS)
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    for table, path in zip(builder.tables(), table_paths(ticker)):
        # Written under a temporary name and renamed when complete, so that a
        # table on disk is never half-written.
        partial = path.with_name(path.name + ".partial")
        table.to_parquet(partial, index=False)
        partial.replace(path)
    return builder.report()


def check_stage(ticker: str, report: dict[str, Any]) -> dict[str, Any]:
    """Read one stock's two tables back from disk and check them.

    `report` is what the build stage returned. The checks run on the files as
    saved, which are the files every later part of the project reads.
    """
    message_path, book_path = table_paths(ticker)
    messages = pd.read_parquet(message_path)
    book = pd.read_parquet(book_path)
    return {
        "events_by_type": events_by_type(messages),
        "crosses": crosses_with_quotes(report["crosses"], messages, book),
        "checks": check_tables(
            messages,
            book,
            report["shares_left_bid"],
            report["shares_left_ask"],
            config.MARKET_OPEN_S * config.NS_PER_SECOND,
            config.MARKET_CLOSE_S * config.NS_PER_SECOND,
        ),
    }


def prepare_stock(ticker: str) -> dict[str, Any]:
    """Build, save and check one stock's tables, and return all that was learned."""
    report = build_stage(ticker)
    return {**report, **check_stage(ticker, report)}


def events_by_type(messages: pd.DataFrame) -> dict[str, int]:
    """How many events of each type the message table holds."""
    counts = np.bincount(messages["event"].to_numpy(), minlength=len(EVENT_NAMES) + 1)
    return {name: int(counts[code]) for code, name in EVENT_NAMES.items()}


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
    if workers == 1:
        reports = [prepare_stock(ticker) for ticker in config.TICKERS]
    else:
        # The five books are independent of each other, so they are rebuilt at
        # the same time, each in its own process.
        with ProcessPoolExecutor(max_workers=workers) as pool:
            reports = list(pool.map(prepare_stock, config.TICKERS))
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
    events = system_events()
    if not events or events[-1]["code"] != "C":
        raise ValueError("the file does not end with the 'end of messages' System Event: it is incomplete")

    summary = {
        "source": read_manifest(config.MANIFEST_PATH)["files"].get(config.ITCH_FILENAME),
        "file": split_report,
        "add_orders_cross_check": add_orders,
        "system_events": events,
        "regular_hours": {"open_s": config.MARKET_OPEN_S, "close_s": config.MARKET_CLOSE_S},
        "book_levels": config.BOOK_LEVELS,
        "stocks": dict(zip(config.TICKERS, reports)),
    }
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    results_path().write_text(json.dumps(summary, indent=2) + "\n")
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
