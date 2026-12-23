"""The second day: LOBSTER's free sample files for 21 June 2012.

Run with:  python -m ofi.lobster

LOBSTER (lobsterdata.com) rebuilds Nasdaq order books from the same ITCH feed
that ofi.build reads, and publishes one day of them as free samples. For each
stock there is one zip file that holds two tables as text, with no header row:

* a message file, one line per event:
      time, event type, order ID, size, price, direction
* an order book file, one line per event, the book straight after it:
      ask price 1, ask size 1, bid price 1, bid size 1, ask price 2, ...

Line i of one file belongs with line i of the other. Time is in seconds after
midnight, written with decimals down to the nanosecond. Prices are whole
numbers of 1/10,000 dollar. A level with no orders has price 9,999,999,999
(ask) or -9,999,999,999 (bid) and size 0. These are the conventions that
ofi.build copies, so the tables read here have the same layout as the ones
built there, and they are saved in the same way (see ofi.days).

The message file does not hold every event of the day. A file made for ten
levels lists the events that change those ten levels, and the trades against
hidden orders, and nothing else: an order placed or cancelled deeper in the
book has no line. The tables built in ofi.build have a row for every event at
any depth. So the number of rows, and the counts by event type, cannot be
compared between the two days. (ofi.book_checks counts, for each day, the
order events that change no visible level.)

What this module does, in order:

1. records what LOBSTER's sample pages say (which files are listed, and what
   the page on its present site returns), so that statements about where the
   data came from rest on something saved;
2. downloads each stock's zip file, tests it, and writes its address, download
   time, size and fingerprints to the manifest (data/manifest.json);
3. reads the two tables out of each zip file, exactly, and saves them.

Nothing is ever unpacked to disk: the files inside a zip are read by name,
straight from it. The zip files stay as LOBSTER served them.
"""

from __future__ import annotations

import hashlib
import io
import re
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ofi import config
from ofi.build import book_columns
from ofi.days import COMMON_COLUMNS, events_by_type, save_tables
from ofi.download import (
    CHUNK_BYTES,
    fetch_small_file,
    file_digests,
    get,
    modified_at_utc,
    read_manifest,
    record_in_manifest,
)
from ofi.files import write_json

# A sample file's name gives the stock, the day and the number of levels, as in
# LOBSTER_SampleFile_AAPL_2012-06-21_10.zip.
# [0-9] and not \d, which would also accept the digits of other alphabets.
SAMPLE_NAME = re.compile(r"LOBSTER_SampleFile_([A-Z]+)_([0-9]{4}-[0-9]{2}-[0-9]{2})_([0-9]+)\.zip")
# The tables inside are named <TICKER>_<day>_<start>_<end>_message_<levels>.csv
# and ..._orderbook_<levels>.csv, where start and end are the times the file
# covers, in milliseconds after midnight. Each of the three numbers is written
# plainly: in the digits 0 to 9, with no zero in front (0 itself is allowed).
# A name that writes them any other way is not the name of a table.
_PLAIN_NUMBER = "(0|[1-9][0-9]*)"
MEMBER_NAME = re.compile(
    r"([A-Z]+)_([0-9]{4}-[0-9]{2}-[0-9]{2})_"
    + rf"{_PLAIN_NUMBER}_{_PLAIN_NUMBER}_(message|orderbook)_{_PLAIN_NUMBER}\.csv"
)
# No file in the samples comes near this size. A zip file that claims to hold
# anything larger is refused before any of it is unpacked.
MAX_MEMBER_BYTES: int = 2 * 1024**3
# The only characters a table may hold: digits, the comma between fields, the
# minus sign (a sell order's direction, the price of an empty bid level) and
# line ends. The message table also has the decimal point of its times.
BOOK_CHARACTERS: bytes = b"0123456789,-\r\n"
MESSAGE_CHARACTERS: bytes = BOOK_CHARACTERS + b"."
# A time of day is less than this many seconds after midnight.
SECONDS_IN_A_DAY: int = 24 * 60 * 60
# The whole numbers that fit in 64 bits, which is what every column of the saved tables holds.
SMALLEST_WHOLE_NUMBER: int = -(2**63)
LARGEST_WHOLE_NUMBER: int = 2**63 - 1

# The six columns of LOBSTER's message file, in its order. The tables saved
# here have one more, `printable`, which read_sample adds.
FILE_COLUMNS: list[str] = ["time_ns", "event", "order_id", "size", "price", "direction"]


def sample_filename(ticker: str) -> str:
    """The name of one stock's sample file."""
    return f"LOBSTER_SampleFile_{ticker}_{config.LOBSTER_DATE.isoformat()}_{config.LOBSTER_LEVELS}.zip"


def sample_url(ticker: str) -> str:
    """The address one stock's sample file is downloaded from."""
    return config.LOBSTER_FILES_URL + sample_filename(ticker)


def sample_path(ticker: str) -> Path:
    """Where one stock's sample file is kept: in a folder of its own."""
    return config.LOBSTER_RAW_DIR / ticker / sample_filename(ticker)


def manifest_key(ticker: str) -> str:
    """The name under which one stock's sample file is recorded in the manifest."""
    return f"lobster/{sample_filename(ticker)}"


def listed_samples(page: str) -> list[dict[str, Any]]:
    """The sample files a page links to: name, ticker, day and number of levels."""
    found = {match.group(0): match for match in SAMPLE_NAME.finditer(page)}
    return [
        {"file": name, "ticker": match.group(1), "date": match.group(2), "levels": int(match.group(3))}
        for name, match in sorted(found.items())
    ]


def deepest_level_for_all(samples: list[dict[str, Any]], tickers: tuple[str, ...], day: str) -> int | None:
    """The largest number of levels that the listed files offer for every one of `tickers`."""
    per_ticker = [
        {sample["levels"] for sample in samples if sample["ticker"] == ticker and sample["date"] == day}
        for ticker in tickers
    ]
    shared = set.intersection(*per_ticker) if per_ticker else set()
    return max(shared) if shared else None


def describe_sample(content: bytes, ticker: str) -> dict[str, Any]:
    """Check that `content` is the zip file expected for `ticker`, and list what it holds.

    Raises an error unless it is a sound zip file that holds exactly one message
    table and one order book table for this stock, this day and this number of
    levels. Returns the time span the tables cover (from their names) and the
    name, size and SHA-256 fingerprint of every file inside.
    """
    if not content.startswith(b"PK"):  # every zip file starts with these two letters
        raise RuntimeError(
            f"LOBSTER's server did not send a zip file for {ticker}: it sent {len(content):,} bytes that "
            f"begin {content[:60]!r}. The samples may now need a login or a request form. "
            "This script does not log in: the files would have to be obtained another way."
        )
    try:
        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            return _describe_open_zip(archive, ticker)
    except zipfile.BadZipFile as error:
        raise RuntimeError(
            f"what LOBSTER's server sent for {ticker} begins like a zip file but cannot be read as one "
            f"({error}; {len(content):,} bytes received). The download was probably cut short."
        ) from error


def _describe_open_zip(archive: zipfile.ZipFile, ticker: str) -> dict[str, Any]:
    """The checks and the listing of describe_sample, on a zip file that is already open."""
    # First, from the list of contents alone and before anything is unpacked:
    # are the two tables there, and does any file claim to be too large?
    tables = _tables_inside(archive, ticker)
    # A zip file carries a checksum (CRC-32) of each file inside it.
    # testzip() unpacks every one and names the first that fails.
    damaged = archive.testzip()
    if damaged is not None:
        raise RuntimeError(f"{damaged} inside the zip file for {ticker} fails its checksum: the download is damaged")
    members = []
    for info in archive.infolist():
        fingerprint = hashlib.sha256()
        with archive.open(info) as source:
            while chunk := source.read(CHUNK_BYTES):
                fingerprint.update(chunk)
        members.append({"name": info.filename, "bytes": info.file_size, "sha256": fingerprint.hexdigest()})
    return {
        "covers_from_ms": tables["start_ms"],
        "covers_to_ms": tables["end_ms"],
        "members": members,
    }


def _tables_inside(archive: zipfile.ZipFile, ticker: str) -> dict[str, Any]:
    """Find the message table and the order book table in an open zip file.

    Only the zip file's list of contents is read. Raises an error if any file
    inside, table or not, claims to be larger than MAX_MEMBER_BYTES.
    """
    day = config.LOBSTER_DATE.isoformat()
    found: dict[str, zipfile.ZipInfo] = {}
    spans = set()
    for info in archive.infolist():
        if info.file_size > MAX_MEMBER_BYTES:
            raise RuntimeError(f"{info.filename} claims to be {info.file_size:,} bytes: refused")
        match = MEMBER_NAME.fullmatch(info.filename)
        if match is None:
            continue  # the read-me file, for instance
        name_ticker, name_day, start_ms, end_ms, kind, levels = match.groups()
        if (name_ticker, name_day, int(levels)) != (ticker, day, config.LOBSTER_LEVELS):
            raise RuntimeError(
                f"{info.filename} is not a table for {ticker} on {day} at {config.LOBSTER_LEVELS} levels"
            )
        if kind in found:
            raise RuntimeError(f"the zip file for {ticker} holds more than one {kind} table")
        if int(end_ms) <= int(start_ms):
            raise RuntimeError(
                f"{info.filename} says it covers from {int(start_ms):,} ms to {int(end_ms):,} ms after midnight: "
                "the end is not after the start"
            )
        found[kind] = info
        spans.add((int(start_ms), int(end_ms)))
    if set(found) != {"message", "orderbook"}:
        raise RuntimeError(
            f"the zip file for {ticker} should hold a message table and an order book table; "
            f"it holds {sorted(info.filename for info in archive.infolist())}"
        )
    if len(spans) != 1:
        raise RuntimeError(f"the two tables for {ticker} cover different times: {sorted(spans)}")
    start_ms, end_ms = spans.pop()
    return {"message": found["message"], "orderbook": found["orderbook"], "start_ms": start_ms, "end_ms": end_ms}


def fetch_sample(ticker: str) -> Path:
    """Make sure one stock's sample file is on disk, verified and recorded.

    First run: download, check that it is the zip file expected, save it, and
    write the manifest entry (address, download time, size, fingerprints, and
    the name, size and fingerprint of each file inside). Later runs need no
    network: the file on disk is compared with the recorded fingerprint. If
    the file has been deleted it is downloaded again and must match the record.
    """
    dest = sample_path(ticker)
    recorded = read_manifest(config.MANIFEST_PATH)["files"].get(manifest_key(ticker))
    if recorded is not None and dest.exists():
        if file_digests(dest)["sha256"] != recorded["sha256"]:
            raise RuntimeError(
                f"{dest} does not match the fingerprint recorded in the manifest. "
                "Delete that file and run again to download a fresh copy."
            )
        return dest

    url = sample_url(ticker)
    print(f"downloading {url}", flush=True)
    content, last_modified = get(url)
    # Is it a sample file at all? Asked first, so that a sign-in page or a
    # download cut short is reported as what it is.
    inside = describe_sample(content, ticker)
    sha256 = hashlib.sha256(content).hexdigest()
    if recorded is not None and sha256 != recorded["sha256"]:
        raise RuntimeError(
            f"{url} is no longer the file recorded in the manifest: it is now {len(content):,} bytes with "
            f"SHA-256 {sha256}, and the record says {recorded['bytes']:,} bytes with SHA-256 "
            f"{recorded['sha256']}. The saved results describe the recorded file."
        )
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_name(dest.name + ".partial")
    partial.write_bytes(content)
    partial.replace(dest)
    if recorded is None:
        record_in_manifest(
            config.MANIFEST_PATH,
            manifest_key(ticker),
            {
                "source_url": url,
                "source_page": config.LOBSTER_PAGE_URL,
                "trade_date": config.LOBSTER_DATE.isoformat(),
                "downloaded_at_utc": modified_at_utc(dest),
                "bytes": len(content),
                "md5": hashlib.md5(content).hexdigest(),
                "sha256": sha256,
                "server_last_modified": last_modified,
                **inside,
            },
        )
    return dest


# How far from a whole nanosecond a written time may be and still be read as
# that nanosecond: one part in this many of a nanosecond, so 0.05 nanosecond
# (see time_ns_from_text). It is kept as a whole number so that the comparison
# is made in whole numbers, which is exact however many digits a time has.
TIME_TOLERANCE_PARTS: int = 20
# No time in the samples is written with anywhere near this many characters.
# A longer text is refused before any of its digits are read.
MAX_TIME_CHARACTERS: int = 40


def time_ns_from_text(times: pd.Series) -> np.ndarray:
    """Turn times written as decimal seconds into whole nanoseconds, exactly.

    "34200.004241176" is 34,200 seconds and 4,241,176 nanoseconds, which is
    34,200,004,241,176 nanoseconds after midnight. The digits before and after
    the point are read as two whole numbers, so nothing is rounded on the way:
    the text is never turned into a number with a fractional part. A time with
    fewer than nine decimals ("34200.5") is padded with zeros on the right.

    A few times in LOBSTER's files have more than nine decimals, for example
    "36754.716797047004". Nasdaq's clock counts whole nanoseconds, so the
    extra digits cannot be part of the time. They are the trace of how the
    number was made: 36754 + 716797047 / 1e9, worked out in the binary
    fractions a computer uses for numbers with a decimal point (64-bit
    floating point), prints as exactly that text. Such a number holds about
    16 significant digits, and most decimal fractions have no exact binary
    form. Worked out in decimal, the same sum would be exact. At this time of
    day neighbouring binary fractions are about 0.007 nanosecond apart, so
    the slip is far less than a nanosecond. Such a time is read as the
    nearest whole nanosecond. A time further than 0.05 nanosecond (one part
    in TIME_TOLERANCE_PARTS) from a whole nanosecond is something else, and is
    refused. So is a text of more than MAX_TIME_CHARACTERS characters.

    Only the digits 0 to 9 count as digits, and a time must be a time of day:
    less than 86,400 seconds, so at most five digits before the point. That
    holds for the time returned too: a time that rounds up to 86,400 seconds
    is refused.
    """
    too_long = (times.str.len() > MAX_TIME_CHARACTERS).fillna(False).astype(bool)
    if too_long.any():
        longest = times[too_long].iloc[0]
        raise ValueError(
            f"the time that begins {longest[:MAX_TIME_CHARACTERS]!r} is written with {len(longest):,} characters: "
            f"a time of day in whole nanoseconds is never written with more than {MAX_TIME_CHARACTERS}"
        )
    # [0-9] and not \d, which would also accept the digits of other alphabets.
    # \Z is the very end of the text: $ would also accept a line end after it.
    parts = times.str.extract(r"^([0-9]{1,5})(?:\.([0-9]+))?\Z")
    unreadable = parts[0].isna()
    if unreadable.any():
        raise ValueError(
            f"{int(unreadable.sum())} times are not written as seconds after midnight in decimal digits, "
            f"for example {times[unreadable].iloc[0]!r}"
        )
    seconds = parts[0].astype("int64").to_numpy()
    if (seconds >= SECONDS_IN_A_DAY).any():
        raise ValueError(
            f"the time {times[seconds >= SECONDS_IN_A_DAY].iloc[0]!r} is not a time of day: "
            f"a day has {SECONDS_IN_A_DAY:,} seconds"
        )
    decimals = parts[1].fillna("")
    # copy=True: pandas hands out read-only arrays, and a few entries are changed below.
    nanoseconds = decimals.str.slice(0, 9).str.ljust(9, "0").astype("int64").to_numpy(copy=True)
    for position in np.flatnonzero((decimals.str.len() > 9).to_numpy()):
        beyond = decimals.iloc[position][9:]  # the digits after the ninth decimal
        # `beyond` over `scale` is a fraction of one nanosecond, kept as two whole numbers.
        part, scale = int(beyond), 10 ** len(beyond)
        # Both sides are whole numbers, so the limit is the same for any count of digits.
        if min(part, scale - part) * TIME_TOLERANCE_PARTS > scale:
            raise ValueError(f"the time {times.iloc[position]!r} is not a whole number of nanoseconds")
        nanoseconds[position] += 2 * part >= scale  # round to the nearest nanosecond
    result: np.ndarray = seconds * config.NS_PER_SECOND + nanoseconds
    # Rounding up can carry into the next second, and from the last second of the day into the next day.
    next_day = result >= SECONDS_IN_A_DAY * config.NS_PER_SECOND
    if next_day.any():
        raise ValueError(
            f"the time {times[next_day].iloc[0]!r} is not a time of day: to the nearest nanosecond it is "
            f"{SECONDS_IN_A_DAY:,} seconds, and a day ends before that"
        )
    return result


def count_long_times(times: pd.Series) -> int:
    """How many times are written with more than nine decimals."""
    return int((times.str.partition(".")[2].str.len() > 9).sum())


def _plain_table(archive: zipfile.ZipFile, info: zipfile.ZipInfo, allowed: bytes, ticker: str) -> bytes:
    """One table from an open zip file, once it is known to hold only the `allowed` characters.

    A number written in any other way (300.0, 3e2, +300, with a space, in
    another alphabet's digits) is refused here. What is read afterwards is
    plain digits, which can be turned into whole numbers without rounding and
    without guessing. A table with no line in it is refused as well.
    """
    content = archive.read(info)
    others = content.translate(None, delete=allowed)  # what is left once the allowed characters are taken out
    if others:
        raise ValueError(f"{info.filename} holds characters that no plain number has, such as {others[:20]!r}")
    if not content.strip(b"\r\n"):
        raise ValueError(f"{ticker}: {info.filename} is empty: it has no line of numbers")
    return content


def _fault_in(content: bytes, member: str, whole_from: int) -> str | None:
    """Say what is wrong with the first faulty line of a table, or None if this finds nothing wrong.

    Three faults are looked for: a line with a missing or empty field, a line
    with more fields than the first line, and a number that does not fit in
    64 bits. Fields before number `whole_from` are not held to that size (the
    message table's first field is a time, which time_ns_from_text checks).
    This goes through the table a line at a time, which is slow. It is only
    used once a table has failed to read, to tell the owner where.
    """
    width = 0
    for number, line in enumerate(content.splitlines(), start=1):
        if not line:
            continue  # pandas passes over blank lines too
        fields = line.split(b",")
        width = width or len(fields)
        shown = line[:200].decode("ascii", errors="replace")
        if len(fields) < width or b"" in fields:
            return f"line {number} of {member} has a missing or empty field: {shown!r}"
        if len(fields) > width:
            return f"line {number} of {member} has {len(fields)} fields and the first line has {width}: {shown!r}"
        for field in fields[whole_from:]:
            digits = field.removeprefix(b"-").lstrip(b"0")
            if not digits.isdigit():
                continue  # "0", or not a whole number at all, which is reported by what failed to read it
            # 2**63 has 19 digits: anything longer is too large, and is not turned into a number at all.
            if len(digits) > 19 or not SMALLEST_WHOLE_NUMBER <= int(field) <= LARGEST_WHOLE_NUMBER:
                return (
                    f"line {number} of {member} holds a number that does not fit in the table, "
                    f"which keeps whole numbers of 64 bits: {field[:40].decode('ascii', errors='replace')!r}"
                )
    return None


def _read_table(content: bytes, member: str, ticker: str, as_text: bool) -> pd.DataFrame:
    """Read one table, with no header row, as text fields or as 64-bit whole numbers.

    A table that cannot be read, or that has a gap in it, is reported as a
    ValueError that names the stock and the file inside the zip file.
    """
    try:
        if as_text:
            table = pd.read_csv(io.BytesIO(content), header=None, dtype=str)
        else:
            table = pd.read_csv(io.BytesIO(content), header=None, dtype="int64")
    except (ValueError, OverflowError) as error:
        fault = _fault_in(content, member, 1 if as_text else 0)
        raise ValueError(f"{ticker}: {fault or f'{member} cannot be read as a table ({error})'}") from error
    # Read as text, a missing or empty field comes back as a gap. Read as whole numbers, it fails above.
    if table.isna().any().any():
        fault = _fault_in(content, member, 1 if as_text else 0)
        raise ValueError(f"{ticker}: {fault or f'{member} has a missing or empty field'}")
    return table


def read_sample(path: Path, ticker: str) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """Read one stock's message table and order book table out of its zip file.

    Every value comes back as a 64-bit whole number. The tables have the
    column names used everywhere else in this project (see ofi.days). The
    third item returned counts what had to be allowed for while reading.
    """
    levels = config.LOBSTER_LEVELS
    with zipfile.ZipFile(path) as archive:
        tables = _tables_inside(archive, ticker)
        message_member, book_member = tables["message"].filename, tables["orderbook"].filename
        message_content = _plain_table(archive, tables["message"], MESSAGE_CHARACTERS, ticker)
        book_content = _plain_table(archive, tables["orderbook"], BOOK_CHARACTERS, ticker)
    # Neither table has a header row. The message table is read with every
    # field kept as text, and each column is turned into whole numbers
    # further down (the times need care). The order book table is whole
    # numbers throughout, and pandas reads them directly, which is exact
    # for plain digits.
    raw_messages = _read_table(message_content, message_member, ticker, as_text=True)
    raw_book = _read_table(book_content, book_member, ticker, as_text=False)

    if raw_messages.shape[1] != len(FILE_COLUMNS):
        raise ValueError(f"{ticker}: the message table has {raw_messages.shape[1]} columns, not {len(FILE_COLUMNS)}")
    if raw_book.shape[1] != 4 * levels:
        raise ValueError(f"{ticker}: the order book table has {raw_book.shape[1]} columns, not {4 * levels}")
    if len(raw_messages) != len(raw_book):
        raise ValueError(f"{ticker}: {len(raw_messages)} message lines but {len(raw_book)} order book lines")

    columns: dict[str, np.ndarray] = {"time_ns": time_ns_from_text(raw_messages[0])}
    for position, name in enumerate(FILE_COLUMNS[1:], start=1):
        try:
            columns[name] = raw_messages[position].astype("int64").to_numpy()
        except (ValueError, OverflowError) as error:
            fault = _fault_in(message_content, message_member, 1)
            unread = f"the {name} column of {message_member} cannot be read as whole numbers ({error})"
            raise ValueError(f"{ticker}: {fault or unread}") from error
    # LOBSTER's files do not mark an execution as "already reported by the row
    # beside it", as Nasdaq's feed does, so every row counts (see ofi.days).
    columns["printable"] = np.ones(len(raw_messages), dtype=np.int64)
    messages = pd.DataFrame(columns, columns=COMMON_COLUMNS)
    book = raw_book.set_axis(book_columns(levels), axis=1)
    notes = {"times_written_with_more_than_nine_decimals": count_long_times(raw_messages[0])}
    return messages, book, notes


def record_pages() -> dict[str, Any]:
    """Save LOBSTER's two sample pages and report which sample files each one lists.

    The first page is the one that lists the files used here. The second is
    the address of the samples page on LOBSTER's present site. Both are kept
    with their download time and fingerprint, so what they said that day can
    be checked later.
    """
    pages = {}
    for name, url in (
        ("samples_page.html", config.LOBSTER_PAGE_URL),
        ("present_site_page.html", config.LOBSTER_PRESENT_PAGE_URL),
    ):
        key = f"lobster/{name}"
        content = fetch_small_file(url, config.LOBSTER_RAW_DIR / "pages" / name, config.MANIFEST_PATH, key)
        pages[name] = {
            **read_manifest(config.MANIFEST_PATH)["files"][key],
            "sample_files_listed": listed_samples(content.decode("utf-8", errors="replace")),
        }
    return pages


def run() -> dict[str, Any]:
    """Fetch, read and save the five stocks' tables, and write a summary of the files."""
    pages = record_pages()
    day = config.LOBSTER_DATE.isoformat()
    listed = pages["samples_page.html"]["sample_files_listed"]
    missing = [sample_filename(t) for t in config.TICKERS if sample_filename(t) not in {s["file"] for s in listed}]
    if missing:
        raise RuntimeError(f"{config.LOBSTER_PAGE_URL} does not list {missing}")
    deepest = deepest_level_for_all(listed, config.TICKERS, day)
    if deepest != config.LOBSTER_LEVELS:
        raise RuntimeError(
            f"the deepest level the page offers for all of {config.TICKERS} is {deepest}, "
            f"but the settings ask for {config.LOBSTER_LEVELS}"
        )

    stocks = {}
    for ticker in config.TICKERS:
        path = fetch_sample(ticker)
        messages, book, notes = read_sample(path, ticker)
        save_tables(messages, book, config.LOBSTER_DAY, ticker)
        time_ns = messages["time_ns"].to_numpy()
        stocks[ticker] = {
            "file": read_manifest(config.MANIFEST_PATH)["files"][manifest_key(ticker)],
            "rows": len(messages),
            "first_time_ns": int(time_ns[0]),
            "last_time_ns": int(time_ns[-1]),
            "events_by_type": events_by_type(messages),
            **notes,
        }
        print(f"{ticker}: {len(messages):,} rows read from {path.name}")

    summary = {
        "day": config.LOBSTER_DAY,
        "levels": config.LOBSTER_LEVELS,
        "deepest_level_listed_for_all_five": deepest,
        "pages": pages,
        "stocks": stocks,
    }
    write_json(config.RESULTS_DIR / "lobster_files.json", summary)
    return summary


if __name__ == "__main__":
    run()
