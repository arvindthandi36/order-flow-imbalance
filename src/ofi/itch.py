"""Read Nasdaq TotalView-ITCH 5.0 files.

ITCH is the feed on which Nasdaq publishes every visible change to its order
book. A day's file is one long run of small binary messages. Each message says
one thing ("order 123 was added", "order 123 was executed for 50 shares") and
has a fixed layout that depends on its one-letter type.

In the daily sample files every message is preceded by a 2-byte length:

    [length: 2 bytes][message: `length` bytes][length][message] ...

All numbers are big-endian (most significant byte first). Every message starts
with the same four fields:

    type (1 byte) | stock locate (2) | tracking number (2) | timestamp (6)

`stock locate` is a small integer that stands for one stock for the whole day.
The Stock Directory messages at the start of the day say which integer belongs
to which ticker. `timestamp` is the time in nanoseconds after midnight.
"""

from __future__ import annotations

import struct
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Protocol

# --- Message layouts -------------------------------------------------------
# Format characters (see the `struct` module): c = 1 character, H = 2-byte
# unsigned integer, I = 4-byte unsigned integer, Q = 8-byte unsigned integer,
# 6s / 8s = 6 or 8 raw bytes. The leading ">" means big-endian, no padding.

HEADER = ">cHH6s"  # type, stock locate, tracking number, timestamp

SYSTEM_EVENT = b"S"
STOCK_DIRECTORY = b"R"
TRADING_ACTION = b"H"
ADD_ORDER = b"A"
ADD_ORDER_MPID = b"F"
ORDER_EXECUTED = b"E"
ORDER_EXECUTED_WITH_PRICE = b"C"
ORDER_CANCEL = b"X"
ORDER_DELETE = b"D"
ORDER_REPLACE = b"U"
TRADE = b"P"
CROSS_TRADE = b"Q"
BROKEN_TRADE = b"B"
IMBALANCE = b"I"

# The message types this project decodes, with the fields after the header.
LAYOUTS: dict[bytes, struct.Struct] = {
    # event code
    SYSTEM_EVENT: struct.Struct(HEADER + "c"),
    # stock, market category, financial status, round lot size, round lots only,
    # issue classification, issue sub-type, authenticity, short sale threshold,
    # IPO flag, LULD tier, ETP flag, ETP leverage factor, inverse indicator
    STOCK_DIRECTORY: struct.Struct(HEADER + "8sccIcc2scccccIc"),
    # stock, trading state, reserved, reason
    TRADING_ACTION: struct.Struct(HEADER + "8scc4s"),
    # order reference, buy/sell, shares, stock, price
    ADD_ORDER: struct.Struct(HEADER + "QcI8sI"),
    # order reference, buy/sell, shares, stock, price, attribution (market participant)
    ADD_ORDER_MPID: struct.Struct(HEADER + "QcI8sI4s"),
    # order reference, executed shares, match number
    ORDER_EXECUTED: struct.Struct(HEADER + "QIQ"),
    # order reference, executed shares, match number, printable, execution price
    ORDER_EXECUTED_WITH_PRICE: struct.Struct(HEADER + "QIQcI"),
    # order reference, cancelled shares
    ORDER_CANCEL: struct.Struct(HEADER + "QI"),
    # order reference
    ORDER_DELETE: struct.Struct(HEADER + "Q"),
    # original order reference, new order reference, shares, price
    ORDER_REPLACE: struct.Struct(HEADER + "QQII"),
    # order reference, buy/sell, shares, stock, price, match number
    TRADE: struct.Struct(HEADER + "QcI8sIQ"),
    # shares, stock, cross price, match number, cross type
    CROSS_TRADE: struct.Struct(HEADER + "Q8sIQc"),
    # match number
    BROKEN_TRADE: struct.Struct(HEADER + "Q"),
    # paired shares, imbalance shares, imbalance direction, stock, far price,
    # near price, current reference price, cross type, price variation indicator
    IMBALANCE: struct.Struct(HEADER + "QQc8sIIIcc"),
}

# Length in bytes of every message type in the ITCH 5.0 specification. Used to
# check that the file is being read in step: one wrong byte and the lengths
# stop matching the types.
MESSAGE_LENGTHS: dict[bytes, int] = {
    b"S": 12,  # System Event
    b"R": 39,  # Stock Directory
    b"H": 25,  # Stock Trading Action
    b"Y": 20,  # Reg SHO Short Sale Price Test Restricted Indicator
    b"L": 26,  # Market Participant Position
    b"V": 35,  # Market-Wide Circuit Breaker Decline Level
    b"W": 12,  # Market-Wide Circuit Breaker Status
    b"K": 28,  # IPO Quoting Period Update
    b"J": 35,  # Limit Up - Limit Down Auction Collar
    b"h": 21,  # Operational Halt
    b"A": 36,  # Add Order
    b"F": 40,  # Add Order with MPID attribution
    b"E": 31,  # Order Executed
    b"C": 36,  # Order Executed With Price
    b"X": 23,  # Order Cancel
    b"D": 19,  # Order Delete
    b"U": 35,  # Order Replace
    b"P": 44,  # Trade (non-cross)
    b"Q": 40,  # Cross Trade
    b"B": 19,  # Broken Trade
    b"I": 50,  # Net Order Imbalance Indicator
    b"N": 20,  # Retail Price Improvement Indicator
    b"O": 48,  # Direct Listing with Capital Raise Price Discovery (added in 2023)
}

# The start of every record in a file: record length, then the message's type
# and stock locate. Reading just these 5 bytes is enough to decide whether to
# keep the message and where the next one starts.
RECORD_HEAD = struct.Struct(">HBH")
SYMBOL_OFFSET = 11  # in a Stock Directory message the 8-byte ticker follows the header
# In an Add Order message the ticker comes after the header (11 bytes), the
# order reference (8), the buy/sell letter (1) and the number of shares (4).
ADD_SYMBOL_OFFSET = 24
# A record of length zero. A file may end with one to say that the session is
# over, and reading stops there. The day file studied here ends without one
# (`ended_with_marker` is false in results/order_books.json), so a missing
# marker does not mean a file was cut short. Whether the day is complete is
# judged from its last System Event message instead (see ofi.prepare).
END_OF_SESSION = b"\x00\x00"
MARKET = "market"  # name used for messages that belong to no single stock (stock locate 0)


class ByteSource(Protocol):
    """Anything that can be read a few bytes at a time: a file, a gzip stream."""

    def read(self, size: int = -1, /) -> bytes: ...


def timestamp_ns(raw: bytes) -> int:
    """Turn the 6-byte timestamp field into nanoseconds after midnight."""
    return int.from_bytes(raw, "big")


def symbol(raw: bytes) -> str:
    """Turn a space-padded 8-byte ticker field into text: b'AAPL    ' -> 'AAPL'."""
    return raw.decode("ascii").rstrip()


def frame(message: bytes) -> bytes:
    """Put the 2-byte length in front of a message, as it is stored in a file."""
    return struct.pack(">H", len(message)) + message


def read_messages(source: ByteSource) -> Iterator[bytes]:
    """Yield the messages of an ITCH file one at a time, without their length prefix."""
    while prefix := source.read(2):
        if len(prefix) != 2:
            raise ValueError("file ends in the middle of a length prefix")
        if prefix == END_OF_SESSION:
            return
        (length,) = struct.unpack(">H", prefix)
        message = source.read(length)
        if len(message) != length:
            raise ValueError("file ends in the middle of a message")
        yield message


@dataclass(frozen=True)
class SplitReport:
    """What `split_by_stock` saw while reading a day's file."""

    total_messages: int  # every message in the file, all stocks
    total_bytes: int  # size of the uncompressed stream (it is never stored)
    messages_by_type: dict[str, int]  # message type letter -> count, all stocks
    locate_codes: dict[str, int]  # ticker -> that day's stock locate code
    kept_messages: dict[str, int]  # ticker (or "market") -> messages written to its file
    add_orders_by_symbol: dict[str, int]  # ticker -> Add Order messages that carry its name
    # True if the stream closed with the end-of-session record. False does not
    # mean the file was cut short: see END_OF_SESSION above.
    ended_with_marker: bool


def split_by_stock(
    source: ByteSource,
    out_dir: Path,
    tickers: Sequence[str],
    chunk_bytes: int = 32 * 1024 * 1024,
) -> SplitReport:
    """Read a whole day's ITCH stream once and keep only the wanted stocks.

    `source` is the uncompressed stream. It is read a chunk at a time and never
    written to disk. Each wanted stock's messages go, unchanged and in their
    original order, to `out_dir/<TICKER>.itch`. Messages that belong to no
    single stock (stock locate 0, such as "start of market hours") go to
    `out_dir/market.itch`.

    Messages are chosen by their stock locate code, because most message types
    do not carry the ticker. Add Order messages do carry it, which allows a
    cross-check: the report counts, for each wanted ticker, the Add Order
    messages in the whole file that name it, whatever their locate code. That
    count must equal the number of Add Order messages in the stock's own file.
    """
    wanted_symbols = {ticker.encode("ascii").ljust(8): ticker for ticker in tickers}
    expected_length = [-1] * 256  # indexed by the type's byte value; -1 = unknown type
    for kind, length in MESSAGE_LENGTHS.items():
        expected_length[kind[0]] = length
    directory_type = STOCK_DIRECTORY[0]
    add_types = (ADD_ORDER[0], ADD_ORDER_MPID[0])
    adds_by_symbol = {ticker: 0 for ticker in tickers}

    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {name: out_dir / f"{name}.itch" for name in [MARKET, *tickers]}
    # Write under temporary names and rename at the end, so that a file with
    # its final name is always complete.
    partial = {name: path.with_name(path.name + ".partial") for name, path in paths.items()}
    files = {name: path.open("wb") for name, path in partial.items()}

    sinks: dict[int, BinaryIO] = {0: files[MARKET]}  # stock locate -> file to write to
    names: dict[int, str] = {0: MARKET}
    kept = {name: 0 for name in paths}
    counts = [0] * 256
    total_bytes = 0
    unpack_head = RECORD_HEAD.unpack_from
    head_size = RECORD_HEAD.size

    try:
        tail = b""  # the unfinished record at the end of the previous chunk
        while chunk := source.read(chunk_bytes):
            total_bytes += len(chunk)
            buffer = tail + chunk
            position, end = 0, len(buffer)
            while end - position >= head_size:
                length, kind, locate = unpack_head(buffer, position)
                next_position = position + 2 + length
                if next_position > end:
                    break  # the rest of this record arrives with the next chunk
                if length != expected_length[kind]:
                    # An unknown type, or a known type of the wrong length. Either
                    # way the file is not what the specification describes: stop.
                    raise ValueError(
                        f"message type {bytes([kind])!r} has length {length}, "
                        f"expected {expected_length[kind]}: the file is out of step"
                    )
                counts[kind] += 1
                if kind in add_types:
                    start = position + 2 + ADD_SYMBOL_OFFSET
                    named = wanted_symbols.get(buffer[start : start + 8])
                    if named is not None:
                        adds_by_symbol[named] += 1
                sink = sinks.get(locate)
                if sink is None and kind == directory_type:
                    # A Stock Directory message introduces a stock: is it one of ours?
                    start = position + 2 + SYMBOL_OFFSET
                    ticker = wanted_symbols.get(buffer[start : start + 8])
                    if ticker is not None:
                        sink = sinks[locate] = files[ticker]
                        names[locate] = ticker
                if sink is not None:
                    sink.write(buffer[position:next_position])
                    kept[names[locate]] += 1
                position = next_position
            tail = buffer[position:]
        ended_with_marker = tail == END_OF_SESSION
        if tail and not ended_with_marker:
            raise ValueError("stream ends in the middle of a message")
    finally:
        for handle in files.values():
            handle.close()

    locate_codes = {name: locate for locate, name in names.items() if name != MARKET}
    missing = [ticker for ticker in tickers if ticker not in locate_codes]
    if missing:
        raise ValueError(f"no Stock Directory message found for {missing}")
    for name, path in paths.items():
        partial[name].replace(path)
    return SplitReport(
        total_messages=sum(counts),
        total_bytes=total_bytes,
        messages_by_type={chr(kind): count for kind, count in enumerate(counts) if count},
        locate_codes=locate_codes,
        kept_messages=kept,
        add_orders_by_symbol=adds_by_symbol,
        ended_with_marker=ended_with_marker,
    )
