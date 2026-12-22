"""Tests for reading ITCH files."""

from __future__ import annotations

import io
from pathlib import Path

import pytest

import messages as make
from ofi import itch

NINE_THIRTY_NS = 34_200 * 10**9  # 09:30:00 as nanoseconds after midnight


def test_layout_sizes_match_the_specification() -> None:
    # Every layout this project decodes must be exactly as long as the
    # specification says that message type is.
    for kind, layout in itch.LAYOUTS.items():
        assert layout.size == itch.MESSAGE_LENGTHS[kind], kind


def test_decode_an_add_order_written_out_byte_by_byte() -> None:
    # An Add Order message assembled by hand from the specification's field
    # table, so that this test does not depend on the layouts it is testing.
    raw = bytes.fromhex(
        "41"  # message type "A" (Add Order, no attribution)
        "000d"  # stock locate 13
        "0000"  # tracking number 0
        "1f1aced9f000"  # timestamp 34,200,000,000,000 ns = 09:30:00
        "00000000075bcd15"  # order reference number 123,456,789
        "42"  # buy/sell indicator "B" (buy)
        "0000012c"  # shares 300
        "4141504c20202020"  # stock "AAPL" padded with spaces to 8 characters
        "001cc21c"  # price 1,884,700 = $188.47
    )
    assert len(raw) == 36

    kind, locate, tracking, time_raw, reference, side, shares, stock, price = itch.LAYOUTS[
        itch.ADD_ORDER
    ].unpack(raw)

    assert kind == b"A"
    assert locate == 13
    assert tracking == 0
    assert itch.timestamp_ns(time_raw) == NINE_THIRTY_NS
    assert reference == 123_456_789
    assert side == b"B"
    assert shares == 300
    assert itch.symbol(stock) == "AAPL"
    assert price == 1_884_700


def test_timestamp_uses_all_six_bytes() -> None:
    # 16:00:00 is 57,600,000,000,000 ns, which needs more than 4 bytes.
    assert itch.timestamp_ns((57_600 * 10**9).to_bytes(6, "big")) == 57_600 * 10**9
    assert itch.timestamp_ns(b"\x00\x00\x00\x00\x00\x01") == 1


def test_frame_and_read_messages_round_trip() -> None:
    originals = [
        make.system_event(1, b"O"),
        make.add(2, 1, b"B", 100, 100_000),
        make.delete(3, 1),
    ]
    stream = io.BytesIO(b"".join(itch.frame(message) for message in originals))
    assert list(itch.read_messages(stream)) == originals


def test_read_messages_stops_at_the_end_of_session_marker() -> None:
    message = make.add(1, 1, b"B", 100, 100_000)
    stream = io.BytesIO(itch.frame(message) + itch.END_OF_SESSION)
    assert list(itch.read_messages(stream)) == [message]


def test_read_messages_rejects_a_truncated_file() -> None:
    whole = itch.frame(make.add(1, 1, b"B", 100, 100_000))
    with pytest.raises(ValueError):
        list(itch.read_messages(io.BytesIO(whole[:-1])))  # last byte missing
    with pytest.raises(ValueError):
        list(itch.read_messages(io.BytesIO(whole + b"\x00")))  # half a length prefix


def day_of_messages() -> list[bytes]:
    """A miniature day: two wanted stocks, one unwanted, and market-wide messages."""
    return [
        make.system_event(1, b"O"),  # market-wide: stock locate 0
        make.directory(2, "AAPL", locate=13),
        make.directory(3, "ZZZZ", locate=14),  # not wanted
        make.directory(4, "MSFT", locate=15),
        make.add(5, 1, b"B", 100, 100_000, ticker="AAPL", locate=13),
        make.add(6, 2, b"S", 200, 200_000, ticker="ZZZZ", locate=14),
        make.add(7, 3, b"S", 300, 300_000, ticker="MSFT", locate=15),
        make.other(b"I", locate=13),  # an imbalance message for AAPL: kept, not decoded
        make.delete(8, 2, locate=14),
        make.executed(9, 1, 100, locate=13),
        make.system_event(10, b"C"),
    ]


@pytest.mark.parametrize("chunk_bytes", [1, 7, 64, 1 << 20])
def test_split_by_stock_keeps_each_wanted_stock_in_order(tmp_path: Path, chunk_bytes: int) -> None:
    day = day_of_messages()
    stream = io.BytesIO(b"".join(itch.frame(message) for message in day))

    report = itch.split_by_stock(stream, tmp_path, ["AAPL", "MSFT"], chunk_bytes=chunk_bytes)

    def stored(name: str) -> list[bytes]:
        with (tmp_path / f"{name}.itch").open("rb") as handle:
            return list(itch.read_messages(handle))

    # Each file holds exactly that stock's messages, unchanged, in file order,
    # whatever the chunk size (a chunk of 1 byte cuts every record in pieces).
    assert stored("AAPL") == [day[1], day[4], day[7], day[9]]
    assert stored("MSFT") == [day[3], day[6]]
    assert stored("market") == [day[0], day[10]]
    assert sorted(path.name for path in tmp_path.iterdir()) == ["AAPL.itch", "MSFT.itch", "market.itch"]

    assert report.total_messages == 11
    assert report.total_bytes == sum(2 + len(message) for message in day)
    assert report.messages_by_type == {"S": 2, "R": 3, "A": 3, "I": 1, "D": 1, "E": 1}
    assert report.locate_codes == {"AAPL": 13, "MSFT": 15}
    assert report.kept_messages == {"market": 2, "AAPL": 4, "MSFT": 2}
    assert report.add_orders_by_symbol == {"AAPL": 1, "MSFT": 1}
    assert report.ended_with_marker is False


def test_split_by_stock_counts_add_orders_by_the_ticker_they_carry(tmp_path: Path) -> None:
    # The second AAPL order is filed under the wrong stock locate code (14, which
    # belongs to ZZZZ). The filter, which goes by locate code, does not keep it.
    # The count by ticker still sees it, so the two numbers disagree: 3 named, 2 kept.
    day = [
        make.directory(1, "AAPL", locate=13),
        make.directory(2, "ZZZZ", locate=14),
        make.add(3, 1, b"B", 100, 100_000, ticker="AAPL", locate=13),
        make.add(4, 2, b"S", 100, 100_100, ticker="AAPL", locate=14),
        make.add(5, 3, b"S", 100, 100_200, ticker="AAPL", locate=13, mpid=b"NITE"),
        make.add(6, 4, b"S", 100, 100_200, ticker="ZZZZ", locate=14),
    ]
    stream = io.BytesIO(b"".join(itch.frame(message) for message in day))
    report = itch.split_by_stock(stream, tmp_path, ["AAPL"], chunk_bytes=7)
    assert report.add_orders_by_symbol == {"AAPL": 3}
    assert report.kept_messages["AAPL"] == 3  # the directory message and two of the three orders


@pytest.mark.parametrize("chunk_bytes", [1, 7, 1 << 20])
def test_split_by_stock_recognises_the_end_of_session_marker(tmp_path: Path, chunk_bytes: int) -> None:
    day = day_of_messages()
    stream = io.BytesIO(b"".join(itch.frame(message) for message in day) + itch.END_OF_SESSION)
    report = itch.split_by_stock(stream, tmp_path, ["AAPL", "MSFT"], chunk_bytes=chunk_bytes)
    assert report.ended_with_marker is True
    assert report.total_messages == 11  # the marker is not a message


def test_split_by_stock_refuses_an_unknown_message_type(tmp_path: Path) -> None:
    unknown = b"\x00\x0c" + b"z" + bytes(11)  # 12 bytes of a type "z" that does not exist
    with pytest.raises(ValueError, match="out of step"):
        itch.split_by_stock(io.BytesIO(unknown), tmp_path, [])


def test_split_by_stock_fails_if_a_stock_is_missing(tmp_path: Path) -> None:
    stream = io.BytesIO(b"".join(itch.frame(message) for message in day_of_messages()))
    with pytest.raises(ValueError, match="GOOG"):
        itch.split_by_stock(stream, tmp_path, ["AAPL", "GOOG"])


def test_split_by_stock_detects_a_file_that_is_out_of_step(tmp_path: Path) -> None:
    good = itch.frame(make.add(1, 1, b"B", 100, 100_000))
    bad = b"\x00\x05" + b"A" + bytes(4)  # says "Add Order" but is 5 bytes long, not 36
    with pytest.raises(ValueError, match="out of step"):
        itch.split_by_stock(io.BytesIO(good + bad), tmp_path, [])


def test_split_by_stock_detects_a_truncated_stream(tmp_path: Path) -> None:
    whole = itch.frame(make.system_event(1, b"O"))
    with pytest.raises(ValueError, match="middle of a message"):
        itch.split_by_stock(io.BytesIO(whole + whole[:-3]), tmp_path, [])
