"""Tests for reading ITCH files."""

from __future__ import annotations

import io
from pathlib import Path

import pytest

import messages as make
from ofi import itch

NINE_THIRTY_NS = 34_200 * 10**9  # 09:30:00 as nanoseconds after midnight


# The length in bytes of every message type, typed in here from the field
# tables of the ITCH 5.0 specification, so that the module's own table is
# checked against something written outside it.
SPEC_LENGTHS: dict[str, int] = {
    "S": 12, "R": 39, "H": 25, "Y": 20, "L": 26, "V": 35, "W": 12, "K": 28, "J": 35, "h": 21,
    "A": 36, "F": 40, "E": 31, "C": 36, "X": 23, "D": 19, "U": 35, "P": 44, "Q": 40, "B": 19,
    "I": 50, "N": 20, "O": 48,
}  # fmt: skip


def test_message_lengths_are_those_of_the_specification() -> None:
    assert {kind.decode("ascii"): length for kind, length in itch.MESSAGE_LENGTHS.items()} == SPEC_LENGTHS
    # Every layout this project decodes is exactly as long as its message type.
    for kind, layout in itch.LAYOUTS.items():
        assert layout.size == SPEC_LENGTHS[kind.decode("ascii")], kind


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


# One message of every other type the project decodes. Like the Add Order above,
# each was put together field by field from the specification's field tables,
# without the layouts under test: two hexadecimal digits are one byte, so a
# 4-byte field is 8 digits. After each message come the values it must decode
# to, in field order, with the timestamp already turned into nanoseconds.
SPEC_EXAMPLES: dict[bytes, tuple[bytes, tuple[object, ...]]] = {
    itch.SYSTEM_EVENT: (
        bytes.fromhex(
            "53"  # message type "S" (System Event)
            "0000"  # stock locate 0: the message is about the whole market
            "0000"  # tracking number 0
            "1f1aced9f000"  # timestamp 34,200,000,000,000 ns = 09:30:00
            "51"  # event code "Q" (start of market hours)
        ),
        (b"S", 0, 0, NINE_THIRTY_NS, b"Q"),
    ),
    itch.STOCK_DIRECTORY: (
        bytes.fromhex(
            "52"  # message type "R" (Stock Directory)
            "000d"  # stock locate 13
            "0000"  # tracking number 0
            "0a3497b81200"  # timestamp 11,221,000,000,000 ns = 03:07:01
            "4141504c20202020"  # stock "AAPL" padded with spaces to 8 characters
            "51"  # market category "Q"
            "4e"  # financial status indicator "N"
            "00000064"  # round lot size 100
            "4e"  # round lots only "N"
            "43"  # issue classification "C"
            "5a20"  # issue sub-type "Z "
            "50"  # authenticity "P"
            "4e"  # short sale threshold indicator "N"
            "4e"  # IPO flag "N"
            "31"  # LULD reference price tier "1"
            "4e"  # ETP flag "N"
            "00000003"  # ETP leverage factor 3
            "59"  # inverse indicator "Y"
        ),
        (b"R", 13, 0, 11_221 * 10**9, b"AAPL    ", b"Q", b"N", 100, b"N", b"C", b"Z ", b"P", b"N", b"N", b"1",
         b"N", 3, b"Y"),
    ),
    itch.TRADING_ACTION: (
        bytes.fromhex(
            "48"  # message type "H" (Stock Trading Action)
            "000d"  # stock locate 13
            "0000"  # tracking number 0
            "0a3497b81200"  # timestamp 11,221,000,000,000 ns = 03:07:01
            "4141504c20202020"  # stock "AAPL"
            "54"  # trading state "T" (trading)
            "20"  # reserved
            "4c554450"  # reason "LUDP"
        ),
        (b"H", 13, 0, 11_221 * 10**9, b"AAPL    ", b"T", b" ", b"LUDP"),
    ),
    itch.ADD_ORDER_MPID: (
        bytes.fromhex(
            "46"  # message type "F" (Add Order with attribution)
            "146b"  # stock locate 5,227
            "0000"  # tracking number 0
            "1f1aced9f000"  # timestamp 09:30:00
            "000000003ade68b1"  # order reference number 987,654,321
            "53"  # buy/sell indicator "S" (sell)
            "000000c8"  # shares 200
            "4d53465420202020"  # stock "MSFT"
            "0011d154"  # price 1,167,700 = $116.77
            "4e495445"  # attribution "NITE"
        ),
        (b"F", 5_227, 0, NINE_THIRTY_NS, 987_654_321, b"S", 200, b"MSFT    ", 1_167_700, b"NITE"),
    ),
    itch.ORDER_EXECUTED: (
        bytes.fromhex(
            "45"  # message type "E" (Order Executed)
            "000e"  # stock locate 14
            "0000"  # tracking number 0
            "1f1aced9f000"  # timestamp 09:30:00
            "00000000075bcd15"  # order reference number 123,456,789
            "00000096"  # executed shares 150
            "000000000084db98"  # match number 8,706,968
        ),
        (b"E", 14, 0, NINE_THIRTY_NS, 123_456_789, 150, 8_706_968),
    ),
    itch.ORDER_EXECUTED_WITH_PRICE: (
        bytes.fromhex(
            "43"  # message type "C" (Order Executed With Price)
            "000e"  # stock locate 14
            "0000"  # tracking number 0
            "1f1aced9f000"  # timestamp 09:30:00
            "00000000075bcd15"  # order reference number 123,456,789
            "00000032"  # executed shares 50
            "000000000005359d"  # match number 341,405
            "4e"  # printable "N"
            "001ccd0c"  # execution price 1,887,500 = $188.75
        ),
        (b"C", 14, 0, NINE_THIRTY_NS, 123_456_789, 50, 341_405, b"N", 1_887_500),
    ),
    itch.ORDER_CANCEL: (
        bytes.fromhex(
            "58"  # message type "X" (Order Cancel)
            "000e"  # stock locate 14
            "0000"  # tracking number 0
            "1f1aced9f000"  # timestamp 09:30:00
            "000000000000d903"  # order reference number 55,555
            "00000028"  # cancelled shares 40
        ),
        (b"X", 14, 0, NINE_THIRTY_NS, 55_555, 40),
    ),
    itch.ORDER_DELETE: (
        bytes.fromhex(
            "44"  # message type "D" (Order Delete)
            "000e"  # stock locate 14
            "0000"  # tracking number 0
            "1f1aced9f000"  # timestamp 09:30:00
            "0000000000012fd1"  # order reference number 77,777
        ),
        (b"D", 14, 0, NINE_THIRTY_NS, 77_777),
    ),
    itch.ORDER_REPLACE: (
        bytes.fromhex(
            "55"  # message type "U" (Order Replace)
            "000e"  # stock locate 14
            "0000"  # tracking number 0
            "1f1aced9f000"  # timestamp 09:30:00
            "00000000000f4241"  # original order reference number 1,000,001
            "00000000000f4242"  # new order reference number 1,000,002
            "00000050"  # shares 80
            "000186a0"  # price 100,000 = $10.00
        ),
        (b"U", 14, 0, NINE_THIRTY_NS, 1_000_001, 1_000_002, 80, 100_000),
    ),
    itch.TRADE: (
        bytes.fromhex(
            "50"  # message type "P" (Trade, non-cross)
            "1027"  # stock locate 4,135
            "0000"  # tracking number 0
            "1f1aced9f000"  # timestamp 09:30:00
            "0000000000000000"  # order reference number 0
            "42"  # buy/sell indicator "B"
            "0000001e"  # shares 30
            "494e544320202020"  # stock "INTC"
            "00081c90"  # price 531,600 = $53.16
            "000000000003e135"  # match number 254,261
        ),
        (b"P", 4_135, 0, NINE_THIRTY_NS, 0, b"B", 30, b"INTC    ", 531_600, 254_261),
    ),
    itch.CROSS_TRADE: (
        bytes.fromhex(
            "51"  # message type "Q" (Cross Trade)
            "000e"  # stock locate 14
            "0000"  # tracking number 0
            "34630b8a0000"  # timestamp 57,600,000,000,000 ns = 16:00:00
            "000000000021afeb"  # shares 2,207,723 (8 bytes here, not 4 as in the other messages)
            "4141504c20202020"  # stock "AAPL"
            "001cc21c"  # cross price 1,884,700 = $188.47
            "000000000084db98"  # match number 8,706,968
            "43"  # cross type "C" (closing cross)
        ),
        (b"Q", 14, 0, 57_600 * 10**9, 2_207_723, b"AAPL    ", 1_884_700, 8_706_968, b"C"),
    ),
    itch.BROKEN_TRADE: (
        bytes.fromhex(
            "42"  # message type "B" (Broken Trade)
            "000e"  # stock locate 14
            "0000"  # tracking number 0
            "1f1aced9f000"  # timestamp 09:30:00
            "0000000000067932"  # match number 424,242
        ),
        (b"B", 14, 0, NINE_THIRTY_NS, 424_242),
    ),
    # (This one is a real message: the first of its type for AAPL in the file
    # of 27 March 2019, cut into fields by the specification's field table.)
    itch.IMBALANCE: (
        bytes.fromhex(
            "49"  # message type "I" (Net Order Imbalance Indicator)
            "000e"  # stock locate 14
            "0000"  # tracking number 0
            "1efee391e35f"  # timestamp 34,080,088,515,423 ns = 09:28:00.088515423
            "0000000000032989"  # paired shares 207,241: what the auction could match (8 bytes)
            "0000000000000000"  # imbalance shares 0: nothing left over (8 bytes)
            "4e"  # imbalance direction "N" (no imbalance)
            "4141504c20202020"  # stock "AAPL"
            "001cd02c"  # far price 1,888,300 = $188.83
            "001cd02c"  # near price 1,888,300
            "001cd02c"  # current reference price 1,888,300
            "4f"  # cross type "O" (the opening auction)
            "4c"  # price variation indicator "L"
        ),
        (b"I", 14, 0, 34_080_088_515_423, 207_241, 0, b"N", b"AAPL    ", 1_888_300, 1_888_300, 1_888_300,
         b"O", b"L"),
    ),
}  # fmt: skip


@pytest.mark.parametrize("kind", sorted(SPEC_EXAMPLES))
def test_decode_one_message_of_each_type_written_out_byte_by_byte(kind: bytes) -> None:
    raw, expected = SPEC_EXAMPLES[kind]
    assert len(raw) == SPEC_LENGTHS[kind.decode("ascii")]
    fields = itch.LAYOUTS[kind].unpack(raw)
    decoded = (*fields[:3], itch.timestamp_ns(fields[3]), *fields[4:])
    assert decoded == expected


def test_every_decoded_type_has_an_example_written_out_byte_by_byte() -> None:
    # Add Order ("A") has its own test above. Every other layout is in SPEC_EXAMPLES.
    assert set(SPEC_EXAMPLES) | {itch.ADD_ORDER} == set(itch.LAYOUTS)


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
