"""Tests for reading LOBSTER's sample files (no network: the server is faked).

The zip files used here are built inside the tests, a few lines long, in the
layout of the real ones: a message table, an order book table and a read-me.
"""

from __future__ import annotations

import hashlib
import io
import json
import zipfile
from pathlib import Path

import pandas as pd
import pytest

from ofi import config, lobster
from ofi import download as downloader
from ofi.days import load_tables
from ofi.download import read_manifest
from ofi.lobster import (
    count_long_times,
    deepest_level_for_all,
    describe_sample,
    fetch_sample,
    listed_samples,
    read_sample,
    sample_filename,
    sample_path,
    sample_url,
    time_ns_from_text,
)

# Three events for a stock called TEST, with a book of two levels a side.
#   1. 09:30:00.5        a buy order (id 11) for 100 shares at 10.00 joins
#   2. 09:30:01          a sell order (id 12) for 300 shares at 10.02 joins
#   3. 09:30:01.25       40 shares of order 12 are executed
MESSAGE_LINES = [
    "34200.5,1,11,100,100000,1",
    "34201,1,12,300,100200,-1",
    "34201.25,4,12,40,100200,-1",
]
# ask price 1, ask size 1, bid price 1, bid size 1, ask price 2, ask size 2, bid price 2, bid size 2
BOOK_LINES = [
    "100300,500,100000,100,9999999999,0,99900,200",
    "100200,300,100000,100,100300,500,99900,200",
    "100200,260,100000,100,100300,500,99900,200",
]
MESSAGE_NAME = "TEST_2012-06-21_34200000_57600000_message_2.csv"
BOOK_NAME = "TEST_2012-06-21_34200000_57600000_orderbook_2.csv"
README = b"Sample Files Readme\n"
SERVER_DATE = "Mon, 26 Oct 2026 11:56:49 GMT"


def make_zip(members: dict[str, bytes] | None = None, compression: int = zipfile.ZIP_STORED) -> bytes:
    """A zip file holding `members` (by default the three files of a sound sample)."""
    if members is None:
        members = {
            BOOK_NAME: "\n".join(BOOK_LINES).encode() + b"\n",
            MESSAGE_NAME: "\n".join(MESSAGE_LINES).encode() + b"\n",
            "LOBSTER_SampleFiles_ReadMe.txt": README,
        }
    buffer = io.BytesIO()
    # ZIP_STORED, the default here, keeps each file's bytes as they are, which lets a test damage one.
    with zipfile.ZipFile(buffer, "w", compression) as archive:
        for name, body in members.items():
            archive.writestr(name, body)
    return buffer.getvalue()


@pytest.fixture
def tiny_lobster(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Settings for one stock, TEST, with two levels, and every folder in a temporary place."""
    monkeypatch.setattr(config, "TICKERS", ("TEST",))
    monkeypatch.setattr(config, "LOBSTER_LEVELS", 2)
    monkeypatch.setattr(config, "LOBSTER_RAW_DIR", tmp_path / "raw" / "lobster")
    monkeypatch.setattr(config, "PROCESSED_DIR", tmp_path / "processed")
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(config, "MANIFEST_PATH", tmp_path / "manifest.json")
    return tmp_path


def serve(monkeypatch: pytest.MonkeyPatch, content: bytes) -> list[str]:
    """Make the fake server answer every zip request with `content`. Returns the list of addresses asked for."""
    asked: list[str] = []

    def fake_get(url: str) -> tuple[bytes, str]:
        asked.append(url)
        return content, SERVER_DATE

    monkeypatch.setattr(lobster, "get", fake_get)
    return asked


# --- names and addresses ----------------------------------------------------


def test_the_name_and_address_of_a_sample_file() -> None:
    assert sample_filename("AAPL") == "LOBSTER_SampleFile_AAPL_2012-06-21_10.zip"
    assert sample_url("AAPL") == "https://php.lobsterdata.com/info/sample/LOBSTER_SampleFile_AAPL_2012-06-21_10.zip"
    assert lobster.manifest_key("AAPL") == "lobster/LOBSTER_SampleFile_AAPL_2012-06-21_10.zip"
    # Each stock has its own file at its own address.
    assert sample_url("MSFT") == "https://php.lobsterdata.com/info/sample/LOBSTER_SampleFile_MSFT_2012-06-21_10.zip"
    # Each downloaded file sits in a folder of its own.
    assert sample_path("AAPL") == config.LOBSTER_RAW_DIR / "AAPL" / "LOBSTER_SampleFile_AAPL_2012-06-21_10.zip"
    assert sample_path("MSFT").parent != sample_path("AAPL").parent


# --- what a page lists ------------------------------------------------------

PAGE = """
<a href="sample/LOBSTER_SampleFile_AAPL_2012-06-21_1.zip">AAPL level 1</a>
<a href="sample/LOBSTER_SampleFile_AAPL_2012-06-21_10.zip">AAPL level 10</a>
<a href="sample/LOBSTER_SampleFile_AAPL_2012-06-21_10.zip">the same file, linked twice</a>
<a href="sample/LOBSTER_SampleFile_AAPL_2012-06-21_50.zip">AAPL level 50</a>
<a href="sample/LOBSTER_SampleFile_MSFT_2012-06-21_10.zip">MSFT level 10</a>
<a href="sample/LOBSTER_SampleFile_MSFT_2012-06-21_5.zip">MSFT level 5</a>
<a href="sample/LOBSTER_SampleFile_MSFT_2012-06-22_50.zip">MSFT, another day</a>
<a href="other/Something_else.zip">not a sample file</a>
"""


def test_listed_samples_reads_each_file_name_once() -> None:
    assert listed_samples(PAGE) == [
        {"file": "LOBSTER_SampleFile_AAPL_2012-06-21_1.zip", "ticker": "AAPL", "date": "2012-06-21", "levels": 1},
        {"file": "LOBSTER_SampleFile_AAPL_2012-06-21_10.zip", "ticker": "AAPL", "date": "2012-06-21", "levels": 10},
        {"file": "LOBSTER_SampleFile_AAPL_2012-06-21_50.zip", "ticker": "AAPL", "date": "2012-06-21", "levels": 50},
        {"file": "LOBSTER_SampleFile_MSFT_2012-06-21_10.zip", "ticker": "MSFT", "date": "2012-06-21", "levels": 10},
        {"file": "LOBSTER_SampleFile_MSFT_2012-06-21_5.zip", "ticker": "MSFT", "date": "2012-06-21", "levels": 5},
        {"file": "LOBSTER_SampleFile_MSFT_2012-06-22_50.zip", "ticker": "MSFT", "date": "2012-06-22", "levels": 50},
    ]
    assert listed_samples("<html>a page with no links to sample files</html>") == []
    # The order of the links on the page does not matter.
    upside_down = "\n".join(reversed(PAGE.strip().splitlines()))
    assert listed_samples(upside_down) == listed_samples(PAGE)


def test_listed_samples_takes_only_the_digits_0_to_9_for_digits() -> None:
    plain = '<a href="sample/LOBSTER_SampleFile_AAPL_2012-06-21_10.zip">level 10</a>'
    assert [sample["levels"] for sample in listed_samples(plain)] == [10]
    # The same name with its level, or its year, in the digits of other alphabets is not a sample file's name.
    assert listed_samples(plain.replace("_10.zip", "_\u0661\u0660.zip")) == []  # Arabic-Indic digits
    assert listed_samples(plain.replace("_10.zip", "_\uff11\uff10.zip")) == []  # full-width digits
    assert listed_samples(plain.replace("2012-", "\u0662\u0660\u0661\u0662-")) == []


def test_the_deepest_level_that_every_stock_has() -> None:
    samples = listed_samples(PAGE)
    # AAPL has 1, 10 and 50 on the day; MSFT has 5 and 10 (its 50 is for another day).
    assert deepest_level_for_all(samples, ("AAPL", "MSFT"), "2012-06-21") == 10
    assert deepest_level_for_all(samples, ("AAPL",), "2012-06-21") == 50
    assert deepest_level_for_all(samples, ("MSFT",), "2012-06-22") == 50
    # A stock with no file that day leaves nothing in common. So do stocks with no level in common.
    assert deepest_level_for_all(samples, ("AAPL", "INTC"), "2012-06-21") is None
    assert deepest_level_for_all(samples, ("AAPL", "MSFT"), "2012-06-22") is None
    only_one_each = [s for s in samples if (s["ticker"], s["levels"]) in {("AAPL", 1), ("MSFT", 5)}]
    assert deepest_level_for_all(only_one_each, ("AAPL", "MSFT"), "2012-06-21") is None
    assert deepest_level_for_all(samples, (), "2012-06-21") is None


# --- times ------------------------------------------------------------------


def as_ns(*texts: str) -> list[int]:
    result: list[int] = time_ns_from_text(pd.Series(list(texts), dtype=str)).tolist()
    return result


def test_times_are_read_digit_by_digit() -> None:
    # 34,200 s = 09:30:00. The first row of LOBSTER's AAPL file is 34200.004241176.
    assert as_ns("34200.004241176") == [34_200_004_241_176]
    # Fewer than nine decimals: zeros are missing on the RIGHT. ".5" is half a second.
    assert as_ns("34200.5", "34200.05", "34200") == [34_200_500_000_000, 34_200_050_000_000, 34_200_000_000_000]
    # The last nanosecond before 16:00:00, and seven seconds after midnight, where the seconds are one digit.
    assert as_ns("57599.999999999", "7.000000001") == [57_599_999_999_999, 7_000_000_001]
    # The last nanosecond of the day.
    assert as_ns("86399.999999999") == [86_399_999_999_999]


def test_a_time_with_stray_digits_is_read_as_the_nearest_nanosecond() -> None:
    # Real times from LOBSTER's files: two from AMZN's and one from INTC's. The text is what a
    # computer prints for seconds + nanoseconds / 1e9 worked out in 64-bit floating point (binary fractions).
    # The result can land just above the whole nanosecond (...047004) or just below it (...094996).
    assert repr(36754 + 716797047 / 1e9) == "36754.716797047004"
    assert repr(43002 + 632812672 / 1e9) == "43002.632812672004"
    assert repr(48202 + 608842095 / 1e9) == "48202.608842094996"
    assert as_ns("36754.716797047004", "43002.632812672004", "48202.608842094996") == [
        36_754_716_797_047,
        43_002_632_812_672,
        48_202_608_842_095,
    ]
    # Stray digits just BELOW a whole nanosecond round up: ...788.996 is ...789.
    assert as_ns("100.123456788996") == [100_123_456_789]
    # Rounding up can carry into the next second: 99.99999999999 is 100 s to within 0.01 ns.
    assert as_ns("99.99999999999") == [100_000_000_000]
    # 0.05 ns away is still accepted (the limit), on either side.
    assert as_ns("5.00000000005", "5.00000000095") == [5_000_000_000, 5_000_000_001]
    # "Long" means more than nine decimals: a time written to the nanosecond has exactly nine.
    written = ["36754.716797047004", "34200.004241176", "34200.5", "34200", "100.123456788996", "5.0000000001"]
    assert count_long_times(pd.Series(written)) == 3


@pytest.mark.parametrize(
    "text",
    [
        "36754.7167970475",  # half a nanosecond beyond: not a slip of arithmetic
        "34200.0042411761",  # a tenth of a nanosecond beyond
        "5.00000000006",  # just outside the limit of 0.05 ns
        "5.00000000094",
        "abc",
        "-1.5",
        "1e5",
        "34200.",
        ".5",
        "34200,5",
        " 34200.5",
        "34200.5\n",  # a line end after the number
        "+34200.5",
        "34_200.5",
        "\u0663\u0664\u0662\u0660\u0660.\u0665",  # 34200.5 in Arabic-Indic digits
        "\uff13\uff14\uff12\uff10\uff10.\uff15",  # 34200.5 in full-width digits
        "",
        # not a time of day: a day has 86,400 seconds
        "86400",
        "86400.000000001",
        "99999.5",
        "123456.5",
        # 2**64 nanoseconds plus 34200.5 s: in 64-bit whole numbers this would wrap round to 09:30:00.5
        "18446778274.209551616",
        "9223372037",
        "99999999999999999999",
    ],
)
def test_anything_that_is_not_a_time_in_whole_nanoseconds_is_refused(text: str) -> None:
    with pytest.raises(ValueError, match="nanoseconds|decimal digits|time of day"):
        as_ns("34200.5", text)


def test_a_time_that_rounds_up_to_the_end_of_the_day_is_refused() -> None:
    # Both are within 0.05 ns of 86,400 s, which is midnight of the next day and not a time of day.
    for text in ("86399.9999999999999", "86399.99999999996"):
        with pytest.raises(ValueError, match=f"the time '{text}' is not a time of day"):
            as_ns("34200.5", text)
    # Rounding DOWN to the last nanosecond of the day is still a time of day.
    assert as_ns("86399.99999999900001") == [86_399_999_999_999]


def test_the_limit_of_a_twentieth_of_a_nanosecond_is_exact_for_long_numbers() -> None:
    # Exactly 0.05 ns above a whole nanosecond, written with 25 stray digits: at the limit, so accepted.
    assert as_ns("34200.000000000" + "05" + "0" * 23) == [34_200_000_000_000]
    # Exactly 0.05 ns below the next one.
    assert as_ns("34200.000000000" + "95" + "0" * 23) == [34_200_000_000_001]
    # One part in 10**24 of a nanosecond beyond the limit, on either side: refused.
    for beyond in ("34200.000000000" + "05" + "0" * 21 + "1", "34200.000000000" + "94" + "9" * 22):
        with pytest.raises(ValueError, match=f"the time '{beyond}' is not a whole number of nanoseconds"):
            as_ns("34200.5", beyond)


def test_a_time_written_absurdly_long_is_refused_by_its_text() -> None:
    # Forty characters is the most that is read: here "5." and 38 zeros.
    assert as_ns("5." + "0" * 38) == [5_000_000_000]
    with pytest.raises(ValueError, match=r"begins '5\.0{38}' is written with 41 characters.*nanoseconds"):
        as_ns("34200.5", "5." + "0" * 39)
    # A whole nanosecond followed by hundreds of zeros, and thousands of digits with no point at all.
    with pytest.raises(ValueError, match=r"begins '34200\.0{34}' is written with 415 characters"):
        as_ns("34200.5", "34200.000000000" + "0" * 400)
    with pytest.raises(ValueError, match=r"begins '3{40}' is written with 5,000 characters"):
        as_ns("34200.5", "3" * 5000)


# --- is this the zip file expected? -----------------------------------------


def test_describe_sample_lists_what_a_sound_file_holds(tiny_lobster: Path) -> None:
    described = describe_sample(make_zip(), "TEST")
    message_bytes = "\n".join(MESSAGE_LINES).encode() + b"\n"
    book_bytes = "\n".join(BOOK_LINES).encode() + b"\n"
    assert described == {
        "covers_from_ms": 34_200_000,  # 09:30:00 in milliseconds after midnight
        "covers_to_ms": 57_600_000,  # 16:00:00
        "members": [
            {"name": BOOK_NAME, "bytes": len(book_bytes), "sha256": hashlib.sha256(book_bytes).hexdigest()},
            {"name": MESSAGE_NAME, "bytes": len(message_bytes), "sha256": hashlib.sha256(message_bytes).hexdigest()},
            {"name": "LOBSTER_SampleFiles_ReadMe.txt", "bytes": 20, "sha256": hashlib.sha256(README).hexdigest()},
        ],
    }


def test_a_compressed_zip_file_is_read_like_one_that_is_not(tiny_lobster: Path) -> None:
    # LOBSTER's zip files are compressed. The ones these tests build are not, unless asked.
    packed = make_zip(compression=zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(io.BytesIO(packed)) as archive:
        assert {info.compress_type for info in archive.infolist()} == {zipfile.ZIP_DEFLATED}
    assert describe_sample(packed, "TEST") == describe_sample(make_zip(), "TEST")
    path = tiny_lobster / "sample.zip"
    path.write_bytes(packed)
    messages, book, _ = read_sample(path, "TEST")
    assert messages["size"].tolist() == [100, 300, 40]
    assert book["ask_size_1"].tolist() == [500, 300, 260]


def test_a_file_inside_is_fingerprinted_whole_when_it_is_read_in_pieces(
    tiny_lobster: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    in_one_piece = describe_sample(make_zip(), "TEST")
    # The files inside are read a piece at a time. With pieces of 16 bytes each table takes several.
    monkeypatch.setattr(lobster, "CHUNK_BYTES", 16)
    assert describe_sample(make_zip(), "TEST") == in_one_piece
    book_bytes = "\n".join(BOOK_LINES).encode() + b"\n"
    assert len(book_bytes) == 131
    assert in_one_piece["members"][0]["sha256"] == hashlib.sha256(book_bytes).hexdigest()


def test_a_file_whose_name_only_begins_like_a_table_is_not_taken_for_one(tiny_lobster: Path) -> None:
    spare = MESSAGE_NAME + ".bak"
    members = {
        BOOK_NAME: "\n".join(BOOK_LINES).encode() + b"\n",
        spare: b"an earlier copy of the table, not the table\n",
        MESSAGE_NAME: "\n".join(MESSAGE_LINES).encode() + b"\n",
    }
    described = describe_sample(make_zip(members), "TEST")
    assert [member["name"] for member in described["members"]] == [BOOK_NAME, spare, MESSAGE_NAME]
    path = tiny_lobster / "sample.zip"
    path.write_bytes(make_zip(members))
    messages, _, _ = read_sample(path, "TEST")
    assert messages["size"].tolist() == [100, 300, 40]  # read from the table itself
    # On its own, such a file does not stand in for the table.
    with pytest.raises(RuntimeError, match="should hold a message table and an order book table"):
        describe_sample(make_zip({spare: b"", BOOK_NAME: b""}), "TEST")


def test_a_page_in_place_of_a_zip_file_is_refused(tiny_lobster: Path) -> None:
    with pytest.raises(RuntimeError, match="did not send a zip file.*login"):
        describe_sample(b"<html><body>Please sign in to download</body></html>", "TEST")


def test_a_damaged_zip_file_is_refused(tiny_lobster: Path) -> None:
    sound = make_zip()
    # Change one character of the message table inside the file: its checksum no longer fits.
    position = sound.index(b"34200.5,1,11")
    damaged = sound[:position] + b"9" + sound[position + 1 :]
    with pytest.raises(RuntimeError, match="fails its checksum"):
        describe_sample(damaged, "TEST")


@pytest.mark.parametrize(
    ("members", "complaint"),
    [
        # tables for another stock, another day, another number of levels
        ({"OTHR_2012-06-21_34200000_57600000_message_2.csv": b"", BOOK_NAME: b""}, "is not a table for TEST"),
        ({"TEST_2012-06-22_34200000_57600000_message_2.csv": b"", BOOK_NAME: b""}, "is not a table for TEST"),
        ({"TEST_2012-06-21_34200000_57600000_message_5.csv": b"", BOOK_NAME: b""}, "is not a table for TEST"),
        # one table missing, or one too many
        ({MESSAGE_NAME: b""}, "should hold a message table and an order book table"),
        ({"LOBSTER_SampleFiles_ReadMe.txt": README}, "should hold a message table and an order book table"),
        (
            {MESSAGE_NAME: b"", "TEST_2012-06-21_34200000_37800000_message_2.csv": b"", BOOK_NAME: b""},
            "more than one message table",
        ),
        # the two tables are for different hours
        ({MESSAGE_NAME: b"", "TEST_2012-06-21_34200000_37800000_orderbook_2.csv": b""}, "cover different times"),
        # A number in a table's name that is not written plainly: such a file is not taken for a table.
        # The start in Arabic-Indic digits, the levels in full-width digits, and zeros in front of each number.
        (
            {"TEST_2012-06-21_\u0663\u0664_57600000_message_2.csv": b"", BOOK_NAME: b""},
            "should hold a message table and an order book table",
        ),
        (
            {"TEST_2012-06-21_34200000_57600000_message_\uff12.csv": b"", BOOK_NAME: b""},
            "should hold a message table and an order book table",
        ),
        (
            {"TEST_2012-06-21_034200000_57600000_message_2.csv": b"", BOOK_NAME: b""},
            "should hold a message table and an order book table",
        ),
        (
            {"TEST_2012-06-21_34200000_057600000_message_2.csv": b"", BOOK_NAME: b""},
            "should hold a message table and an order book table",
        ),
        (
            {"TEST_2012-06-21_34200000_57600000_message_002.csv": b"", BOOK_NAME: b""},
            "should hold a message table and an order book table",
        ),
        # the time the tables say they cover ends before it starts, or as it starts
        (
            {
                "TEST_2012-06-21_57600000_34200000_message_2.csv": b"",
                "TEST_2012-06-21_57600000_34200000_orderbook_2.csv": b"",
            },
            "from 57,600,000 ms to 34,200,000 ms after midnight: the end is not after the start",
        ),
        (
            {
                "TEST_2012-06-21_34200000_34200000_message_2.csv": b"",
                "TEST_2012-06-21_34200000_34200000_orderbook_2.csv": b"",
            },
            "the end is not after the start",
        ),
    ],
)
def test_a_zip_file_with_the_wrong_tables_is_refused(
    tiny_lobster: Path, members: dict[str, bytes], complaint: str
) -> None:
    with pytest.raises(RuntimeError, match=complaint):
        describe_sample(make_zip(members), "TEST")


def test_a_table_may_start_at_midnight(tiny_lobster: Path) -> None:
    # A start of 0 ms is a plain number. Only zeros in front of other digits are refused.
    members = {"TEST_2012-06-21_0_57600000_message_2.csv": b"", "TEST_2012-06-21_0_57600000_orderbook_2.csv": b""}
    described = describe_sample(make_zip(members), "TEST")
    assert (described["covers_from_ms"], described["covers_to_ms"]) == (0, 57_600_000)


def test_a_table_that_claims_to_be_enormous_is_refused(tiny_lobster: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # The order book table here is 131 bytes: lines of 44, 42 and 42 characters, each with a line end.
    monkeypatch.setattr(lobster, "MAX_MEMBER_BYTES", 130)
    with pytest.raises(RuntimeError, match="orderbook_2.csv claims to be 131 bytes: refused"):
        describe_sample(make_zip(), "TEST")
    monkeypatch.setattr(lobster, "MAX_MEMBER_BYTES", 131)  # exactly at the limit is allowed
    assert describe_sample(make_zip(), "TEST")["covers_from_ms"] == 34_200_000


def test_an_oversized_file_of_any_kind_is_refused_before_anything_is_unpacked(
    tiny_lobster: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unpack(archive: zipfile.ZipFile) -> None:
        raise AssertionError("the zip file was unpacked before the sizes inside it were looked at")

    monkeypatch.setattr(zipfile.ZipFile, "testzip", unpack)
    monkeypatch.setattr(lobster, "MAX_MEMBER_BYTES", 200)
    # The two tables are small (131 and 78 bytes). The file that is too large is the read-me.
    padded = make_zip(
        {
            BOOK_NAME: "\n".join(BOOK_LINES).encode() + b"\n",
            MESSAGE_NAME: "\n".join(MESSAGE_LINES).encode() + b"\n",
            "LOBSTER_SampleFiles_ReadMe.txt": b"x" * 500,
        }
    )
    with pytest.raises(RuntimeError, match="ReadMe.txt claims to be 500 bytes: refused"):
        describe_sample(padded, "TEST")


def test_the_size_that_counts_is_the_size_once_unpacked(tiny_lobster: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # 5,000 times the same letter packs down to a few bytes. What is refused is what it would unpack to.
    members = {
        BOOK_NAME: "\n".join(BOOK_LINES).encode() + b"\n",
        MESSAGE_NAME: "\n".join(MESSAGE_LINES).encode() + b"\n",
        "LOBSTER_SampleFiles_ReadMe.txt": b"x" * 5000,
    }
    packed = make_zip(members, compression=zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(io.BytesIO(packed)) as archive:
        read_me = archive.getinfo("LOBSTER_SampleFiles_ReadMe.txt")
        assert read_me.compress_type == zipfile.ZIP_DEFLATED
        assert (read_me.file_size, read_me.compress_size < 200) == (5000, True)
    monkeypatch.setattr(lobster, "MAX_MEMBER_BYTES", 200)
    with pytest.raises(RuntimeError, match="ReadMe.txt claims to be 5,000 bytes: refused"):
        describe_sample(packed, "TEST")
    monkeypatch.setattr(lobster, "MAX_MEMBER_BYTES", 5000)
    assert len(describe_sample(packed, "TEST")["members"]) == 3


def test_a_zip_file_cut_short_is_reported_as_one(tiny_lobster: Path) -> None:
    whole = make_zip()
    with pytest.raises(RuntimeError, match=r"begins like a zip file but cannot be read as one.*150 bytes received"):
        describe_sample(whole[:150], "TEST")


# --- reading the tables -----------------------------------------------------


def test_read_sample_gives_the_two_tables_as_whole_numbers(tiny_lobster: Path) -> None:
    path = tiny_lobster / "sample.zip"
    path.write_bytes(make_zip())
    messages, book, notes = read_sample(path, "TEST")

    # The six columns of LOBSTER's file, and the mark this project adds: every row counts (1).
    assert messages.columns.tolist() == ["time_ns", "event", "order_id", "size", "price", "direction", "printable"]
    assert messages.to_numpy().tolist() == [
        [34_200_500_000_000, 1, 11, 100, 100_000, 1, 1],
        [34_201_000_000_000, 1, 12, 300, 100_200, -1, 1],
        [34_201_250_000_000, 4, 12, 40, 100_200, -1, 1],
    ]
    assert book.columns.tolist() == [
        "ask_price_1", "ask_size_1", "bid_price_1", "bid_size_1",
        "ask_price_2", "ask_size_2", "bid_price_2", "bid_size_2",
    ]  # fmt: skip
    assert book.to_numpy().tolist() == [
        [100_300, 500, 100_000, 100, 9_999_999_999, 0, 99_900, 200],  # no second ask level yet
        [100_200, 300, 100_000, 100, 100_300, 500, 99_900, 200],
        [100_200, 260, 100_000, 100, 100_300, 500, 99_900, 200],
    ]
    assert {str(kind) for kind in [*messages.dtypes, *book.dtypes]} == {"int64"}
    assert notes == {"times_written_with_more_than_nine_decimals": 0}


def test_read_sample_counts_the_times_it_had_to_round(tiny_lobster: Path) -> None:
    lines = [MESSAGE_LINES[0], "34200.716797047004,1,12,300,100200,-1", MESSAGE_LINES[2]]
    path = tiny_lobster / "sample.zip"
    path.write_bytes(make_zip({MESSAGE_NAME: "\n".join(lines).encode(), BOOK_NAME: "\n".join(BOOK_LINES).encode()}))
    messages, _, notes = read_sample(path, "TEST")
    assert messages["time_ns"].tolist() == [34_200_500_000_000, 34_200_716_797_047, 34_201_250_000_000]
    assert notes == {"times_written_with_more_than_nine_decimals": 1}


@pytest.mark.parametrize(
    ("message_lines", "book_lines", "complaint"),
    [
        # a seventh field on every message line
        ([line + ",7" for line in MESSAGE_LINES], BOOK_LINES, "message table has 7 columns, not 6"),
        # an order book with one level too few for the settings
        (MESSAGE_LINES, ["100300,500,100000,100"] * 3, "order book table has 4 columns, not 8"),
        # one line fewer in one table than in the other
        (MESSAGE_LINES[:2], BOOK_LINES, "2 message lines but 3 order book lines"),
        # a size that is not a whole number
        (["34200.5,1,11,100.5,100000,1", *MESSAGE_LINES[1:]], BOOK_LINES, "invalid literal|could not convert|100.5"),
    ],
)
def test_read_sample_refuses_tables_of_the_wrong_shape(
    tiny_lobster: Path, message_lines: list[str], book_lines: list[str], complaint: str
) -> None:
    path = tiny_lobster / "sample.zip"
    path.write_bytes(
        make_zip({MESSAGE_NAME: "\n".join(message_lines).encode(), BOOK_NAME: "\n".join(book_lines).encode()})
    )
    with pytest.raises(ValueError, match=complaint):
        read_sample(path, "TEST")


BIG = 2**63  # one more than the largest whole number that fits in 64 bits


@pytest.mark.parametrize(
    ("message_text", "book_text", "complaint"),
    [
        # a table with nothing in it, or with line ends only
        ("", "\n".join(BOOK_LINES), f"TEST: {MESSAGE_NAME} is empty"),
        ("\n".join(MESSAGE_LINES), "\n\r\n", f"TEST: {BOOK_NAME} is empty"),
        # the last field of a message line is empty, then missing; then the first field of a line is empty
        (
            "\n".join(MESSAGE_LINES).replace("100000,1\n", "100000,\n"),
            "\n".join(BOOK_LINES),
            f"TEST: line 1 of {MESSAGE_NAME} has a missing or empty field: '34200.5,1,11,100,100000,'",
        ),
        (
            "\n".join([MESSAGE_LINES[0], "34201,1,12,300,100200", MESSAGE_LINES[2]]),
            "\n".join(BOOK_LINES),
            f"TEST: line 2 of {MESSAGE_NAME} has a missing or empty field: '34201,1,12,300,100200'",
        ),
        (
            "\n".join([MESSAGE_LINES[0], MESSAGE_LINES[1], ",4,12,40,100200,-1"]),
            "\n".join(BOOK_LINES),
            f"TEST: line 3 of {MESSAGE_NAME} has a missing or empty field: ',4,12,40,100200,-1'",
        ),
        # the same in the order book
        (
            "\n".join(MESSAGE_LINES),
            "\n".join(BOOK_LINES).replace("100200,300,", "100200,,"),
            f"TEST: line 2 of {BOOK_NAME} has a missing or empty field: '100200,,100000,100,100300,500,99900,200'",
        ),
        (
            "\n".join(MESSAGE_LINES),
            "\n".join([*BOOK_LINES[:2], "100200,260,100000,100,100300,500,99900"]),
            f"TEST: line 3 of {BOOK_NAME} has a missing or empty field: '100200,260,100000,100,100300,500,99900'",
        ),
        # one line with a field more than the first line has
        (
            "\n".join([MESSAGE_LINES[0], MESSAGE_LINES[1] + ",7", MESSAGE_LINES[2]]),
            "\n".join(BOOK_LINES),
            f"TEST: line 2 of {MESSAGE_NAME} has 7 fields and the first line has 6",
        ),
        # a number that does not fit in 64 bits: an order ID, a size in the book, and a number of 5,000 digits
        (
            "\n".join(MESSAGE_LINES).replace(",12,300,", f",{BIG},300,"),
            "\n".join(BOOK_LINES),
            f"TEST: line 2 of {MESSAGE_NAME} holds a number that does not fit in the table.*: '{BIG}'",
        ),
        (
            "\n".join(MESSAGE_LINES),
            "\n".join(BOOK_LINES).replace("100200,260,", f"100200,{2 * BIG},"),
            f"TEST: line 3 of {BOOK_NAME} holds a number that does not fit in the table.*: '{2 * BIG}'",
        ),
        (
            "\n".join(MESSAGE_LINES),
            "\n".join(BOOK_LINES).replace(",99900,200\n", f",{-BIG - 1},200\n"),
            f"TEST: line 1 of {BOOK_NAME} holds a number that does not fit in the table.*: '{-BIG - 1}'",
        ),
        (
            "\n".join(MESSAGE_LINES).replace(",11,", "," + "9" * 5000 + ","),
            "\n".join(BOOK_LINES),
            f"TEST: line 1 of {MESSAGE_NAME} holds a number that does not fit in the table.*: '9{{40}}'",
        ),
        # a field that is not a number at all, in each table
        (
            "\n".join(MESSAGE_LINES).replace(",11,100,", ",11,-,"),
            "\n".join(BOOK_LINES),
            f"TEST: the size column of {MESSAGE_NAME} cannot be read as whole numbers",
        ),
        (
            "\n".join(MESSAGE_LINES),
            "\n".join(BOOK_LINES).replace("100300,500,100000", "100300,-,100000"),
            f"TEST: {BOOK_NAME} cannot be read as a table",
        ),
    ],
)
def test_a_table_that_cannot_be_read_is_reported_with_the_stock_and_the_file(
    tiny_lobster: Path, message_text: str, book_text: str, complaint: str
) -> None:
    path = tiny_lobster / "sample.zip"
    path.write_bytes(make_zip({MESSAGE_NAME: message_text.encode(), BOOK_NAME: book_text.encode()}))
    with pytest.raises(ValueError, match=complaint) as caught:
        read_sample(path, "TEST")
    assert type(caught.value) is ValueError  # and not one of the kinds pandas raises


def test_the_largest_and_smallest_numbers_that_fit_are_read(tiny_lobster: Path) -> None:
    largest, smallest = 2**63 - 1, -(2**63)
    message_lines = [MESSAGE_LINES[0].replace(",11,", f",{largest},"), *MESSAGE_LINES[1:]]
    book_lines = [BOOK_LINES[0].replace(",99900,200", f",{smallest},200"), *BOOK_LINES[1:]]
    path = tiny_lobster / "sample.zip"
    path.write_bytes(
        make_zip({MESSAGE_NAME: "\n".join(message_lines).encode(), BOOK_NAME: "\n".join(book_lines).encode()})
    )
    messages, book, _ = read_sample(path, "TEST")
    assert messages["order_id"].tolist() == [largest, 12, 12]
    assert book["bid_price_2"].tolist() == [smallest, 99_900, 99_900]


@pytest.mark.parametrize(
    ("table", "plain", "odd"),
    [
        # In the order book: a size of 300 written in ways that are not plain digits.
        ("book", "100200,300,", "100200,300.0,"),
        ("book", "100200,300,", "100200,3e2,"),
        ("book", "100200,300,", "100200, 300,"),
        ("book", "100200,300,", "100200,+300,"),
        # In the message table: the same, and digits that are not 0 to 9.
        ("message", ",1,12,300,", ",1,12, 300,"),
        ("message", ",1,12,300,", ",1,12,+300,"),
        ("message", ",1,12,300,", ",1,12,3_00,"),
        ("message", ",1,12,300,", ",1,12,3e2,"),
        ("message", ",1,12,300,", ",1,12,\u0663\u0660\u0660,"),  # 300 in Arabic-Indic digits
        # A header line, or quotation marks round a number.
        ("message", "34200.5,1,11,", "time,type,id,size,price,direction\n34200.5,1,11,"),
        ("message", ",1,12,300,", ',1,12,"300",'),
    ],
)
def test_read_sample_refuses_numbers_that_are_not_written_plainly(
    tiny_lobster: Path, table: str, plain: str, odd: str
) -> None:
    message_text, book_text = "\n".join(MESSAGE_LINES), "\n".join(BOOK_LINES)
    assert plain in (book_text if table == "book" else message_text)
    if table == "book":
        book_text = book_text.replace(plain, odd)
    else:
        message_text = message_text.replace(plain, odd)
    path = tiny_lobster / "sample.zip"
    path.write_bytes(make_zip({MESSAGE_NAME: message_text.encode(), BOOK_NAME: book_text.encode()}))
    with pytest.raises(ValueError, match="holds characters that no plain number has"):
        read_sample(path, "TEST")


def test_read_sample_keeps_every_digit_of_a_large_number(tiny_lobster: Path) -> None:
    # 9,007,199,254,740,993 is 2**53 + 1: read as a floating-point number on the way, it would come out one too small.
    big = 2**53 + 1
    book_lines = [BOOK_LINES[0].replace("100300,500,", f"100300,{big},"), *BOOK_LINES[1:]]
    message_lines = [MESSAGE_LINES[0].replace(",11,", f",{big},"), *MESSAGE_LINES[1:]]
    path = tiny_lobster / "sample.zip"
    path.write_bytes(
        make_zip({MESSAGE_NAME: "\r\n".join(message_lines).encode(), BOOK_NAME: "\r\n".join(book_lines).encode()})
    )
    messages, book, _ = read_sample(path, "TEST")  # line ends of the Windows kind are read too
    assert book["ask_size_1"].tolist() == [big, 300, 260]
    assert messages["order_id"].tolist() == [big, 12, 12]


# --- downloading and recording ----------------------------------------------


def test_fetch_sample_downloads_once_and_records_the_file(tiny_lobster: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    content = make_zip()
    asked = serve(monkeypatch, content)

    path = fetch_sample("TEST")
    assert path == tiny_lobster / "raw" / "lobster" / "TEST" / "LOBSTER_SampleFile_TEST_2012-06-21_2.zip"
    assert path.read_bytes() == content
    assert [entry.name for entry in path.parent.iterdir()] == [path.name]  # nothing else left behind
    assert asked == ["https://php.lobsterdata.com/info/sample/LOBSTER_SampleFile_TEST_2012-06-21_2.zip"]

    entry = read_manifest(config.MANIFEST_PATH)["files"]["lobster/LOBSTER_SampleFile_TEST_2012-06-21_2.zip"]
    assert entry["source_url"] == asked[0]
    assert entry["source_page"] == "https://php.lobsterdata.com/info/DataSamples.php"
    assert entry["trade_date"] == "2012-06-21"
    assert entry["bytes"] == len(content)
    assert entry["sha256"] == hashlib.sha256(content).hexdigest()
    assert entry["md5"] == hashlib.md5(content).hexdigest()
    assert entry["server_last_modified"] == SERVER_DATE
    assert entry["downloaded_at_utc"].endswith("+00:00")  # a time in UTC
    assert (entry["covers_from_ms"], entry["covers_to_ms"]) == (34_200_000, 57_600_000)
    names_inside = [member["name"] for member in entry["members"]]
    assert names_inside == [BOOK_NAME, MESSAGE_NAME, "LOBSTER_SampleFiles_ReadMe.txt"]

    # The second time, the copy on disk is checked against the record and no request is made.
    assert fetch_sample("TEST") == path
    assert len(asked) == 1


def test_fetch_sample_refuses_a_file_that_changed_on_disk(tiny_lobster: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    serve(monkeypatch, make_zip())
    path = fetch_sample("TEST")
    path.write_bytes(path.read_bytes() + b"edited")
    with pytest.raises(RuntimeError, match="does not match the fingerprint recorded"):
        fetch_sample("TEST")


def test_fetch_sample_downloads_again_if_the_file_was_deleted(
    tiny_lobster: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    content = make_zip()
    asked = serve(monkeypatch, content)
    path = fetch_sample("TEST")
    recorded = config.MANIFEST_PATH.read_text()
    path.unlink()

    def write_record(*details: object) -> None:
        raise AssertionError("the record of the first download was written again")

    monkeypatch.setattr(lobster, "record_in_manifest", write_record)
    assert fetch_sample("TEST") == path
    assert path.read_bytes() == content
    assert len(asked) == 2
    assert config.MANIFEST_PATH.read_text() == recorded  # the record is still the first download's


def test_fetch_sample_refuses_a_download_that_is_not_the_file_recorded(
    tiny_lobster: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    serve(monkeypatch, make_zip())
    path = fetch_sample("TEST")
    path.unlink()
    # The server now sends a sound sample file with other contents.
    other = make_zip({MESSAGE_NAME: b"34200.5,1,11,100,100000,1\n", BOOK_NAME: b"100300,500,100000,100,0,0,0,0\n"})
    serve(monkeypatch, other)
    with pytest.raises(RuntimeError, match=rf"no longer the file recorded.*it is now {len(other):,} bytes"):
        fetch_sample("TEST")
    assert not path.exists()  # and the stranger is not kept


def test_fetch_sample_says_what_arrived_in_place_of_the_recorded_file(
    tiny_lobster: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    content = make_zip()
    serve(monkeypatch, content)
    path = fetch_sample("TEST")
    recorded = config.MANIFEST_PATH.read_text()
    path.unlink()
    # The samples have moved behind a sign-in page.
    serve(monkeypatch, b"<html>Please sign in</html>")
    with pytest.raises(RuntimeError, match="did not send a zip file.*login"):
        fetch_sample("TEST")
    # The connection drops half way through the file.
    serve(monkeypatch, content[: len(content) // 2])
    with pytest.raises(RuntimeError, match="begins like a zip file but cannot be read as one"):
        fetch_sample("TEST")
    assert list(path.parent.iterdir()) == []  # nothing was kept either time
    assert config.MANIFEST_PATH.read_text() == recorded


def test_a_download_cut_off_while_it_is_saved_leaves_nothing_under_the_final_name(
    tiny_lobster: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    content = make_zip()
    serve(monkeypatch, content)
    write_whole = Path.write_bytes

    def cut_off(self: Path, data: bytes) -> int:
        write_whole(self, data[: len(data) // 2])
        raise OSError("the disk is full")

    with monkeypatch.context() as patch:
        patch.setattr(Path, "write_bytes", cut_off)
        with pytest.raises(OSError, match="the disk is full"):
            fetch_sample("TEST")
    # Half a file must not sit under the name that later runs take on trust.
    assert not sample_path("TEST").exists()
    assert read_manifest(config.MANIFEST_PATH)["files"] == {}
    # The next run downloads the file again, whole, and records it.
    assert fetch_sample("TEST").read_bytes() == content
    assert [entry.name for entry in sample_path("TEST").parent.iterdir()] == [sample_filename("TEST")]
    assert list(read_manifest(config.MANIFEST_PATH)["files"]) == ["lobster/" + sample_filename("TEST")]


def test_fetch_sample_keeps_nothing_when_the_server_sends_a_page(
    tiny_lobster: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    serve(monkeypatch, b"<html>Please sign in</html>")
    with pytest.raises(RuntimeError, match="did not send a zip file"):
        fetch_sample("TEST")
    assert not sample_path("TEST").exists()
    assert read_manifest(config.MANIFEST_PATH)["files"] == {}


# --- the whole step ---------------------------------------------------------


class FakeResponse:
    """Stands in for an open HTTP response: usable in a `with` block, has read()."""

    def __init__(self, body: bytes) -> None:
        self.body = body

    def __enter__(self) -> FakeResponse:
        return self

    def __exit__(self, *details: object) -> None:
        return None

    def read(self) -> bytes:
        return self.body


def serve_pages(monkeypatch: pytest.MonkeyPatch, samples_page: str) -> None:
    pages = {
        config.LOBSTER_PAGE_URL: samples_page.encode(),
        config.LOBSTER_PRESENT_PAGE_URL: b"<html>an application with no links</html>",
    }
    monkeypatch.setattr(downloader, "_open", lambda url: FakeResponse(pages[url]))


LISTING = """
<a href="sample/LOBSTER_SampleFile_TEST_2012-06-21_1.zip">level 1</a>
<a href="sample/LOBSTER_SampleFile_TEST_2012-06-21_2.zip">level 2</a>
"""


def test_run_reads_saves_and_summarises_the_day(tiny_lobster: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    serve_pages(monkeypatch, LISTING)
    serve(monkeypatch, make_zip())

    summary = lobster.run()

    assert (summary["day"], summary["levels"], summary["deepest_level_listed_for_all_five"]) == ("2012-06-21", 2, 2)
    # What each page said: the first lists the two files, the present site's page lists none.
    listing = summary["pages"]["samples_page.html"]
    assert [sample["levels"] for sample in listing["sample_files_listed"]] == [1, 2]
    assert listing["source_url"] == "https://php.lobsterdata.com/info/DataSamples.php"
    assert listing["sha256"] == hashlib.sha256(LISTING.encode()).hexdigest()
    present = summary["pages"]["present_site_page.html"]
    assert present["source_url"] == "https://lobsterdata.com/info/DataSamples.php"
    assert (present["bytes"], present["sample_files_listed"]) == (41, [])
    # The stock: its file as recorded in the manifest, and what the tables hold.
    stock = summary["stocks"]["TEST"]
    recorded = read_manifest(config.MANIFEST_PATH)["files"]
    assert stock["file"] == recorded["lobster/LOBSTER_SampleFile_TEST_2012-06-21_2.zip"]
    assert stock["rows"] == 3
    assert (stock["first_time_ns"], stock["last_time_ns"]) == (34_200_500_000_000, 34_201_250_000_000)
    assert stock["events_by_type"] == {
        "new_order": 2, "partial_cancel": 0, "delete": 0, "execution": 1,
        "hidden_execution": 0, "cross": 0, "trading_action": 0,
    }  # fmt: skip
    assert stock["times_written_with_more_than_nine_decimals"] == 0

    # The tables are saved in the day's folder, and the summary is written to the results.
    messages, book = load_tables("2012-06-21", "TEST")
    assert messages["size"].tolist() == [100, 300, 40]
    assert book["ask_size_1"].tolist() == [500, 300, 260]
    assert json.loads((tiny_lobster / "results" / "lobster_files.json").read_text()) == summary
    # The two pages are kept next to the data, and all three downloads are in the manifest.
    assert sorted(path.name for path in (tiny_lobster / "raw" / "lobster" / "pages").iterdir()) == [
        "present_site_page.html",
        "samples_page.html",
    ]
    assert sorted(read_manifest(config.MANIFEST_PATH)["files"]) == [
        "lobster/LOBSTER_SampleFile_TEST_2012-06-21_2.zip",
        "lobster/present_site_page.html",
        "lobster/samples_page.html",
    ]


# A second stock, OTHR: a buy order for 700 shares at 20.00 joins at 09:30:00.25 and is deleted at 09:30:03.
OTHER_MEMBERS = {
    "OTHR_2012-06-21_34200000_57600000_orderbook_2.csv": (
        b"200500,900,200000,700,9999999999,0,-9999999999,0\n200500,900,-9999999999,0,9999999999,0,-9999999999,0\n"
    ),
    "OTHR_2012-06-21_34200000_57600000_message_2.csv": b"34200.25,1,21,700,200000,1\n34203,3,21,700,200000,1\n",
}


def test_run_reads_each_stock_from_its_own_file(tiny_lobster: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "TICKERS", ("TEST", "OTHR"))
    # The page lists OTHR before TEST. The stocks are still handled in the order of the settings.
    serve_pages(
        monkeypatch,
        "".join(
            f'<a href="sample/LOBSTER_SampleFile_{ticker}_2012-06-21_{levels}.zip">a file</a>\n'
            for ticker in ("OTHR", "TEST")
            for levels in (1, 2)
        ),
    )
    files = {sample_url("TEST"): make_zip(), sample_url("OTHR"): make_zip(OTHER_MEMBERS)}
    monkeypatch.setattr(lobster, "get", lambda url: (files[url], SERVER_DATE))

    summary = lobster.run()
    assert list(summary["stocks"]) == ["TEST", "OTHR"]
    assert summary["deepest_level_listed_for_all_five"] == 2
    for ticker in ("TEST", "OTHR"):
        recorded = summary["stocks"][ticker]["file"]
        assert recorded["source_url"] == sample_url(ticker)
        assert recorded["sha256"] == hashlib.sha256(files[sample_url(ticker)]).hexdigest()
    other = summary["stocks"]["OTHR"]
    assert (summary["stocks"]["TEST"]["rows"], other["rows"]) == (3, 2)
    assert (other["first_time_ns"], other["last_time_ns"]) == (34_200_250_000_000, 34_203_000_000_000)
    assert (other["events_by_type"]["new_order"], other["events_by_type"]["delete"]) == (1, 1)
    # Each stock's tables are saved under its own name.
    messages, book = load_tables("2012-06-21", "OTHR")
    assert messages["size"].tolist() == [700, 700]
    assert book["bid_size_1"].tolist() == [700, 0]
    assert load_tables("2012-06-21", "TEST")[0]["size"].tolist() == [100, 300, 40]


def test_the_deepest_level_is_the_one_listed_for_every_stock_and_not_for_the_first(
    tiny_lobster: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(config, "TICKERS", ("TEST", "OTHR"))
    # TEST, the first stock of the settings, is also listed at 5 levels. OTHR is not, so 2 is the deepest for both.
    listed = [("TEST", 1), ("TEST", 2), ("TEST", 5), ("OTHR", 1), ("OTHR", 2)]
    serve_pages(
        monkeypatch,
        "".join(
            f'<a href="sample/LOBSTER_SampleFile_{ticker}_2012-06-21_{levels}.zip">a file</a>\n'
            for ticker, levels in listed
        ),
    )
    files = {sample_url("TEST"): make_zip(), sample_url("OTHR"): make_zip(OTHER_MEMBERS)}
    monkeypatch.setattr(lobster, "get", lambda url: (files[url], SERVER_DATE))

    summary = lobster.run()
    assert summary["deepest_level_listed_for_all_five"] == 2
    assert list(summary["stocks"]) == ["TEST", "OTHR"]


def test_run_stops_if_the_page_does_not_list_the_file(tiny_lobster: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    serve_pages(monkeypatch, '<a href="sample/LOBSTER_SampleFile_TEST_2012-06-21_1.zip">level 1</a>')
    asked = serve(monkeypatch, make_zip())
    with pytest.raises(RuntimeError, match="does not list .*LOBSTER_SampleFile_TEST_2012-06-21_2.zip"):
        lobster.run()
    assert asked == []  # nothing was downloaded


def test_run_stops_if_a_deeper_level_is_offered_for_every_stock(
    tiny_lobster: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    deeper = LISTING + '<a href="sample/LOBSTER_SampleFile_TEST_2012-06-21_5.zip">level 5</a>'
    serve_pages(monkeypatch, deeper)
    serve(monkeypatch, make_zip())
    with pytest.raises(RuntimeError, match="deepest level the page offers .* is 5, but the settings ask for 2"):
        lobster.run()


def test_get_returns_the_contents_and_the_date_header(monkeypatch: pytest.MonkeyPatch) -> None:
    class Reply(FakeResponse):
        headers = {"Last-Modified": SERVER_DATE}

    monkeypatch.setattr(downloader, "_open", lambda url: Reply(b"the bytes of " + url.encode()))
    address = "https://example.invalid/file.zip"
    assert downloader.get(address) == (b"the bytes of https://example.invalid/file.zip", SERVER_DATE)

    class ReplyWithoutDate(FakeResponse):
        headers: dict[str, str] = {}

    monkeypatch.setattr(downloader, "_open", lambda url: ReplyWithoutDate(b"x"))
    assert downloader.get("https://example.invalid/file.zip") == (b"x", "")
