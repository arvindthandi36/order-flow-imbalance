"""End-to-end test of Part 0 on a miniature day, with no network."""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

import messages as make
from ofi import config, itch, prepare
from test_build import EXPECTED_BOOK, EXPECTED_MESSAGES, HAND_WORKED, P1001, t

OPENING_BELL = 34_200 * 10**9


def miniature_day() -> list[bytes]:
    """A day with two stocks. TEST replays the hand-worked sequence; OTHR is unwanted."""
    return [
        make.system_event(1, b"O"),
        make.directory(2, "OTHR", locate=7),
        make.directory(3, "TEST", locate=1),
        make.add(4, 900, b"B", 10, 50_000, ticker="OTHR", locate=7),
        make.system_event(OPENING_BELL, b"Q"),
        *HAND_WORKED,
        make.cross(t(13), 5_000, P1001, b"C"),
        make.delete(t(14), 900, locate=7),
        make.system_event(t(15), b"C"),
    ]


@pytest.fixture
def tiny_project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point the pipeline at a temporary folder holding a miniature gzip ITCH file."""
    raw = tmp_path / "raw" / "day.gz"
    raw.parent.mkdir()
    with gzip.open(raw, "wb") as out:
        out.write(b"".join(itch.frame(message) for message in miniature_day()) + itch.END_OF_SESSION)
    monkeypatch.setattr(config, "TICKERS", ("TEST",))
    monkeypatch.setattr(config, "BOOK_LEVELS", 2)
    monkeypatch.setattr(config, "INTERIM_DIR", tmp_path / "interim")
    monkeypatch.setattr(config, "PROCESSED_DIR", tmp_path / "processed")
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(config, "MANIFEST_PATH", tmp_path / "manifest.json")
    monkeypatch.setattr(prepare, "fetch_itch_file", lambda: raw)
    return tmp_path


def test_pipeline_rebuilds_the_hand_worked_book_from_a_gzip_file(tiny_project: Path) -> None:
    summary = prepare.run(workers=1)

    # The split kept TEST and the market-wide messages, and dropped OTHR.
    assert summary["file"]["total_messages"] == 20
    assert summary["file"]["locate_codes"] == {"TEST": 1}
    assert summary["file"]["kept_messages"] == {"market": 3, "TEST": 14}
    assert summary["file"]["ended_with_marker"] is True
    # TEST's five Add Order messages (orders 1 to 5; order 6 arrives by a Replace
    # message, which carries no ticker) are found both ways: by name and by locate code.
    assert summary["add_orders_cross_check"] == {"TEST": {"named_in_whole_file": 5, "in_stock_file": 5}}
    assert not (tiny_project / "interim" / "OTHR.itch").exists()
    assert summary["system_events"] == [
        {"code": "O", "time_ns": 1},
        {"code": "Q", "time_ns": OPENING_BELL},
        {"code": "C", "time_ns": t(15)},
    ]

    # The saved tables are the hand-worked tables plus the closing cross.
    message_path, book_path = prepare.table_paths("TEST")
    message_table = pd.read_parquet(message_path)
    book_table = pd.read_parquet(book_path)
    # (The message index is one higher here: the stock's stream now starts with
    # its Stock Directory message, which is message 0.)
    expected = [row[:6] + [row[6] + 1] + row[7:] for row in EXPECTED_MESSAGES]
    assert message_table.to_numpy().tolist()[:13] == expected
    assert book_table.to_numpy().tolist()[:13] == EXPECTED_BOOK
    assert len(message_table) == len(book_table) == 14

    stock = summary["stocks"]["TEST"]
    assert stock["itch_messages"] == 14  # directory + 12 hand-worked + cross
    assert stock["events_by_type"] == {
        "new_order": 6,
        "partial_cancel": 1,
        "delete": 2,
        "execution": 3,
        "hidden_execution": 1,
        "cross": 1,
        "trading_action": 0,
    }
    # The cross is reported with the best bid and ask on display at that moment.
    assert stock["crosses"] == [
        {"time_ns": t(13), "type": "C", "shares": 5_000, "price": P1001, "best_bid": 100_000, "best_ask": 100_300}
    ]
    assert stock["checks"]["executions_at_best_regular_hours"] == 2
    assert stock["checks"]["rows_differing_from_replayed_messages"] == 0
    assert stock["checks"]["shares_left_gap_bid"] == 0
    assert stock["checks"]["shares_left_gap_ask"] == 0
    assert summary["regular_hours"] == {"open_s": 34_200, "close_s": 57_600}

    # The summary on disk is what `run` returned.
    assert json.loads(prepare.results_path().read_text()) == summary


def test_pipeline_stops_if_an_order_was_filed_under_another_stock(
    tiny_project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # An Add Order that names TEST but carries OTHR's stock locate code would be
    # missing from TEST's file. The cross-check must notice.
    stray = make.add(t(20), 901, b"B", 10, 50_000, ticker="TEST", locate=7)
    raw = tiny_project / "raw" / "stray.gz"
    with gzip.open(raw, "wb") as out:
        out.write(b"".join(itch.frame(message) for message in [*miniature_day(), stray]))
    monkeypatch.setattr(prepare, "fetch_itch_file", lambda: raw)
    with pytest.raises(ValueError, match="6 Add Order messages name it .* holds 5"):
        prepare.run(workers=1)


def test_pipeline_stops_if_the_day_is_cut_short(tiny_project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Drop the last message (the "end of messages" System Event): the day is incomplete.
    raw = tiny_project / "raw" / "short.gz"
    with gzip.open(raw, "wb") as out:
        out.write(b"".join(itch.frame(message) for message in miniature_day()[:-1]))
    monkeypatch.setattr(prepare, "fetch_itch_file", lambda: raw)
    with pytest.raises(ValueError, match="incomplete"):
        prepare.run(workers=1)


def must_not_be_called() -> Path:
    raise AssertionError("the raw file should not be needed again")


def test_the_split_is_not_repeated_when_nothing_changed(
    tiny_project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = prepare.run(workers=1)
    monkeypatch.setattr(prepare, "fetch_itch_file", must_not_be_called)
    assert prepare.run(workers=1) == first


def test_the_tables_follow_the_settings_without_a_new_split(
    tiny_project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prepare.run(workers=1)
    _, book_path = prepare.table_paths("TEST")
    assert len(pd.read_parquet(book_path).columns) == 8  # 2 levels x 4 columns

    # More book levels: the tables are rebuilt, and the split is still valid.
    monkeypatch.setattr(config, "BOOK_LEVELS", 3)
    monkeypatch.setattr(prepare, "fetch_itch_file", must_not_be_called)
    summary = prepare.run(workers=1)
    assert len(pd.read_parquet(book_path).columns) == 12  # 3 levels x 4 columns
    assert summary["book_levels"] == 3


def test_the_checks_follow_the_session_hours_in_force(
    tiny_project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = prepare.run(workers=1)["stocks"]["TEST"]["checks"]
    assert (first["events_regular_hours"], first["executions_regular_hours"]) == (14, 2)

    # Move the opening bell to 10:00:07. Messages 7 to 12 and the cross are
    # now the regular session: 1 + 2 (the replace) + 1 + 1 + 1 + 1 + 1 = 8 events,
    # and only one of the two "E" executions (message 12).
    monkeypatch.setattr(config, "MARKET_OPEN_S", 36_007)
    monkeypatch.setattr(prepare, "fetch_itch_file", must_not_be_called)
    summary = prepare.run(workers=1)
    second = summary["stocks"]["TEST"]["checks"]
    assert (second["events_regular_hours"], second["executions_regular_hours"]) == (8, 1)
    assert summary["regular_hours"] == {"open_s": 36_007, "close_s": 57_600}


def count_calls(tiny_project: Path, monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Make the pipeline note every time it asks for the raw file."""
    calls: list[int] = []

    def fetch() -> Path:
        calls.append(1)
        return tiny_project / "raw" / "day.gz"

    monkeypatch.setattr(prepare, "fetch_itch_file", fetch)
    return calls


def test_a_change_to_the_code_that_reads_the_file_redoes_the_split(
    tiny_project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = count_calls(tiny_project, monkeypatch)
    first = prepare.run(workers=1)
    prepare.run(workers=1)
    assert len(calls) == 1  # the second run reused the split
    monkeypatch.setattr(prepare, "SPLIT_CODE_SHA256", "the checksum of edited code")
    assert prepare.run(workers=1) == first
    assert len(calls) == 2  # the raw file was read again


def test_a_split_that_was_interrupted_is_done_again(tiny_project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = count_calls(tiny_project, monkeypatch)
    first = prepare.run(workers=1)
    # The report is the last thing the split writes. Without it, the stock
    # files on disk cannot be trusted to be complete.
    prepare.split_report_path().unlink()
    assert prepare.run(workers=1) == first
    assert len(calls) == 2


@pytest.mark.parametrize("damaged", ['{"made_with": {"settings"', "[]", ""])
def test_a_damaged_split_report_is_treated_as_no_report(
    tiny_project: Path, monkeypatch: pytest.MonkeyPatch, damaged: str
) -> None:
    calls = count_calls(tiny_project, monkeypatch)
    first = prepare.run(workers=1)
    prepare.split_report_path().write_text(damaged)  # cut short, the wrong shape, or empty
    assert prepare.run(workers=1) == first  # no crash: the split was simply done again
    assert len(calls) == 2
    assert json.loads(prepare.split_report_path().read_text())["report"] == first["file"]


def test_force_redoes_the_split(tiny_project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = count_calls(tiny_project, monkeypatch)
    first = prepare.run(workers=1)
    assert prepare.run(force=True, workers=1) == first
    assert len(calls) == 2


def test_code_checksum_is_the_sha256_of_the_source_file() -> None:
    source = Path(str(itch.__file__)).read_bytes()
    assert prepare.code_checksum(itch) == hashlib.sha256(source).hexdigest()
    assert prepare.SPLIT_CODE_SHA256 == prepare.code_checksum(itch)


def test_separate_processes_use_the_settings_in_force(tiny_project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # With more than one worker each stock is handled by a new process, which
    # starts from the settings written in ofi/config.py (10 levels, the real
    # folders, a 09:30 open). It must use the ones in force here instead:
    # 2 levels, the temporary folders and an opening bell moved to 10:00:07.
    monkeypatch.setattr(config, "MARKET_OPEN_S", 36_007)
    summary = prepare.run(workers=2)
    _, book_path = prepare.table_paths("TEST")
    assert book_path.parent == tiny_project / "processed"
    assert len(pd.read_parquet(book_path).columns) == 8  # 2 levels x 4 columns
    checks = summary["stocks"]["TEST"]["checks"]
    assert (checks["events_regular_hours"], checks["executions_regular_hours"]) == (8, 1)
    assert "states_regular_hours_without_level_2" in checks
    assert summary == prepare.run(workers=1)  # one process or several: the same summary


def test_a_changed_ticker_list_redoes_the_split(tiny_project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    prepare.run(workers=1)
    monkeypatch.setattr(config, "TICKERS", ("TEST", "OTHR"))
    summary = prepare.run(workers=1)  # reads the raw file again: OTHR now has its own file
    assert summary["file"]["kept_messages"] == {"market": 3, "TEST": 14, "OTHR": 3}
    assert (tiny_project / "interim" / "OTHR.itch").exists()
