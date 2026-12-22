"""End-to-end test of Part 0 on a miniature day, with no network."""

from __future__ import annotations

import gzip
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
    message_path, book_path, _ = prepare.table_paths("TEST")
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
    assert stock["checks"]["share_conservation_gap_bid"] == 0
    assert stock["checks"]["share_conservation_gap_ask"] == 0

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


def test_finished_stages_are_not_repeated(tiny_project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    first = prepare.run(workers=1)
    monkeypatch.setattr(prepare, "fetch_itch_file", must_not_be_called)
    assert prepare.run(workers=1) == first


def test_a_changed_setting_redoes_the_stage_that_depends_on_it(
    tiny_project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prepare.run(workers=1)
    _, book_path, _ = prepare.table_paths("TEST")
    assert len(pd.read_parquet(book_path).columns) == 8  # 2 levels x 4 columns

    # More book levels: the tables must be rebuilt, but the split is still valid.
    monkeypatch.setattr(config, "BOOK_LEVELS", 3)
    monkeypatch.setattr(prepare, "fetch_itch_file", must_not_be_called)
    summary = prepare.run(workers=1)
    assert len(pd.read_parquet(book_path).columns) == 12  # 3 levels x 4 columns
    assert summary["book_levels"] == 3
    assert summary["stocks"]["TEST"]["settings"] == {"file": config.ITCH_FILENAME, "tickers": ["TEST"], "book_levels": 3}


def test_a_changed_ticker_list_redoes_the_split(tiny_project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    prepare.run(workers=1)
    monkeypatch.setattr(config, "TICKERS", ("TEST", "OTHR"))
    summary = prepare.run(workers=1)  # reads the raw file again: OTHR now has its own file
    assert summary["file"]["kept_messages"] == {"market": 3, "TEST": 14, "OTHR": 3}
    assert (tiny_project / "interim" / "OTHR.itch").exists()
