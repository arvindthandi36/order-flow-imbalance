"""End-to-end test of Part 0 on a miniature day, with no network."""

from __future__ import annotations

import gzip
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

import messages as make
from ofi import build, config, itch, prepare
from ofi.days import table_paths
from ofi.files import write_json
from test_build import EXPECTED_BOOK, EXPECTED_MESSAGES, HAND_WORKED, P1000, P1001, P1002, P1003, t

OPENING_BELL = 34_200 * 10**9
SOURCE_RECORD = {"source_url": "https://example.invalid/day.gz", "bytes": 1_234, "sha256": "0f" * 32}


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
    # What the download stage would have recorded about the day's file.
    write_json(tmp_path / "manifest.json", {"files": {config.ITCH_FILENAME: SOURCE_RECORD}})
    return tmp_path


def test_pipeline_rebuilds_the_hand_worked_book_from_a_gzip_file(tiny_project: Path) -> None:
    summary = prepare.run(workers=1)

    # The summary says where the day's file came from, as the manifest records it,
    # and which settings the split was made with.
    assert summary["source"] == SOURCE_RECORD
    assert summary["file"]["settings"] == {"file": config.ITCH_FILENAME, "tickers": ["TEST"]}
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
    message_path, book_path = table_paths(config.ITCH_DAY, "TEST")
    message_table = pd.read_parquet(message_path)
    book_table = pd.read_parquet(book_path)
    # (The message index is one higher here: the stock's stream now starts with
    # its Stock Directory message, which is message 0.)
    expected = [row[:7] + [row[7] + 1] + row[8:] for row in EXPECTED_MESSAGES]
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
    # The miniature day has no auction-imbalance messages.
    assert stock["auction_imbalance_messages"] == {}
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
    _, book_path = table_paths(config.ITCH_DAY, "TEST")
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

    # Now move the closing bell to 10:00:10 as well. The session is messages
    # 7, 8 and 9: 1 + 2 + 1 = 4 events and no execution. Message 10, the
    # execution "with price", falls exactly on the close and so outside.
    monkeypatch.setattr(config, "MARKET_CLOSE_S", 36_010)
    summary = prepare.run(workers=1)
    third = summary["stocks"]["TEST"]["checks"]
    assert (third["events_regular_hours"], third["executions_regular_hours"]) == (4, 0)
    assert third["executions_with_price_regular_hours"] == 0
    assert third["executions_with_price_outside_regular_hours"] == 1
    assert summary["regular_hours"] == {"open_s": 36_007, "close_s": 36_010}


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


def test_the_split_report_records_what_the_split_was_made_from_and_what_it_wrote(tiny_project: Path) -> None:
    prepare.run(workers=1)
    report = json.loads(prepare.split_report_path().read_text())
    assert report["made_with"] == {
        "settings": {"file": config.ITCH_FILENAME, "tickers": ["TEST"]},
        "source_sha256": SOURCE_RECORD["sha256"],  # the day's file, as the manifest records it
        "code_sha256": prepare.SPLIT_CODE_SHA256,
    }
    # Each file the split wrote, with its size and fingerprint.
    assert list(report["files"]) == ["market.itch", "TEST.itch"]
    for name, recorded in report["files"].items():
        content = (tiny_project / "interim" / name).read_bytes()
        assert recorded == {"bytes": len(content), "sha256": hashlib.sha256(content).hexdigest()}


@pytest.mark.parametrize("name", ["TEST.itch", "market.itch"])
def test_a_split_file_that_changed_on_disk_is_made_again(
    tiny_project: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], name: str
) -> None:
    calls = count_calls(tiny_project, monkeypatch)
    first = prepare.run(workers=1)
    path = tiny_project / "interim" / name
    whole = path.read_bytes()
    # One byte of the file changes: same length, other contents.
    path.write_bytes(whole[:-1] + bytes([whole[-1] ^ 1]))
    capsys.readouterr()
    assert prepare.run(workers=1) == first  # not the numbers of the damaged file
    assert len(calls) == 2  # the day's file was read again
    assert path.read_bytes() == whole
    assert "a file of the earlier split is not as it was written" in capsys.readouterr().out
    # Nothing changed since: the next run reuses the split.
    assert prepare.run(workers=1) == first
    assert len(calls) == 2


def test_the_split_report_carries_a_fingerprint_of_its_numbers(tiny_project: Path) -> None:
    summary = prepare.run(workers=1)
    saved = json.loads(prepare.split_report_path().read_text())
    # The fingerprint is the SHA-256 of the numbers as JSON with sorted names and no spaces.
    text = json.dumps(saved["report"], sort_keys=True, separators=(",", ":"))
    assert saved["report_sha256"] == hashlib.sha256(text.encode()).hexdigest()
    assert saved["report_sha256"] == prepare.report_fingerprint(summary["file"])
    # The order in which the numbers are written does not matter, their values do.
    assert prepare.report_fingerprint({"a": 1, "b": [2, 3]}) == prepare.report_fingerprint({"b": [2, 3], "a": 1})
    assert prepare.report_fingerprint({"a": 1, "b": [2, 3]}) != prepare.report_fingerprint({"a": 1, "b": [3, 2]})


@pytest.mark.parametrize(
    ("name", "value"),
    [("total_messages", 999), ("ended_with_marker", False), ("kept_messages", {"market": 3, "TEST": 15})],
)
def test_split_numbers_that_were_changed_by_hand_are_not_reused(
    tiny_project: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    name: str,
    value: Any,
) -> None:
    calls = count_calls(tiny_project, monkeypatch)
    first = prepare.run(workers=1)
    saved = json.loads(prepare.split_report_path().read_text())
    assert saved["report"][name] != value
    saved["report"][name] = value  # the record of what the split was made from and wrote is untouched
    write_json(prepare.split_report_path(), saved)
    capsys.readouterr()
    assert prepare.run(workers=1) == first  # the numbers come from the day's file, not from the edit
    assert len(calls) == 2
    assert "the numbers of the earlier split are not as they were written" in capsys.readouterr().out
    assert json.loads(prepare.results_path().read_text())["file"][name] == first["file"][name]
    # Nothing changed since: the next run reuses the split.
    assert prepare.run(workers=1) == first
    assert len(calls) == 2


@pytest.mark.parametrize("change", ["no report", "null", "a list", "text", "no fingerprint"])
def test_a_split_report_of_the_wrong_shape_is_treated_as_no_report(
    tiny_project: Path, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    calls = count_calls(tiny_project, monkeypatch)
    first = prepare.run(workers=1)
    saved = json.loads(prepare.split_report_path().read_text())
    # What the split was made from and what it wrote stay as recorded.
    if change == "no report":
        del saved["report"]
    elif change == "no fingerprint":
        del saved["report_sha256"]
    else:
        saved["report"] = {"null": None, "a list": [1, 2], "text": "twenty messages"}[change]
    write_json(prepare.split_report_path(), saved)
    assert prepare.run(workers=1) == first  # no crash: the split was simply done again
    assert len(calls) == 2
    assert json.loads(prepare.split_report_path().read_text())["report"] == first["file"]


@pytest.mark.parametrize("part", ["made_with", "files"])
@pytest.mark.parametrize("wrong", [None, [], "text", {}])
def test_a_split_report_with_a_wrong_record_of_its_making_is_treated_as_no_report(
    tiny_project: Path, monkeypatch: pytest.MonkeyPatch, part: str, wrong: Any
) -> None:
    calls = count_calls(tiny_project, monkeypatch)
    first = prepare.run(workers=1)
    saved = json.loads(prepare.split_report_path().read_text())
    saved[part] = wrong
    write_json(prepare.split_report_path(), saved)
    assert prepare.run(workers=1) == first
    assert len(calls) == 2


@pytest.mark.parametrize(
    "manifest",
    [
        "{}",
        "[]",
        "null",
        '"text"',
        '{"files": null}',
        '{"files": []}',
        '{"files": "text"}',
    ],
)
def test_a_manifest_of_the_wrong_shape_stops_the_run_and_is_named(tiny_project: Path, manifest: str) -> None:
    path = tiny_project / "manifest.json"
    path.write_text(manifest)
    with pytest.raises(ValueError, match="does not have the shape of a manifest") as stopped:
        prepare.run(workers=1)
    assert str(path) in str(stopped.value)


@pytest.mark.parametrize("entry", ['"text"', "[]", "7", "{}", '{"sha256": null}', '{"sha256": 7}'])
def test_a_manifest_entry_of_the_wrong_shape_stops_the_run_and_is_named(
    tiny_project: Path, monkeypatch: pytest.MonkeyPatch, entry: str
) -> None:
    calls = count_calls(tiny_project, monkeypatch)
    prepare.run(workers=1)
    path = tiny_project / "manifest.json"
    path.write_text('{"files": {"%s": %s}}' % (config.ITCH_FILENAME, entry))
    # The same error whether a split is there to reuse, there is none, or a new one is asked for.
    for force in (False, False, True):
        with pytest.raises(ValueError, match='should hold the fingerprint of that file as "sha256"') as stopped:
            prepare.run(force=force, workers=1)
        assert str(path) in str(stopped.value) and config.ITCH_FILENAME in str(stopped.value)
        prepare.split_report_path().unlink(missing_ok=True)
    assert len(calls) == 1  # the day's file was not read for a split that could not be recorded


def test_a_manifest_with_other_entries_only_has_no_record_of_the_days_file(tiny_project: Path) -> None:
    write_json(tiny_project / "manifest.json", {"files": {"calendar/fed.html": {"bytes": 3}}})
    assert prepare.source_record() is None
    write_json(tiny_project / "manifest.json", {"files": {config.ITCH_FILENAME: SOURCE_RECORD}})
    assert prepare.source_record() == SOURCE_RECORD


def test_the_first_run_records_the_days_file_as_the_download_left_it(
    tiny_project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # On a first run there is no manifest yet: the download writes it.
    manifest = tiny_project / "manifest.json"
    manifest.unlink()
    calls: list[int] = []

    def download_and_record() -> Path:
        calls.append(1)
        write_json(manifest, {"files": {config.ITCH_FILENAME: SOURCE_RECORD}})
        return tiny_project / "raw" / "day.gz"

    monkeypatch.setattr(prepare, "fetch_itch_file", download_and_record)
    first = prepare.run(workers=1)
    # The split report holds the fingerprint that the download recorded, not "nothing recorded".
    saved = json.loads(prepare.split_report_path().read_text())
    assert saved["made_with"]["source_sha256"] == SOURCE_RECORD["sha256"]
    assert first["source"] == SOURCE_RECORD
    # So the second run finds the split made from the recorded file and does not split again.
    assert prepare.run(workers=1) == first
    assert len(calls) == 1


def test_another_copy_of_the_days_file_redoes_the_split(tiny_project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = count_calls(tiny_project, monkeypatch)
    prepare.run(workers=1)
    # The manifest now records a file of the same name with another fingerprint.
    other_copy = {**SOURCE_RECORD, "sha256": "1e" * 32}
    write_json(tiny_project / "manifest.json", {"files": {config.ITCH_FILENAME: other_copy}})
    prepare.run(workers=1)
    assert len(calls) == 2
    assert json.loads(prepare.split_report_path().read_text())["made_with"]["source_sha256"] == "1e" * 32


def test_a_split_report_from_before_fingerprints_were_recorded_is_not_trusted(
    tiny_project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = count_calls(tiny_project, monkeypatch)
    first = prepare.run(workers=1)
    report = json.loads(prepare.split_report_path().read_text())
    del report["files"]
    write_json(prepare.split_report_path(), report)
    assert prepare.run(workers=1) == first
    assert len(calls) == 2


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
    # folders, a session from 09:30 to 16:00). It must use the ones in force
    # here instead: 2 levels, the temporary folders, and a session moved to
    # 10:00:07 - 10:00:10, which holds messages 7, 8 and 9 (4 events).
    monkeypatch.setattr(config, "MARKET_OPEN_S", 36_007)
    monkeypatch.setattr(config, "MARKET_CLOSE_S", 36_010)
    summary = prepare.run(workers=2)
    _, book_path = table_paths(config.ITCH_DAY, "TEST")
    assert book_path.parent == tiny_project / "processed" / "2019-03-27"  # the day's own folder
    assert len(pd.read_parquet(book_path).columns) == 8  # 2 levels x 4 columns
    checks = summary["stocks"]["TEST"]["checks"]
    assert (checks["events_regular_hours"], checks["executions_regular_hours"]) == (4, 0)
    assert "states_regular_hours_without_level_2" in checks
    assert summary == prepare.run(workers=1)  # one process or several: the same summary


def test_a_changed_ticker_list_redoes_the_split(tiny_project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    prepare.run(workers=1)
    monkeypatch.setattr(config, "TICKERS", ("TEST", "OTHR"))
    summary = prepare.run(workers=1)  # reads the raw file again: OTHR now has its own file
    assert summary["file"]["kept_messages"] == {"market": 3, "TEST": 14, "OTHR": 3}
    assert (tiny_project / "interim" / "OTHR.itch").exists()


def test_a_removed_ticker_redoes_the_split(tiny_project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # With one stock fewer, every file the split needs is already on disk, so
    # only the recorded settings can tell that the earlier split was for another list.
    monkeypatch.setattr(config, "TICKERS", ("TEST", "OTHR"))
    calls = count_calls(tiny_project, monkeypatch)
    assert prepare.run(workers=1)["file"]["kept_messages"] == {"market": 3, "TEST": 14, "OTHR": 3}
    monkeypatch.setattr(config, "TICKERS", ("TEST",))
    summary = prepare.run(workers=1)
    assert len(calls) == 2
    assert summary["file"]["kept_messages"] == {"market": 3, "TEST": 14}
    assert summary["file"]["settings"]["tickers"] == ["TEST"]


def test_another_day_file_redoes_the_split(tiny_project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert prepare.run(workers=1)["file"]["total_messages"] == 20

    # Another day: the same messages and one more order for TEST before the end.
    day = miniature_day()
    longer_day = [*day[:-1], make.add(t(14), 7, b"S", 10, P1003), day[-1]]
    other_day = tiny_project / "raw" / "other_day.gz"
    with gzip.open(other_day, "wb") as out:
        out.write(b"".join(itch.frame(message) for message in longer_day))
    monkeypatch.setattr(config, "ITCH_FILENAME", "other_day.gz")
    monkeypatch.setattr(prepare, "fetch_itch_file", lambda: other_day)

    summary = prepare.run(workers=1)
    assert summary["file"]["total_messages"] == 21  # the new file was read: nothing was reused
    assert summary["file"]["settings"] == {"file": "other_day.gz", "tickers": ["TEST"]}
    assert summary["stocks"]["TEST"]["itch_messages"] == 15
    assert summary["source"] is None  # the manifest holds no record of a file by this name


def test_events_by_type_gives_each_event_code_its_name() -> None:
    # A different number of rows for each event type, so that no two names can
    # change places unnoticed: one new order, two partial cancellations, and so on.
    how_many = {
        build.NEW_ORDER: 1,
        build.PARTIAL_CANCEL: 2,
        build.DELETE: 3,
        build.EXECUTION: 4,
        build.HIDDEN_EXECUTION: 5,
        build.CROSS: 6,
        build.TRADING_ACTION: 7,
    }
    table = pd.DataFrame({"event": [code for code, count in how_many.items() for _ in range(count)]})
    assert prepare.events_by_type(table) == {
        "new_order": 1,
        "partial_cancel": 2,
        "delete": 3,
        "execution": 4,
        "hidden_execution": 5,
        "cross": 6,
        "trading_action": 7,
    }


def test_crosses_with_quotes_reads_the_book_at_the_moment_of_each_cross() -> None:
    builder = build.BookBuilder("TEST", 1)
    for message in [
        make.add(t(1), 1, b"B", 100, P1000),
        make.add(t(2), 2, b"S", 100, P1003),
        make.cross(t(3), 5_000, P1001, b"O"),  # opening cross: best bid 10.00, best ask 10.03
        make.add(t(4), 3, b"B", 100, P1001),
        make.add(t(5), 4, b"S", 100, P1002),
        make.cross(t(6), 7_000, P1002, b"C"),  # closing cross: best bid 10.01, best ask 10.02
        make.delete(t(7), 3),  # afterwards the best bid falls back to 10.00
    ]:
        builder.apply(message)
    message_table, book_table = builder.tables()
    crosses = builder.report()["crosses"]

    assert prepare.crosses_with_quotes(crosses, message_table, book_table) == [
        {"time_ns": t(3), "type": "O", "shares": 5_000, "price": P1001, "best_bid": P1000, "best_ask": P1003},
        {"time_ns": t(6), "type": "C", "shares": 7_000, "price": P1002, "best_bid": P1001, "best_ask": P1002},
    ]
    with pytest.raises(ValueError, match="do not line up"):
        prepare.crosses_with_quotes(crosses[:1], message_table, book_table)


def test_main_passes_the_force_flag_on_and_prints_a_line_for_each_stock(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    forced: list[bool] = []

    def fake_run(force: bool = False, workers: int | None = None) -> dict[str, Any]:
        forced.append(force)
        checks = {
            "executions_at_best_regular_hours": 3,
            "executions_regular_hours": 5,
            "rows_differing_from_replayed_messages": 7,
        }
        stock = {
            "itch_messages": 1_234,
            "events": 1_300,
            "messages_that_did_not_fit_the_book": {"BadShares": 1, "UnknownOrder": 2},
            "checks": checks,
        }
        return {"stocks": {"TEST": stock}}

    monkeypatch.setattr(prepare, "run", fake_run)
    monkeypatch.setattr(sys, "argv", ["ofi.prepare"])
    prepare.main()
    monkeypatch.setattr(sys, "argv", ["ofi.prepare", "--force"])
    prepare.main()

    assert forced == [False, True]
    assert capsys.readouterr().out.splitlines()[0] == (
        "TEST: 1,234 messages -> 1,300 events; executions at the best price in regular hours: 3 of 5; "
        "book rows that differ from a replay of the messages: 7; did not fit the book: 3"
    )
