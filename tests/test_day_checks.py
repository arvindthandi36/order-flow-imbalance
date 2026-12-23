"""Tests for the step that puts both days through the same checks.

Each "day" here is the hand-written table of test_row_checks, with its rows
30 seconds apart from 10:00:00, and the session is shrunk to fit: regular
hours are [10:00:00, 10:08:00) and two minutes are left out at each end.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ofi import config, day_checks
from ofi.days import save_tables
from ofi.book import EMPTY_ASK_PRICE as NA
from ofi.book import EMPTY_BID_PRICE as NB
from test_row_checks import BUY, EXECUTION, SOUND, tables

HALF_MINUTE = 30 * 10**9


def spaced(rows: list[tuple[tuple[int, int, int, int], tuple[int, ...]]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The two tables for hand-written rows, 30 seconds apart from 10:00:00."""
    messages, book = tables(rows)
    messages["time_ns"] = 36_000 * 10**9 + HALF_MINUTE * np.arange(len(rows))
    return messages, book


@pytest.fixture
def two_days(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Two days of one stock, TEST, in temporary folders, with a session eight minutes long."""
    monkeypatch.setattr(config, "TICKERS", ("TEST",))
    monkeypatch.setattr(config, "PROCESSED_DIR", tmp_path / "processed")
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(config, "MARKET_OPEN_S", 36_000)  # 10:00:00
    monkeypatch.setattr(config, "MARKET_CLOSE_S", 36_480)  # 10:08:00
    monkeypatch.setattr(config, "SESSION_TRIM_MINUTES", 2)
    # The first day begins with the day's first order. The second begins with orders already resting.
    save_tables(*spaced(SOUND), "2019-03-27", "TEST")
    save_tables(*spaced(SOUND[3:]), "2012-06-21", "TEST")
    return tmp_path


def test_both_days_are_checked_over_both_stretches(two_days: Path) -> None:
    summary = day_checks.run(workers=1)

    assert summary["stretches"] == {
        "regular_hours": ["10:00:00.000000000", "10:08:00.000000000"],
        "analysis_window": ["10:02:00.000000000", "10:06:00.000000000"],
    }
    assert list(summary["days"]) == ["2019-03-27", "2012-06-21"]

    first = summary["days"]["2019-03-27"]
    assert first["description"] == "order books rebuilt in this repository from Nasdaq's TotalView-ITCH file"
    assert summary["days"]["2012-06-21"]["description"] == (
        "order books rebuilt by LOBSTER, read from its free sample files"
    )
    assert (first["book_known_to_start_empty"], first["levels"]) == (True, 2)
    stock = first["stocks"]["TEST"]
    assert (stock["rows_in_table"], stock["first_time"], stock["last_time"]) == (
        17,
        "10:00:00.000000000",
        "10:08:00.000000000",
    )
    # Regular hours hold rows 0 to 15: row 16 is stamped 10:08:00 exactly, which is outside.
    assert stock["regular_hours"]["events_by_type"] == {
        "new_order": 8, "partial_cancel": 1, "delete": 4, "execution": 1,
        "hidden_execution": 1, "cross": 0, "trading_action": 1,
    }  # fmt: skip
    assert stock["regular_hours"]["checks"] == {
        "rows": 16,
        "times_out_of_order_in_whole_table": 0,
        "executions": 1,
        "executions_at_best": 1,
        "executions_with_no_row_before": 0,
        "executions_marked_not_printable": 0,
        "executions_straight_after_one_on_the_other_side": 0,
        "rows_crossed": 0,
        "rows_locked": 0,
        "rows_without_bid": 2,  # rows 14 and 15
        "rows_without_ask": 1,  # row 0
        "rows_with_levels_out_of_order": 0,
        "rows_with_bad_sizes": 0,
        "rows_without_level_2": 11,  # all but rows 8 to 12
        "rows_with_best_quote_off_the_tick": 0,
        "rows_not_explained_by_their_event": 0,
        "order_events_that_change_no_visible_level": 2,  # rows 4 and 9: orders that join out of sight
    }
    # The analysis window [10:02:00, 10:06:00) holds rows 4 to 11.
    assert stock["analysis_window"]["events_by_type"] == {
        "new_order": 4, "partial_cancel": 1, "delete": 1, "execution": 1,
        "hidden_execution": 1, "cross": 0, "trading_action": 0,
    }  # fmt: skip
    inner = stock["analysis_window"]["checks"]
    assert (inner["rows"], inner["executions"], inner["executions_at_best"]) == (8, 1, 1)
    assert (inner["rows_without_bid"], inner["rows_without_ask"], inner["rows_without_level_2"]) == (0, 0, 4)

    # The second day is the same table without its first three rows, so its rows are rows 3 to 16.
    second = summary["days"]["2012-06-21"]
    assert (second["book_known_to_start_empty"], second["levels"]) == (False, 2)
    stock = second["stocks"]["TEST"]
    assert (stock["rows_in_table"], stock["last_time"]) == (14, "10:06:30.000000000")
    assert stock["regular_hours"]["events_by_type"] == {
        "new_order": 5, "partial_cancel": 1, "delete": 4, "execution": 1,
        "hidden_execution": 1, "cross": 1, "trading_action": 1,
    }  # fmt: skip
    outer = stock["regular_hours"]["checks"]
    assert (outer["rows"], outer["executions"], outer["executions_at_best"]) == (14, 1, 1)
    assert (outer["rows_without_bid"], outer["rows_without_ask"], outer["rows_without_level_2"]) == (3, 0, 9)
    # Its first row does not follow from an empty book, but the book is not claimed to start
    # empty on this day, so the row is not held against it.
    assert outer["rows_not_explained_by_their_event"] == 0
    inner = stock["analysis_window"]["checks"]
    assert (inner["rows"], inner["executions"], inner["rows_without_bid"], inner["rows_without_level_2"]) == (
        8,
        0,
        1,
        3,
    )

    # With one stock, the totals over all stocks are that stock's counts.
    for day in summary["days"].values():
        for stretch in ("regular_hours", "analysis_window"):
            assert day["all_stocks"][stretch] == day["stocks"]["TEST"][stretch]
    # The summary is written where the report will read it.
    assert json.loads((two_days / "results" / "day_checks.json").read_text()) == summary


def test_a_day_that_claims_to_start_empty_has_its_first_row_checked(two_days: Path) -> None:
    # Give the FIRST day the table that begins with orders already resting.
    save_tables(*spaced(SOUND[3:]), "2019-03-27", "TEST")
    checks = day_checks.run(workers=1)["days"]["2019-03-27"]["stocks"]["TEST"]
    assert checks["regular_hours"]["checks"]["rows_not_explained_by_their_event"] == 1  # the first row
    assert checks["analysis_window"]["checks"]["rows_not_explained_by_their_event"] == 0


def test_counts_are_added_up_over_the_stocks(two_days: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "TICKERS", ("TEST", "OTHR"))
    for day, rows in (("2019-03-27", SOUND), ("2012-06-21", SOUND[3:])):
        messages, book = spaced(rows)
        book.loc[3, "ask_size_1"] += 1  # a wrong number in one row: that row and the next are not explained
        save_tables(messages, book, day, "OTHR")
    summary = day_checks.run(workers=1)

    first = summary["days"]["2019-03-27"]
    assert list(first["stocks"]) == ["TEST", "OTHR"]
    assert first["stocks"]["OTHR"]["regular_hours"]["checks"]["rows_not_explained_by_their_event"] == 2
    totals = first["all_stocks"]["regular_hours"]
    assert totals["checks"]["rows"] == 32
    assert totals["checks"]["executions"] == 2
    assert totals["checks"]["rows_not_explained_by_their_event"] == 2
    assert totals["events_by_type"]["new_order"] == 16
    # Rows 3 and 4 of the first day are at 10:01:30 and 10:02:00: one of them is in the analysis window.
    assert first["all_stocks"]["analysis_window"]["checks"]["rows_not_explained_by_their_event"] == 1
    # On the second day rows 3 and 4 are still the altered row and the one after it.
    second = summary["days"]["2012-06-21"]["all_stocks"]
    assert second["regular_hours"]["checks"]["rows_not_explained_by_their_event"] == 2
    assert second["regular_hours"]["checks"]["rows"] == 28


def test_separate_processes_use_the_settings_in_force(two_days: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # With more than one worker each table is checked by a new process, which starts from the
    # settings written in ofi/config.py: the real folders, a session from 09:30 to 16:00 and a
    # tick of one cent. It must use the ones in force here: the temporary folders, the
    # eight-minute session and a tick of half a cent.
    monkeypatch.setattr(config, "TICK", 50)
    # On the first day the best bid now stands at 10.005 in rows 8 and 9: on the tick as set here,
    # off the tick as written in ofi/config.py.
    messages, book = spaced(SOUND)
    messages.loc[[8, 10], "price"] = 100_050  # the order that joins in row 8 and is deleted in row 10
    book.loc[[8, 9], "bid_price_1"] = 100_050
    save_tables(messages, book, "2019-03-27", "TEST")

    one_process = day_checks.run(workers=1)
    checks = one_process["days"]["2019-03-27"]["stocks"]["TEST"]
    assert checks["regular_hours"]["checks"]["rows_with_best_quote_off_the_tick"] == 0
    assert checks["regular_hours"]["checks"]["rows_not_explained_by_their_event"] == 0
    assert checks["analysis_window"]["checks"]["rows"] == 8
    assert day_checks.run(workers=2) == one_process
    assert day_checks.run() == one_process
    # With a tick of one cent the two rows are counted, by one process and by several alike.
    monkeypatch.setattr(config, "TICK", 100)
    one_cent = day_checks.run(workers=2)
    assert one_cent["days"]["2019-03-27"]["stocks"]["TEST"]["regular_hours"]["checks"][
        "rows_with_best_quote_off_the_tick"
    ] == 2
    assert day_checks.run(workers=1) == one_cent


def test_main_prints_one_line_for_each_stretch_of_each_day(two_days: Path, capsys: pytest.CaptureFixture[str]) -> None:
    day_checks.main()
    printed = capsys.readouterr().out.splitlines()
    assert printed[0].startswith("both days checked in ")
    assert printed[1] == "2019-03-27: order books rebuilt in this repository from Nasdaq's TotalView-ITCH file"
    # Regular hours hold rows 0 to 15. Rows 4 and 9 are orders that join out of sight, and row 6 is the execution.
    assert printed[2] == (
        "  regular_hours: 16 rows, of which 2 are order events that change no visible level; "
        "executions at the best price 1 of the 1 that can be compared (0 more are the first row of a table); "
        "rows not explained by their event 0; crossed 0; locked 0; best quote off the tick 0"
    )
    assert printed[3].startswith("  analysis_window: 8 rows, of which 2 are order events that change no visible level")
    assert printed[4] == "2012-06-21: order books rebuilt by LOBSTER, read from its free sample files"
    assert printed[5].startswith("  regular_hours: 14 rows, of which 2 are order events that change no visible level")
    # The execution of that day falls before the analysis window, which holds one order out of sight.
    assert printed[6].startswith(
        "  analysis_window: 8 rows, of which 1 are order events that change no visible level; "
        "executions at the best price 0 of the 0 that can be compared"
    )
    assert printed[7].startswith("written to ") and printed[7].endswith("day_checks.json")
    assert len(printed) == 8


def test_main_leaves_an_execution_in_the_first_row_out_of_those_that_can_be_compared(
    two_days: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # The second day's table now begins with an execution, which has no book before it to be compared
    # with. A second execution follows it, at the best bid that the first row shows.
    rows: list[tuple[tuple[int, int, int, int], tuple[int, ...]]] = [
        ((EXECUTION, 50, 100_000, BUY), (100_200, 100, 100_000, 50, NA, 0, NB, 0)),
        ((EXECUTION, 50, 100_000, BUY), (100_200, 100, NB, 0, NA, 0, NB, 0)),
    ]
    save_tables(*spaced(rows), "2012-06-21", "TEST")
    day_checks.main()
    printed = capsys.readouterr().out.splitlines()
    assert printed[4] == "2012-06-21: order books rebuilt by LOBSTER, read from its free sample files"
    # Two executions are counted, but only the second can be compared with the book before it.
    assert printed[5] == (
        "  regular_hours: 2 rows, of which 0 are order events that change no visible level; "
        "executions at the best price 1 of the 1 that can be compared (1 more are the first row of a table); "
        "rows not explained by their event 0; crossed 0; locked 0; best quote off the tick 0"
    )
