"""Tests for the minute-by-minute picture of the session.

The session here is four minutes long, [10:00:00, 10:04:00), with one minute
left out at each end, and the day is seven events written out by hand.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ofi import config, profile
from ofi.book import EMPTY_BID_PRICE as NB
from ofi.days import save_tables

TEN = 36_000 * 10**9  # 10:00:00
SECOND = 10**9
NEW, DELETE, EXECUTION, HIDDEN = 1, 3, 4, 5
BUY, SELL = 1, -1

# (seconds after 10:00:00, event, size, price, direction), then the book after it:
# (best ask, its size, best bid, its size).                    spread  depth   mid (ticks)
DAY = [
    ((-30, NEW, 100, 100_000, BUY), (100_200, 300, 100_000, 100)),  # 2     200   1001.0
    ((15, NEW, 100, 100_100, SELL), (100_100, 100, 100_000, 100)),  # 1     100   1000.5
    ((75, EXECUTION, 100, 100_100, SELL), (100_200, 300, 100_000, 100)),  # 2     200   1001.0
    ((90, HIDDEN, 50, 100_100, SELL), (100_200, 300, 100_000, 100)),  # 2     200   1001.0
    ((150, EXECUTION, 40, 100_000, BUY), (100_200, 300, 100_000, 60)),  # 2     180   1001.0
    ((200, DELETE, 60, 100_000, BUY), (100_200, 300, NB, 0)),  # no bid: nothing is quoted
    ((230, NEW, 500, 100_100, BUY), (100_200, 300, 100_100, 500)),  # 1     400   1001.5
]


def tables(rows: list[tuple[tuple[int, ...], tuple[int, ...]]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    messages = pd.DataFrame([row[0] for row in rows], columns=["seconds", "event", "size", "price", "direction"])
    messages.insert(0, "time_ns", TEN + SECOND * messages.pop("seconds"))
    messages.insert(2, "order_id", 1 + np.arange(len(rows)))
    messages["printable"] = 1  # no trade of this day is reported twice
    book = pd.DataFrame([row[1] for row in rows], columns=["ask_price_1", "ask_size_1", "bid_price_1", "bid_size_1"])
    return messages, book


@pytest.fixture
def short_session(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(config, "TICKERS", ("TEST",))
    monkeypatch.setattr(config, "PROCESSED_DIR", tmp_path / "processed")
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(config, "FIGURES_DIR", tmp_path / "figures")
    monkeypatch.setattr(config, "MARKET_OPEN_S", 36_000)  # 10:00:00
    monkeypatch.setattr(config, "MARKET_CLOSE_S", 36_240)  # 10:04:00
    monkeypatch.setattr(config, "SESSION_TRIM_MINUTES", 1)
    return tmp_path


def test_the_real_session_has_390_minutes_and_three_periods() -> None:
    edges = profile.minute_edges()
    assert len(edges) == 391  # 390 minutes have 391 edges
    assert (edges[0], edges[1], edges[-1]) == (34_200 * SECOND, 34_260 * SECOND, 57_600 * SECOND)
    assert profile.periods() == {
        "first_part": (34_200 * SECOND, 36_000 * SECOND),  # 09:30 to 10:00
        "kept": (36_000 * SECOND, 55_800 * SECOND),  # 10:00 to 15:30
        "last_part": (55_800 * SECOND, 57_600 * SECOND),  # 15:30 to 16:00
    }


def test_with_nothing_left_out_there_is_one_period(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "SESSION_TRIM_MINUTES", 0)
    assert profile.periods() == {"kept": (34_200 * SECOND, 57_600 * SECOND)}


def test_a_session_that_is_not_whole_minutes_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "MARKET_CLOSE_S", 57_630)
    with pytest.raises(ValueError, match="not a whole number of minutes"):
        profile.minute_edges()


def test_each_minute_of_the_hand_written_day(short_session: Path) -> None:
    minutes = profile.interval_profile(*tables(DAY), profile.minute_edges())
    assert minutes["start_ns"].tolist() == [TEN + 60 * SECOND * minute for minute in range(4)]
    assert minutes["end_ns"].tolist() == [TEN + 60 * SECOND * minute for minute in range(1, 5)]
    # Minute 1: the quote of 09:59:30 stands for 15 s (spread 2), then spread 1 for 45 s.
    #   spread (2 x 15 + 1 x 45) / 60 = 1.25      depth (200 x 15 + 100 x 45) / 60 = 125
    # Minute 2: spread 1 for 15 s, then 2 for 45 s.
    #   spread (1 x 15 + 2 x 45) / 60 = 1.75      depth (100 x 15 + 200 x 45) / 60 = 175
    # Minute 3: spread 2 throughout; depth 200 for 30 s, then 180 for 30 s -> 190
    # Minute 4: spread 2 for 20 s, no quote for 30 s, spread 1 for 10 s.
    #   spread (2 x 20 + 1 x 10) / 30 = 5/3       depth (180 x 20 + 400 x 10) / 30 = 760/3
    assert minutes["seconds_quoted"].tolist() == pytest.approx([60, 60, 60, 30])
    assert minutes["spread_ticks"].tolist() == pytest.approx([1.25, 1.75, 2.0, 5 / 3])
    assert minutes["depth_shares"].tolist() == pytest.approx([125, 175, 190, 760 / 3])
    assert minutes["executions"].tolist() == [0, 1, 1, 0]
    assert minutes["shares_executed"].tolist() == [0, 100, 40, 0]
    assert minutes["hidden_executions"].tolist() == [0, 1, 0, 0]
    # The mid price in force at 10:00, 10:01, ..., 10:04 is 1001, 1000.5, 1001, 1001, 1001.5 ticks.
    assert minutes["mid_change_ticks"].tolist() == [-0.5, 0.5, 0.0, 0.5]


def test_a_trade_that_takes_two_rows_is_counted_once(short_session: Path) -> None:
    messages, book = tables(
        [
            ((10, NEW, 100, 100_000, BUY), (100_100, 300, 100_000, 100)),
            # The sell order displayed at 10.01 sells 40 shares to the buy order at 10.00: one trade,
            # two rows, of which the first is marked as not to be counted.
            ((20, EXECUTION, 40, 100_100, SELL), (100_100, 260, 100_000, 100)),
            ((20, EXECUTION, 40, 100_000, BUY), (100_100, 260, 100_000, 60)),
            ((40, EXECUTION, 10, 100_000, BUY), (100_100, 260, 100_000, 50)),
        ]
    )
    messages.loc[1, "printable"] = 0
    minutes = profile.interval_profile(messages, book, profile.minute_edges())
    assert minutes["executions"].tolist() == [2, 0, 0, 0]  # not 3
    assert minutes["shares_executed"].tolist() == [50, 0, 0, 0]  # not 90


def test_the_periods_of_the_hand_written_day(short_session: Path) -> None:
    messages, book = tables(DAY)
    summary = profile.period_summary(messages, book, profile.interval_profile(messages, book, profile.minute_edges()))
    assert list(summary) == ["first_part", "kept", "last_part", "relative_to_kept"]
    first, kept, last = summary["first_part"], summary["kept"], summary["last_part"]
    assert (first["from"], first["to"]) == ("10:00:00.000000000", "10:01:00.000000000")
    assert (kept["from"], kept["to"], kept["minutes"]) == ("10:01:00.000000000", "10:03:00.000000000", 2)
    # The two minutes kept, as one stretch of 120 s:
    #   spread (1 x 15 + 2 x 105) / 120 = 1.875     depth (100 x 15 + 200 x 75 + 180 x 30) / 120 = 182.5
    assert kept["seconds_quoted"] == pytest.approx(120)
    assert kept["spread_ticks"] == pytest.approx(1.875)
    assert kept["depth_shares"] == pytest.approx(182.5)
    assert (kept["executions"], kept["shares_executed"], kept["hidden_executions"]) == (2, 140, 1)
    assert (kept["executions_per_minute"], kept["shares_executed_per_minute"]) == (1.0, 70.0)
    assert kept["minutes_with_mid_change_known"] == 2
    assert kept["abs_mid_change_ticks_per_minute"] == 0.25  # the moves were +0.5 and 0
    assert (first["spread_ticks"], first["depth_shares"], first["abs_mid_change_ticks_per_minute"]) == (1.25, 125, 0.5)
    assert last["seconds_quoted"] == pytest.approx(30)
    assert last["spread_ticks"] == pytest.approx(5 / 3)
    assert summary["relative_to_kept"]["first_part"] == {
        "spread_ticks": pytest.approx(1.25 / 1.875),
        "depth_shares": pytest.approx(125 / 182.5),
        "shares_executed_per_minute": 0.0,
        "executions_per_minute": 0.0,
        "abs_mid_change_ticks_per_minute": 2.0,  # 0.5 against 0.25
    }
    assert summary["relative_to_kept"]["last_part"]["spread_ticks"] == pytest.approx((5 / 3) / 1.875)
    assert summary["relative_to_kept"]["last_part"]["depth_shares"] == pytest.approx((760 / 3) / 182.5)


def test_a_day_whose_first_row_comes_after_the_open(short_session: Path) -> None:
    # Without the row of 09:59:30 nothing is known until 10:00:15, as on the day read from LOBSTER.
    messages, book = tables(DAY[1:])
    minutes = profile.interval_profile(messages, book, profile.minute_edges())
    assert minutes["seconds_quoted"].tolist() == pytest.approx([45, 60, 60, 30])
    assert minutes["spread_ticks"].tolist()[0] == pytest.approx(1.0)
    assert math.isnan(minutes["mid_change_ticks"][0])  # the mid price at 10:00:00 is not known
    assert minutes["mid_change_ticks"].tolist()[1:] == [0.5, 0.0, 0.5]
    summary = profile.period_summary(messages, book, minutes)
    assert summary["first_part"]["minutes_with_mid_change_known"] == 0
    assert summary["first_part"]["abs_mid_change_ticks_per_minute"] is None
    assert summary["relative_to_kept"]["first_part"]["abs_mid_change_ticks_per_minute"] is None
    assert summary["relative_to_kept"]["first_part"]["spread_ticks"] == pytest.approx(1 / 1.875)


def test_unknown_values_and_zero_bases_give_no_ratio() -> None:
    assert profile.ratio(3.0, 2.0) == 1.5
    assert profile.ratio(0.0, 2.0) == 0.0
    assert profile.ratio(3.0, 0.0) is None
    assert profile.ratio(None, 2.0) is None
    assert profile.ratio(3.0, None) is None
    assert profile.known(float("nan")) is None
    assert profile.known(np.float64(2.5)) == 2.5
    assert profile.median_of_known([3.0, None, 1.0, 2.0]) == 2.0
    assert profile.median_of_known([4.0, None, 1.0]) == 2.5
    assert profile.median_of_known([None, None]) is None


def test_run_writes_the_table_the_summary_and_the_figure(short_session: Path) -> None:
    # The first day's table has a row from before the open (09:59:30), as the tables rebuilt here
    # do. The second day's begins after the open, as LOBSTER's do. The row from before the open is
    # not used, so the two days are measured alike and come out the same.
    save_tables(*tables(DAY), "2019-03-27", "TEST")
    save_tables(*tables(DAY[1:]), "2012-06-21", "TEST")

    summary = profile.run()
    assert summary["days"]["2019-03-27"] == summary["days"]["2012-06-21"]

    assert summary["regular_hours"] == ["10:00:00.000000000", "10:04:00.000000000"]
    assert summary["periods"] == {
        "first_part": ["10:00:00.000000000", "10:01:00.000000000"],
        "kept": ["10:01:00.000000000", "10:03:00.000000000"],
        "last_part": ["10:03:00.000000000", "10:04:00.000000000"],
    }
    first_day = summary["days"]["2019-03-27"]
    assert first_day["stocks"]["TEST"]["kept"]["spread_ticks"] == pytest.approx(1.875)
    # With one stock, the middle stock is that stock.
    assert first_day["median_across_stocks_relative_to_kept"] == {
        name: first_day["stocks"]["TEST"]["relative_to_kept"][name] for name in ("first_part", "last_part")
    }
    # Nothing is known before the first event of the session, at 10:00:15: the first minute is
    # quoted for 45 s, and its change in the mid price is missing.
    assert first_day["stocks"]["TEST"]["first_part"]["seconds_quoted"] == 45.0
    assert first_day["stocks"]["TEST"]["first_part"]["minutes_with_mid_change_known"] == 0
    medians = first_day["median_across_stocks_relative_to_kept"]
    assert medians["first_part"]["abs_mid_change_ticks_per_minute"] is None  # not known for the only stock
    # The figure works in ten-minute steps, so this four-minute session is a single step.
    # None of its values is zero or unknown.
    assert summary["figure"] == {
        "file": "session_profile.png",
        "step_minutes": 10,
        "values_of_zero_not_drawn": 0,
        "values_not_known": 0,
    }

    # The per-minute table: one line per day, stock and minute.
    table = pd.read_csv(short_session / "results" / "session_profile.csv", dtype={"minute": str})
    assert table.columns.tolist() == [
        "day", "ticker", "minute", "seconds_quoted", "spread_ticks", "depth_shares",
        "executions", "shares_executed", "hidden_executions", "mid_change_ticks",
    ]  # fmt: skip
    assert table["day"].tolist() == ["2019-03-27"] * 4 + ["2012-06-21"] * 4
    assert table["minute"].tolist() == ["10:00", "10:01", "10:02", "10:03"] * 2
    assert table["seconds_quoted"].tolist() == [45.0, 60.0, 60.0, 30.0] * 2
    assert table["spread_ticks"].tolist() == pytest.approx([1.0, 1.75, 2.0, 5 / 3] * 2)
    assert table["shares_executed"].tolist() == [0, 100, 40, 0] * 2
    assert math.isnan(table["mid_change_ticks"][0])  # written as an empty field, on both days
    assert math.isnan(table["mid_change_ticks"][4])
    assert table["mid_change_ticks"].tolist()[1:4] == [0.5, 0.0, 0.5]
    # The summary on disk is what run() returned, and the figure is a PNG image.
    assert json.loads((short_session / "results" / "session_profile.json").read_text()) == summary
    assert (short_session / "figures" / "session_profile.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
