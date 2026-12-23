"""Tests for the one place that knows where each day's tables are kept."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from ofi import config
from ofi.build import MESSAGE_COLUMNS
from ofi.days import (
    COMMON_COLUMNS,
    DESCRIPTIONS,
    EVENT_NAMES,
    STARTS_EMPTY,
    events_by_type,
    load_tables,
    save_tables,
    table_paths,
    trades_with_displayed_orders,
)


@pytest.fixture
def processed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(config, "PROCESSED_DIR", tmp_path / "processed")
    return tmp_path / "processed"


def two_rows() -> tuple[pd.DataFrame, pd.DataFrame]:
    """A stock that had two events: a buy order, then a sell order one cent above it."""
    messages = pd.DataFrame(
        [[36_000_000_000_000, 1, 11, 100, 100_000, 1, 1], [36_000_000_000_500, 1, 12, 300, 100_100, -1, 1]],
        columns=COMMON_COLUMNS,
    )
    book = pd.DataFrame(
        [[9_999_999_999, 0, 100_000, 100], [100_100, 300, 100_000, 100]],
        columns=["ask_price_1", "ask_size_1", "bid_price_1", "bid_size_1"],
    )
    return messages, book


def test_each_day_has_its_own_folder(processed: Path) -> None:
    assert table_paths("2019-03-27", "AAPL") == (
        processed / "2019-03-27" / "AAPL_message.parquet",
        processed / "2019-03-27" / "AAPL_orderbook.parquet",
    )
    assert table_paths("2012-06-21", "AAPL")[0] == processed / "2012-06-21" / "AAPL_message.parquet"


def test_every_day_is_described() -> None:
    assert set(DESCRIPTIONS) == set(config.DAYS)
    # Each day by its own source, not the other's.
    assert "Nasdaq" in DESCRIPTIONS["2019-03-27"] and "LOBSTER" not in DESCRIPTIONS["2019-03-27"]
    assert "LOBSTER" in DESCRIPTIONS["2012-06-21"] and "Nasdaq" not in DESCRIPTIONS["2012-06-21"]


def test_the_tables_built_here_begin_with_the_columns_every_day_has() -> None:
    assert COMMON_COLUMNS == ["time_ns", "event", "order_id", "size", "price", "direction", "printable"]
    assert MESSAGE_COLUMNS[: len(COMMON_COLUMNS)] == COMMON_COLUMNS


def trade_rows(rows: list[tuple[int, int, int]]) -> pd.DataFrame:
    """A message table with only what the count of trades reads: (time, event, printable) for each row."""
    return pd.DataFrame(rows, columns=["time_ns", "event", "printable"])


def test_a_trade_with_a_displayed_order_is_an_execution_that_is_not_marked_as_listed_twice() -> None:
    messages = trade_rows([(1, 1, 1), (2, 4, 1), (3, 4, 0), (3, 4, 1), (5, 5, 1), (6, 4, 1), (7, 6, 1), (8, 3, 1)])
    # Of the executions of displayed orders (event 4), the one with printable 0 is left out: the next
    # row, a displayed execution at the same time, reports that trade.
    # A trade against a hidden order (5) and an auction trade (6) are not trades with displayed orders.
    assert trades_with_displayed_orders(messages).tolist() == [False, True, False, True, False, True, False, False]


def test_a_marked_execution_reported_by_a_hidden_trade_is_the_displayed_orders_trade() -> None:
    # The displayed order traded against a hidden one: the row of the hidden trade (5) reports the
    # trade, and the marked row is the only execution row there is for it.
    messages = trade_rows([(10, 1, 1), (20, 4, 0), (20, 5, 1), (30, 3, 1)])
    assert trades_with_displayed_orders(messages).tolist() == [False, True, False, False]


def test_one_order_filled_by_two_hidden_orders_at_one_instant_is_two_trades() -> None:
    # Marked row, hidden trade, marked row, hidden trade, all at one time: two trades.
    messages = trade_rows([(20, 4, 0), (20, 5, 1), (20, 4, 0), (20, 5, 1)])
    assert trades_with_displayed_orders(messages).tolist() == [True, False, True, False]
    # A marked row between a hidden trade and a displayed execution belongs with the row after it.
    messages = trade_rows([(20, 4, 0), (20, 5, 1), (20, 4, 0), (20, 4, 1)])
    assert trades_with_displayed_orders(messages).tolist() == [True, False, False, True]


def test_a_hidden_trade_at_a_later_time_does_not_report_the_marked_execution() -> None:
    messages = trade_rows([(20, 4, 0), (21, 5, 1)])
    assert trades_with_displayed_orders(messages).tolist() == [False, False]


def test_a_marked_execution_that_is_followed_by_no_hidden_trade_is_left_out() -> None:
    # Followed by an auction trade at the same time (an order filled in the closing auction),
    # by a hidden trade that is not the next row, or by nothing at all (the last row of the table).
    assert trades_with_displayed_orders(trade_rows([(20, 4, 0), (20, 6, 1)])).tolist() == [False, False]
    assert trades_with_displayed_orders(trade_rows([(20, 4, 0), (20, 3, 1), (20, 5, 1)])).tolist() == [False] * 3
    assert trades_with_displayed_orders(trade_rows([(20, 4, 1), (20, 4, 0)])).tolist() == [True, False]
    assert trades_with_displayed_orders(trade_rows([])).tolist() == []


def test_a_row_before_a_hidden_trade_is_counted_only_if_it_is_an_execution() -> None:
    # A new order (1) and a hidden trade (5) straight before a hidden trade at the same time are not trades here.
    messages = trade_rows([(20, 1, 1), (20, 5, 1), (20, 5, 1), (20, 4, 1), (20, 5, 1)])
    assert trades_with_displayed_orders(messages).tolist() == [False, False, False, True, False]


def test_tables_come_back_as_they_were_saved(processed: Path) -> None:
    messages, book = two_rows()
    save_tables(messages, book, "2012-06-21", "TEST")
    loaded_messages, loaded_book = load_tables("2012-06-21", "TEST")
    pd.testing.assert_frame_equal(loaded_messages, messages)
    pd.testing.assert_frame_equal(loaded_book, book)
    # Saving one day does not touch the other.
    assert not table_paths("2019-03-27", "TEST")[0].exists()


def test_tables_of_different_lengths_are_refused(processed: Path) -> None:
    messages, book = two_rows()
    with pytest.raises(ValueError, match="2 message rows but 1 order book rows"):
        save_tables(messages, book.iloc[:1], "2012-06-21", "TEST")
    # Nothing was written.
    assert not table_paths("2012-06-21", "TEST")[0].exists()

    # Tables that do not belong together on disk are refused when read.
    save_tables(messages, book, "2012-06-21", "TEST")
    book.iloc[:1].to_parquet(table_paths("2012-06-21", "TEST")[1], index=False)
    with pytest.raises(ValueError, match="has 2 rows but .* has 1"):
        load_tables("2012-06-21", "TEST")


def test_events_are_counted_under_their_names() -> None:
    # Seven kinds of event, each with the code LOBSTER gives it.
    assert EVENT_NAMES == {
        1: "new_order",
        2: "partial_cancel",
        3: "delete",
        4: "execution",
        5: "hidden_execution",
        6: "cross",
        7: "trading_action",
    }
    table = pd.DataFrame({"event": [1, 1, 1, 4, 5, 5, 3]})
    assert events_by_type(table) == {
        "new_order": 3,
        "partial_cancel": 0,
        "delete": 1,
        "execution": 1,
        "hidden_execution": 2,
        "cross": 0,
        "trading_action": 0,
    }


@pytest.mark.parametrize("stranger", [0, 8, -1])
def test_an_event_code_with_no_name_is_refused(stranger: int) -> None:
    table = pd.DataFrame({"event": [1, stranger, 4]})
    with pytest.raises(ValueError, match="not in the list of event types"):
        events_by_type(table)


def test_only_the_day_rebuilt_from_nasdaqs_file_is_known_to_start_from_an_empty_book() -> None:
    assert STARTS_EMPTY == {"2019-03-27": True, "2012-06-21": False}
    assert set(STARTS_EMPTY) == set(config.DAYS)


def test_the_best_levels_can_be_read_without_the_rest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "PROCESSED_DIR", tmp_path)
    messages = pd.DataFrame({"time_ns": [1, 2], "event": [1, 1]})
    book = pd.DataFrame(
        [[100_200, 5, 100_000, 7, 100_300, 9, 99_900, 11], [100_200, 5, 100_000, 8, 100_300, 9, 99_900, 11]],
        columns=[
            "ask_price_1", "ask_size_1", "bid_price_1", "bid_size_1",
            "ask_price_2", "ask_size_2", "bid_price_2", "bid_size_2",
        ],  # fmt: skip
    )
    save_tables(messages, book, "2012-06-21", "TEST")
    _, best_only = load_tables("2012-06-21", "TEST", levels=1)
    assert best_only.columns.tolist() == ["ask_price_1", "ask_size_1", "bid_price_1", "bid_size_1"]
    assert best_only["bid_size_1"].tolist() == [7, 8]
    _, everything = load_tables("2012-06-21", "TEST")
    assert everything.equals(book)
    with pytest.raises(Exception, match="ask_price_3|not found|No match"):
        load_tables("2012-06-21", "TEST", levels=3)  # the table has two levels
