"""Tests for the order book consistency checks."""

from __future__ import annotations

import pandas as pd
import pytest

import messages as make
from ofi.book import EMPTY_ASK_PRICE as NO_ASK
from ofi.book import EMPTY_BID_PRICE as NO_BID
from ofi.book_checks import check_tables
from ofi.build import BookBuilder
from test_build import HAND_WORKED, P1000, P1001, P1002, P1003, t

OPEN_NS = 34_200 * 10**9  # 09:30:00
CLOSE_NS = 57_600 * 10**9  # 16:00:00


def tables(messages: list[bytes], levels: int = 2) -> tuple[pd.DataFrame, pd.DataFrame, BookBuilder]:
    builder = BookBuilder("TEST", levels)
    for message in messages:
        builder.apply(message)
    message_table, book_table = builder.tables()
    return message_table, book_table, builder


def run_checks(message_table: pd.DataFrame, book_table: pd.DataFrame, builder: BookBuilder) -> dict[str, int]:
    report = builder.report()
    return check_tables(
        message_table, book_table, report["shares_left_bid"], report["shares_left_ask"], OPEN_NS, CLOSE_NS
    )


def test_hand_worked_sequence_passes_every_check() -> None:
    checks = run_checks(*tables(HAND_WORKED))
    assert checks == {
        "events": 13,
        "events_regular_hours": 13,  # all thirteen happen just after 10:00
        "times_out_of_order": 0,
        "executions_regular_hours": 2,  # messages 6 and 12 ("E")
        "executions_at_best_regular_hours": 2,  # each at the best ask of the moment, 10.02
        "executions_outside_regular_hours": 0,
        "executions_at_best_outside_regular_hours": 0,
        "executions_with_price_regular_hours": 1,  # message 10 ("C")
        "executions_with_price_at_best_regular_hours": 1,  # also at the best ask, 10.02
        "executions_with_price_outside_regular_hours": 0,
        "executions_with_price_at_best_outside_regular_hours": 0,
        "rows_crossed_regular_hours": 0,
        "rows_locked_regular_hours": 0,
        "rows_crossed_outside_regular_hours": 0,
        "rows_locked_outside_regular_hours": 0,
        "ns_crossed_or_locked_regular_hours": 0,
        "rows_one_sided_regular_hours": 1,  # after message 1 there are no asks yet
        "rows_with_levels_out_of_order": 0,
        "rows_with_bad_sizes": 0,
        # Two levels on BOTH sides exist only after message 5, 6 and 7.
        "rows_regular_hours_without_level_2": 10,
        "share_conservation_gap_bid": 0,
        "share_conservation_gap_ask": 0,
    }


def test_an_execution_away_from_the_best_price_is_counted() -> None:
    checks = run_checks(
        *tables(
            [
                make.add(t(1), 1, b"S", 100, P1002),
                make.add(t(2), 2, b"S", 100, P1003),
                make.executed(t(3), 2, 100),  # trades at 10.03 while 10.02 is on offer
                make.executed(t(4), 1, 100),  # trades at the best ask
            ]
        )
    )
    assert checks["executions_regular_hours"] == 2
    assert checks["executions_at_best_regular_hours"] == 1


def test_executions_with_price_are_counted_apart() -> None:
    checks = run_checks(
        *tables(
            [
                make.add(t(1), 1, b"B", 100, P1001),
                make.add(t(2), 2, b"B", 100, P1000),
                # An auction at 10.00: both bids trade at the auction price. The
                # lower bid happens to be reported first, while a better bid is
                # still in the book, so it is not "at the best price".
                make.executed_with_price(t(3), 2, 100, P1000, printable=b"N"),
                make.executed_with_price(t(4), 1, 100, P1000, printable=b"N"),
            ]
        )
    )
    assert checks["executions_regular_hours"] == 0
    assert checks["executions_with_price_regular_hours"] == 2
    assert checks["executions_with_price_at_best_regular_hours"] == 1


def test_executions_are_split_by_session() -> None:
    before_open = OPEN_NS - 10**9
    checks = run_checks(
        *tables(
            [
                make.add(before_open, 1, b"B", 100, P1000),
                make.executed(before_open + 1, 1, 40),  # 09:29:59: outside regular hours
                make.executed(OPEN_NS, 1, 60),  # exactly 09:30:00: inside
            ]
        )
    )
    assert checks["events_regular_hours"] == 1
    assert checks["executions_outside_regular_hours"] == 1
    assert checks["executions_at_best_outside_regular_hours"] == 1
    assert checks["executions_regular_hours"] == 1
    assert checks["executions_at_best_regular_hours"] == 1


def test_a_crossed_or_locked_book_is_counted_with_its_duration() -> None:
    message_table, book_table, builder = tables(
        [
            make.add(t(1), 1, b"B", 100, P1000),
            make.add(t(2), 2, b"S", 100, P1002),
            make.add(t(4), 3, b"B", 100, P1001),
            make.add(t(7), 4, b"B", 100, P1000),
        ],
        levels=1,
    )
    # Tamper with the table: make row 1 locked and row 2 crossed.
    book_table.loc[1, "bid_price_1"] = P1002  # bid 10.02 = ask 10.02, from t(2) to t(4): 2 seconds
    book_table.loc[2, "bid_price_1"] = P1003  # bid 10.03 > ask 10.02, from t(4) to t(7): 3 seconds
    checks = run_checks(message_table, book_table, builder)
    assert checks["rows_locked_regular_hours"] == 1
    assert checks["rows_crossed_regular_hours"] == 1
    assert checks["ns_crossed_or_locked_regular_hours"] == 5 * 10**9


def test_levels_out_of_order_and_bad_sizes_are_counted() -> None:
    message_table, book_table, builder = tables(HAND_WORKED)
    book_table.loc[4, "ask_price_2"] = P1002  # same price as ask level 1: not strictly rising
    book_table.loc[5, "bid_size_1"] = 0  # a level that exists must have a positive size
    book_table.loc[0, "ask_size_1"] = 7  # an empty level must have size 0
    checks = run_checks(message_table, book_table, builder)
    assert checks["rows_with_levels_out_of_order"] == 1
    assert checks["rows_with_bad_sizes"] == 2


def test_a_gap_between_empty_levels_is_out_of_order() -> None:
    message_table, book_table, builder = tables([make.add(t(1), 1, b"B", 100, P1000)])
    assert book_table.to_numpy().tolist() == [[NO_ASK, 0, P1000, 100, NO_ASK, 0, NO_BID, 0]]
    book_table.loc[0, "bid_price_1"] = NO_BID  # level 1 empty ...
    book_table.loc[0, "bid_size_1"] = 0
    book_table.loc[0, "bid_price_2"] = P1000  # ... but level 2 occupied
    book_table.loc[0, "bid_size_2"] = 100
    checks = run_checks(message_table, book_table, builder)
    assert checks["rows_with_levels_out_of_order"] == 1


def test_missing_shares_show_up_as_a_conservation_gap() -> None:
    message_table, book_table, builder = tables(HAND_WORKED)
    report = builder.report()
    checks = check_tables(
        message_table, book_table, report["shares_left_bid"] - 30, report["shares_left_ask"], OPEN_NS, CLOSE_NS
    )
    assert checks["share_conservation_gap_bid"] == 30
    assert checks["share_conservation_gap_ask"] == 0


def test_time_running_backwards_is_counted() -> None:
    checks = run_checks(
        *tables([make.add(t(2), 1, b"B", 100, P1000), make.add(t(1), 2, b"B", 100, P1001)])
    )
    assert checks["times_out_of_order"] == 1


def test_tables_of_different_lengths_are_refused() -> None:
    message_table, book_table, builder = tables(HAND_WORKED)
    with pytest.raises(ValueError):
        run_checks(message_table, book_table.iloc[:-1], builder)
