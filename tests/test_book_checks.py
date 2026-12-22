"""Tests for the order book consistency checks."""

from __future__ import annotations

import pandas as pd
import pytest

import messages as make
from ofi.book import EMPTY_ASK_PRICE as NO_ASK
from ofi.book import EMPTY_BID_PRICE as NO_BID
from ofi.book_checks import check_tables, compare_with_replay
from ofi.build import BookBuilder
from test_build import HAND_WORKED, P1000, P1001, P1002, P1003, t

OPEN_NS = 34_200 * 10**9  # 09:30:00
CLOSE_NS = 57_600 * 10**9  # 16:00:00


def at(clock: str) -> int:
    """Nanoseconds after midnight of a time written as HH:MM:SS."""
    hours, minutes, seconds = (int(part) for part in clock.split(":"))
    return (hours * 3600 + minutes * 60 + seconds) * 10**9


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
        "states": 12,  # one per message: the two rows of the replace are one state
        "states_regular_hours": 12,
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
        "states_without_bid_regular_hours": 0,
        "states_without_ask_regular_hours": 1,  # after message 1 there are no asks yet
        "rows_with_levels_out_of_order": 0,
        "rows_with_bad_sizes": 0,
        # Two levels on BOTH sides exist only after messages 5, 6 and 7: 12 - 3 = 9.
        "states_regular_hours_without_level_2": 9,
        "rows_differing_from_replayed_messages": 0,
        "removals_exceeding_shares_at_price": 0,
        "shares_left_gap_bid": 0,
        "shares_left_gap_ask": 0,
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


def test_the_regular_session_runs_from_the_open_up_to_but_not_including_the_close() -> None:
    # A day arranged so that every count comes out differently if either end of
    # the session is put in the wrong place. After each message the book is
    # written as  asks | bids  (best level first).
    before = OPEN_NS - 10  # ten nanoseconds before the opening bell
    half_second = 455_000_000  # an auction print typically comes a fraction of a second after the bell
    checks = run_checks(
        *tables(
            [
                # --- before the open ---
                #  0. order 1: SELL 100 @ 10.02        10.02 x100            | -
                make.add(before, 1, b"S", 100, P1002),
                #  1. order 2: SELL 100 @ 10.03        10.02 x100, 10.03 x100 | -
                make.add(before + 1, 2, b"S", 100, P1003),
                #  2. order 2 executed for 40 at 10.03 while 10.02 is on offer: NOT at the best price
                #                                      10.02 x100, 10.03 x60 | -
                make.executed(before + 2, 2, 40),
                # --- the regular session: 09:30:00 exactly is inside ---
                #  3. order 3: BUY 100 @ 10.00         (asks unchanged)      | 10.00 x100
                make.add(OPEN_NS, 3, b"B", 100, P1000),
                #  4. order 4: BUY 100 @ 10.01                               | 10.01 x100, 10.00 x100
                make.add(OPEN_NS + 1, 4, b"B", 100, P1001),
                #  5. order 1 executed for 30 at the best ask, 10.02
                #                                      10.02 x70, 10.03 x60  | 10.01 x100, 10.00 x100
                make.executed(at("12:00:00"), 1, 30),
                #  6. order 4 executed "with price" for 20 at the best bid, 10.01, in the session's last nanosecond
                #                                                            | 10.01 x80, 10.00 x100
                make.executed_with_price(CLOSE_NS - 1, 4, 20, P1001),
                # --- 16:00:00 exactly is outside, and so is everything after it ---
                #  7. order 4 executed for its last 80 at the best bid       | 10.00 x100
                make.executed(CLOSE_NS, 4, 80),
                #  8. order 2 executed "with price" for 10 at 10.03 while 10.02 is on offer: NOT at the best
                #                                      10.02 x70, 10.03 x50  | 10.00 x100
                make.executed_with_price(CLOSE_NS + 1, 2, 10, P1003),
                #  9. order 5: BUY 100 @ 10.02: bid 10.02 = ask 10.02, LOCKED
                #                                      10.02 x70, 10.03 x50  | 10.02 x100, 10.00 x100
                make.add(CLOSE_NS + 2, 5, b"B", 100, P1002),
                # 10. order 6: BUY 100 @ 10.03: bid 10.03 > ask 10.02, CROSSED
                #                                      10.02 x70, 10.03 x50  | 10.03 x100, 10.02 x100, (10.00 x100)
                make.add(CLOSE_NS + half_second, 6, b"B", 100, P1003),
                # 11. order 1 deleted: bid 10.03 = ask 10.03, LOCKED again
                #                                      10.03 x50             | 10.03 x100, 10.02 x100, (10.00 x100)
                make.delete(CLOSE_NS + 10**9, 1),
                # 12. order 2 deleted: no asks are left
                #                                      -                     | 10.03 x100, 10.02 x100, (10.00 x100)
                make.delete(CLOSE_NS + 2 * 10**9, 2),
            ]
        )
    )
    assert checks == {
        "events": 13,
        "events_regular_hours": 4,  # messages 3 to 6
        "states": 13,
        "states_regular_hours": 4,
        "times_out_of_order": 0,
        "executions_regular_hours": 1,  # message 5
        "executions_at_best_regular_hours": 1,
        "executions_outside_regular_hours": 2,  # messages 2 and 7
        "executions_at_best_outside_regular_hours": 1,  # message 7 only
        "executions_with_price_regular_hours": 1,  # message 6
        "executions_with_price_at_best_regular_hours": 1,
        "executions_with_price_outside_regular_hours": 1,  # message 8
        "executions_with_price_at_best_outside_regular_hours": 0,
        "rows_crossed_regular_hours": 0,
        "rows_locked_regular_hours": 0,
        "rows_crossed_outside_regular_hours": 1,  # after message 10
        "rows_locked_outside_regular_hours": 2,  # after messages 9 and 11
        # The book was locked or crossed only after the close: no time inside the session.
        "ns_crossed_or_locked_regular_hours": 0,
        "states_without_bid_regular_hours": 0,  # the three states without a bid come before the open
        "states_without_ask_regular_hours": 0,  # the one without an ask comes after the close
        "rows_with_levels_out_of_order": 0,
        "rows_with_bad_sizes": 0,
        # Inside the session only the state after message 3 has fewer than two
        # levels on a side. The thin books after the close are not counted.
        "states_regular_hours_without_level_2": 1,
        "rows_differing_from_replayed_messages": 0,
        "removals_exceeding_shares_at_price": 0,
        "shares_left_gap_bid": 0,  # 400 added, 20 + 80 executed, 300 left
        "shares_left_gap_ask": 0,  # 200 added, 40 + 30 + 10 executed and 70 + 50 deleted, none left
    }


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


def test_a_table_that_disagrees_with_the_builder_shows_a_gap_in_shares_left() -> None:
    message_table, book_table, builder = tables(HAND_WORKED)
    report = builder.report()
    checks = check_tables(
        message_table, book_table, report["shares_left_bid"] - 30, report["shares_left_ask"], OPEN_NS, CLOSE_NS
    )
    assert checks["shares_left_gap_bid"] == 30
    assert checks["shares_left_gap_ask"] == 0


def test_time_crossed_or_locked_counts_only_the_part_inside_regular_hours() -> None:
    def seconds_locked_or_crossed(messages: list[bytes]) -> float:
        return run_checks(*tables(messages, levels=1))["ns_crossed_or_locked_regular_hours"] / 10**9

    ask = make.add(at("08:00:00"), 1, b"S", 100, P1002)
    # Locked from one second before the open until one second after it: 1 second counts.
    assert seconds_locked_or_crossed(
        [ask, make.add(at("09:29:59"), 2, b"B", 100, P1002), make.delete(at("09:30:01"), 2)]
    ) == 1
    # Locked from one second before the close until 16:30: again 1 second counts.
    assert seconds_locked_or_crossed(
        [ask, make.add(at("15:59:59"), 2, b"B", 100, P1002), make.delete(at("16:30:00"), 2)]
    ) == 1
    # Crossed from 08:00 to 17:00, with an unrelated event at noon: the whole session, 6.5 hours.
    assert seconds_locked_or_crossed(
        [
            ask,
            make.add(at("08:00:00"), 2, b"B", 100, P1003),
            make.add(at("12:00:00"), 3, b"S", 100, P1003),
            make.delete(at("17:00:00"), 2),
        ]
    ) == 6.5 * 3600
    # Locked at 15:00 and never undone: the last row lasts for the rest of the day, 1 hour.
    assert seconds_locked_or_crossed([ask, make.add(at("15:00:00"), 2, b"B", 100, P1002)]) == 3600


def test_the_row_in_the_middle_of_a_replace_is_not_a_state_of_the_market() -> None:
    checks = run_checks(
        *tables(
            [
                make.add(t(1), 1, b"B", 100, P1000),
                make.add(t(2), 2, b"S", 100, P1002),
                # The only bid is replaced. For one row the table shows no bid at
                # all, but at Nasdaq the swap is one step: there was always a bid.
                make.replace(t(3), 1, 3, 100, P1001),
                make.delete(t(4), 3),  # now the bid really is gone
            ],
            levels=1,
        )
    )
    assert checks["events"] == 5
    assert checks["states"] == 4
    assert checks["states_without_bid_regular_hours"] == 1  # only after the last message
    assert checks["states_without_ask_regular_hours"] == 1  # only after the first message


def test_an_empty_book_counts_as_missing_both_sides() -> None:
    checks = run_checks(*tables([make.add(t(1), 1, b"B", 100, P1000), make.delete(t(2), 1)], levels=1))
    assert checks["states_without_bid_regular_hours"] == 1
    assert checks["states_without_ask_regular_hours"] == 2


def test_replaying_the_messages_gives_back_the_hand_worked_book() -> None:
    message_table, book_table, _ = tables(HAND_WORKED)
    assert compare_with_replay(message_table, book_table) == (0, 0)
    # The same in chunks of four rows (13 rows = 4 + 4 + 4 + 1).
    assert compare_with_replay(message_table, book_table, chunk_rows=4) == (0, 0)


def test_a_wrong_size_in_the_book_table_is_noticed_by_the_replay() -> None:
    message_table, book_table, builder = tables(HAND_WORKED)
    book_table.loc[5, "ask_size_1"] += 1  # one share too many on one row
    book_table.loc[10, "bid_size_1"] = 8  # 80 is right
    assert compare_with_replay(message_table, book_table) == (2, 0)
    assert compare_with_replay(message_table, book_table, chunk_rows=4) == (2, 0)
    # Every other check still passes: prices are in order and sizes are positive.
    checks = run_checks(message_table, book_table, builder)
    assert checks["rows_differing_from_replayed_messages"] == 2
    assert checks["rows_with_bad_sizes"] == checks["rows_with_levels_out_of_order"] == 0
    assert checks["shares_left_gap_bid"] == checks["shares_left_gap_ask"] == 0


def test_a_book_row_that_did_not_follow_its_event_is_noticed_by_the_replay() -> None:
    message_table, book_table, _ = tables(HAND_WORKED)
    book_table.iloc[6] = book_table.iloc[5]  # the cancellation (message 7) left the book as it was
    assert compare_with_replay(message_table, book_table) == (1, 0)

    message_table, book_table, _ = tables(HAND_WORKED)
    book_table.loc[11, "ask_size_1"] = 30  # the hidden trade (message 11) changed the displayed book
    assert compare_with_replay(message_table, book_table) == (1, 0)


def test_wrong_sizes_in_the_message_table_are_noticed_by_the_replay() -> None:
    message_table, book_table, builder = tables(HAND_WORKED)
    # Order 1 (buy 100 @ 10.00) is recorded as 130 shares both when it joins
    # (row 0) and when it is deleted (row 9). Shares in and out still balance,
    # but rows 0 to 8 of the book show 30 shares fewer than the messages imply.
    message_table.loc[[0, 9], "size"] = 130
    checks = run_checks(message_table, book_table, builder)
    assert checks["shares_left_gap_bid"] == 0
    assert checks["rows_differing_from_replayed_messages"] == 9
    assert checks["removals_exceeding_shares_at_price"] == 0


def test_a_removal_of_more_shares_than_wait_at_its_price_is_counted() -> None:
    # Message 12 executes the last 60 shares at 10.02. Record it as 61. The
    # replay empties the level either way, so every row still matches: only the
    # count of oversized removals shows that something is wrong.
    message_table, book_table, _ = tables(HAND_WORKED)
    message_table.loc[12, "size"] = 61
    assert compare_with_replay(message_table, book_table) == (0, 1)

    # Message 6 executes 150 of the 300 shares at 10.02. Record it as 301. The
    # replay empties the level there and then, so the three later removals at
    # 10.02 (messages 7, 10 and 12) are oversized as well: four in all. The
    # book table goes on showing asks at 10.02 until message 12 takes the last
    # of them, so the rows of messages 6 to 11 do not match: seven rows, since
    # the replace (message 8) has two.
    message_table, book_table, _ = tables(HAND_WORKED)
    message_table.loc[5, "size"] = 301
    assert compare_with_replay(message_table, book_table) == (7, 4)


def test_time_running_backwards_is_counted() -> None:
    checks = run_checks(
        *tables([make.add(t(2), 1, b"B", 100, P1000), make.add(t(1), 2, b"B", 100, P1001)])
    )
    assert checks["times_out_of_order"] == 1


def test_tables_of_different_lengths_are_refused() -> None:
    message_table, book_table, builder = tables(HAND_WORKED)
    with pytest.raises(ValueError):
        run_checks(message_table, book_table.iloc[:-1], builder)
