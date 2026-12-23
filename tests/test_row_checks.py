"""Tests for the checks that run on every day's tables, whoever rebuilt the book.

The tables here are written out by hand, one row at a time, with two levels a
side. Prices are in 1/10,000 dollar: 100,000 is $10.00 and 100,200 is $10.02.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ofi.book import EMPTY_ASK_PRICE as NA
from ofi.book import EMPTY_BID_PRICE as NB
from ofi.book_checks import check_rows, rows_not_explained, same_as_row_before
from ofi.build import BookBuilder, book_columns
from test_build import HAND_WORKED

TEN_O_CLOCK = 36_000 * 10**9
SECOND = 10**9
NEW, PARTIAL, DELETE, EXECUTION, HIDDEN, CROSS, HALT = 1, 2, 3, 4, 5, 6, 7
BUY, SELL = 1, -1

# One row per event: (event, size, price, direction), then the book straight after it as
# (best ask, its size, best bid, its size, second ask, its size, second bid, its size).
SOUND: list[tuple[tuple[int, int, int, int], tuple[int, ...]]] = [
    ((NEW, 100, 100_000, BUY), (NA, 0, 100_000, 100, NA, 0, NB, 0)),  # 0: the first order of the day
    ((NEW, 200, 100_200, SELL), (100_200, 200, 100_000, 100, NA, 0, NB, 0)),  # 1
    ((NEW, 50, 100_200, SELL), (100_200, 250, 100_000, 100, NA, 0, NB, 0)),  # 2: joins the same level
    ((NEW, 300, 100_300, SELL), (100_200, 250, 100_000, 100, 100_300, 300, NB, 0)),  # 3: a second ask level
    ((NEW, 400, 100_500, SELL), (100_200, 250, 100_000, 100, 100_300, 300, NB, 0)),  # 4: a third, out of sight
    ((PARTIAL, 30, 100_200, SELL), (100_200, 220, 100_000, 100, 100_300, 300, NB, 0)),  # 5
    ((EXECUTION, 220, 100_200, SELL), (100_300, 300, 100_000, 100, 100_500, 400, NB, 0)),  # 6: 10.05 comes into sight
    ((HIDDEN, 10, 100_100, 0), (100_300, 300, 100_000, 100, 100_500, 400, NB, 0)),  # 7: the book stays as it was
    ((NEW, 70, 100_100, BUY), (100_300, 300, 100_100, 70, 100_500, 400, 100_000, 100)),  # 8: a new best bid
    ((NEW, 60, 99_900, BUY), (100_300, 300, 100_100, 70, 100_500, 400, 100_000, 100)),  # 9: a third bid, out of sight
    ((DELETE, 70, 100_100, BUY), (100_300, 300, 100_000, 100, 100_500, 400, 99_900, 60)),  # 10: 9.99 comes into sight
    ((NEW, 80, 100_400, SELL), (100_300, 300, 100_000, 100, 100_400, 80, 99_900, 60)),  # 11: pushes 10.05 out of sight
    ((DELETE, 300, 100_300, SELL), (100_400, 80, 100_000, 100, 100_500, 400, 99_900, 60)),  # 12
    ((DELETE, 100, 100_000, BUY), (100_400, 80, 99_900, 60, 100_500, 400, NB, 0)),  # 13: no bid is left out of sight
    ((DELETE, 60, 99_900, BUY), (100_400, 80, NB, 0, 100_500, 400, NB, 0)),  # 14: the last bid goes
    ((HALT, 0, 0, 0), (100_400, 80, NB, 0, 100_500, 400, NB, 0)),  # 15
    ((CROSS, 5_000, 100_300, 0), (100_400, 80, NB, 0, 100_500, 400, NB, 0)),  # 16
]
BOOK_COLUMNS = [
    "ask_price_1", "ask_size_1", "bid_price_1", "bid_size_1",
    "ask_price_2", "ask_size_2", "bid_price_2", "bid_size_2",
]  # fmt: skip


def tables(rows: list[tuple[tuple[int, int, int, int], tuple[int, ...]]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The message table and the order book table for hand-written rows, one second apart from 10:00:00."""
    messages = pd.DataFrame([row[0] for row in rows], columns=["event", "size", "price", "direction"])
    messages.insert(0, "time_ns", TEN_O_CLOCK + SECOND * np.arange(len(rows)))
    messages.insert(2, "order_id", 1 + np.arange(len(rows)))
    messages["printable"] = 1  # no trade of these tables is reported twice, unless a test says so
    width = len(rows[0][1])
    return messages, pd.DataFrame([row[1] for row in rows], columns=BOOK_COLUMNS[:width])


def marked(messages: pd.DataFrame, book: pd.DataFrame, starts_empty: bool = True) -> list[int]:
    """The positions of the rows that are not explained by their event."""
    positions: list[int] = np.flatnonzero(rows_not_explained(messages, book, starts_empty)).tolist()
    return positions


# --- is every row the row before it, changed by its event? -------------------


def test_every_row_of_the_hand_written_table_is_explained() -> None:
    assert marked(*tables(SOUND)) == []


def test_tables_from_the_book_builder_are_explained_row_by_row() -> None:
    builder = BookBuilder("TEST", 2)
    for message in HAND_WORKED:
        builder.apply(message)
    messages, book = builder.tables()
    assert len(messages) == 13
    assert marked(messages, book) == []


def test_a_wrong_size_in_the_message_marks_that_row_only() -> None:
    messages, book = tables(SOUND)
    messages.loc[2, "size"] = 60  # the book shows 200 + 50 = 250 at 10.02, not 200 + 60
    assert marked(messages, book) == [2]


def test_a_wrong_number_in_one_book_row_marks_it_and_the_row_after() -> None:
    messages, book = tables(SOUND)
    book.loc[5, "ask_size_1"] = 221  # 250 - 30 is 220
    # Row 5 does not follow from row 4, and row 6 does not follow from the altered row 5.
    assert marked(messages, book) == [5, 6]


def test_the_other_side_of_the_book_must_not_change() -> None:
    messages, book = tables(SOUND)
    book.loc[9, "ask_size_1"] = 301  # row 9 is a buy order: the asks should stay as they were
    assert marked(messages, book) == [9, 10]


@pytest.mark.parametrize(
    ("column", "value"),
    [
        ("size", 251),  # more shares leave 10.02 than the 250 that are there
        ("price", 100_250),  # shares leave 10.025, which lies between the visible levels and has none
        ("price", 100_900),  # shares leave a price out of sight, yet the visible book changes
        ("size", 0),  # an event of no shares
        ("size", -30),
        ("price", 0),
        ("direction", 0),  # neither a buy nor a sell
        ("direction", BUY),  # the wrong side
        ("event", HIDDEN),  # a hidden trade does not change the displayed book
        ("event", NEW),  # a new order adds shares; the book shows 30 fewer
    ],
)
def test_a_message_that_does_not_fit_its_row_is_marked(column: str, value: int) -> None:
    messages, book = tables(SOUND)
    messages.loc[5, column] = value  # row 5 really is: 30 shares cancelled from the sell order at 10.02
    assert marked(messages, book) == [5]


@pytest.mark.parametrize(
    ("row", "column", "value"),
    [
        # Rows 4 and 9 are orders that join out of sight, and row 7 is a hidden trade: in all
        # three the book rightly stays as it was, so only the message itself can give the row away.
        (4, "size", 0),  # an order of no shares
        (4, "size", -400),
        (9, "price", 0),  # an order at no price
        (9, "direction", 0),  # an order that is neither a buy nor a sell
        (7, "event", 8),  # an event type that does not exist
        (7, "event", 0),
        # Row 6 executes the 220 shares at 10.02, and the book shows the level gone.
        (6, "size", 221),  # one share more than was there
    ],
)
def test_an_impossible_message_is_marked_whatever_the_book_shows(row: int, column: str, value: int) -> None:
    messages, book = tables(SOUND)
    messages.loc[row, column] = value
    assert marked(messages, book) == [row]


def test_an_event_of_no_shares_is_marked_even_at_a_visible_level() -> None:
    start = SOUND[:4]  # the asks are 10.02 x 250 and 10.03 x 300
    unchanged = start[-1][1]
    for message in ((NEW, 0, 100_200, SELL), (PARTIAL, 0, 100_200, SELL)):
        assert marked(*tables([*start, (message, unchanged)])) == [4]


@pytest.mark.parametrize(
    ("message", "second_level"),
    [
        # A sell order priced at the mark of an empty ask place, and a buy order at the mark of an empty bid place.
        ((NEW, 100, NA, SELL), (NA, 100, NB, 0)),
        ((NEW, 100, NB, BUY), (NA, 0, NB, 100)),
        ((DELETE, 100, NA, SELL), (NA, 0, NB, 0)),
        ((EXECUTION, 100, NB, BUY), (NA, 0, NB, 0)),
    ],
)
def test_an_order_priced_at_the_mark_of_an_empty_place_is_marked(
    message: tuple[int, int, int, int], second_level: tuple[int, int, int, int]
) -> None:
    start = SOUND[:3]  # one ask level, 10.02 x 250, and one bid level, 10.00 x 100: each side has a free place
    best = start[-1][1][:4]
    # No book can explain such an order: not one that shows its shares in the free place, and not an unchanged one.
    assert marked(*tables([*start, (message, (*best, *second_level))])) == [3]
    assert marked(*tables([*start, (message, (*best, NA, 0, NB, 0))])) == [3]


def test_more_shares_cannot_leave_a_level_than_it_holds() -> None:
    # After row 4 the asks are 10.02 x 250 and 10.03 x 300, with 10.05 x 400 out of sight.
    # A deletion of 301 shares at 10.03 is impossible, even if the book shows the level gone.
    gone = (100_200, 250, 100_000, 100, 100_500, 400, NB, 0)
    assert marked(*tables([*SOUND[:5], ((DELETE, 301, 100_300, SELL), gone)])) == [5]
    assert marked(*tables([*SOUND[:5], ((DELETE, 300, 100_300, SELL), gone)])) == []


def test_shares_may_leave_a_price_that_is_out_of_sight() -> None:
    # 10.05 x 400 is out of sight after row 4. Its deletion changes nothing that can be seen.
    unchanged = SOUND[4][1]
    assert marked(*tables([*SOUND[:5], ((DELETE, 400, 100_500, SELL), unchanged)])) == []


def test_a_wrong_number_in_the_last_visible_level_is_noticed() -> None:
    # The second ask level is the last one these tables show. One share too many is written there
    # in a row whose event adds that level (row 3), lies out of sight (row 4), or changes the level
    # in front of it (row 5). Each time that row is marked, and the next, which no longer follows.
    for row, expected in ((3, [3, 4]), (4, [4, 5]), (5, [5, 6])):
        messages, book = tables(SOUND)
        book.loc[row, "ask_size_2"] = 301
        assert marked(messages, book) == expected
    # Shares that join the last visible level must show there: 300 + 50 is 350, not 351.
    joined = (100_200, 250, 100_000, 100, 100_300, 350, NB, 0)
    wrong = (100_200, 250, 100_000, 100, 100_300, 351, NB, 0)
    assert marked(*tables([*SOUND[:4], ((NEW, 50, 100_300, SELL), joined)])) == []
    assert marked(*tables([*SOUND[:4], ((NEW, 50, 100_300, SELL), wrong)])) == [4]


def test_a_wrong_price_is_noticed_on_either_side() -> None:
    # Row 8 is a new best bid at 10.01. Shown at 10.005, the row is marked, and so is the next.
    messages, book = tables(SOUND)
    book.loc[8, "bid_price_1"] = 100_050
    assert marked(messages, book) == [8, 9]
    # Row 9 is a buy order, so the asks must stay as they were: a best ask of 10.025 is marked.
    messages, book = tables(SOUND)
    book.loc[9, "ask_price_1"] = 100_250
    assert marked(messages, book) == [9, 10]


def test_levels_shown_in_the_wrong_order_are_noticed_even_with_equal_sizes() -> None:
    messages, book = tables(
        [
            ((NEW, 100, 100_200, SELL), (100_200, 100, NB, 0, NA, 0, NB, 0)),
            ((NEW, 100, 100_300, SELL), (100_300, 100, NB, 0, 100_200, 100, NB, 0)),  # the two asks are swapped
        ]
    )
    assert marked(messages, book) == [1]


def test_a_hidden_trade_a_halt_or_an_auction_must_leave_the_book_alone() -> None:
    # Row 7 is a hidden trade, row 15 a halt, row 16 an auction trade. Take one share off the
    # best ask in that row alone: the row is marked, and so is the row after it (if there is
    # one), because it no longer follows from the altered row.
    for row, expected in ((7, [7, 8]), (15, [15, 16]), (16, [16])):
        messages, book = tables(SOUND)
        book.loc[row, "ask_size_1"] -= 1
        assert marked(messages, book) == expected


def test_a_level_from_out_of_sight_is_accepted_in_the_last_place() -> None:
    # In row 13 the bid at 10.00 goes, on a side whose two places were both taken. Here the
    # last place then shows 10 shares bid at 9.98, a level that no row of this table ever
    # added. The check accepts it: it looks one row back and has no memory of what went out
    # of sight earlier. (LOBSTER's tables need this: an order that joined beyond the last
    # level they show has no row.) In row 14 the level moves up.
    rows = list(SOUND)
    rows[13] = (rows[13][0], (100_400, 80, 99_900, 60, 100_500, 400, 99_800, 10))
    for row in (14, 15, 16):
        rows[row] = (rows[row][0], (100_400, 80, 99_800, 10, 100_500, 400, NB, 0))
    assert marked(*tables(rows)) == []


# After row 4 the asks are 10.02 x 250 and 10.03 x 300, both places taken, and 10.05 x 400 is
# out of sight. Row 5 here deletes all 300 shares at 10.03, the last level shown.
LAST_ASK_GOES = [*SOUND[:5], ((DELETE, 300, 100_300, SELL), (100_200, 250, 100_000, 100, 100_500, 400, NB, 0))]


@pytest.mark.parametrize(
    ("last_ask", "accepted"),
    [
        ((100_500, 400), True),  # the level that was out of sight
        ((NA, 0), True),  # nothing: the check cannot know that a level was waiting
        ((100_600, 7), True),  # another level further out, for the same reason
        ((100_300, 300), False),  # the book was not updated: the emptied level is still shown
        ((100_300, 100), False),  # the emptied level again, with another size
        ((100_250, 50), False),  # a price nearer than the emptied level: it would have been in sight before
        ((100_500, 0), False),  # a level with no shares
        ((100_500, -5), False),
        ((NA, 50), False),  # shares at no price
    ],
)
def test_what_the_last_place_may_show_once_a_level_has_emptied(last_ask: tuple[int, int], accepted: bool) -> None:
    rows = list(LAST_ASK_GOES)
    rows[5] = (rows[5][0], (100_200, 250, 100_000, 100, *last_ask, NB, 0))
    assert marked(*tables(rows)) == ([] if accepted else [5])


@pytest.mark.parametrize(
    ("last_bid", "accepted"),
    [
        # After row 9 the bids are 10.01 x 70 and 10.00 x 100, with 9.99 x 60 out of sight.
        # Row 10 deletes the 70 shares at 10.01, so 10.00 moves up and the last place is open.
        ((99_900, 60), True),  # the level that was out of sight
        ((NB, 0), True),
        ((100_050, 5), False),  # a better price than 10.00: it would have been in sight before
        ((100_000, 100), False),  # 10.00 again
        ((99_900, 0), False),  # a level with no shares
        ((NB, 5), False),  # shares at no price
        ((0, 10), False),  # a bid at no price
        ((-5, 10), False),  # a bid below nothing
    ],
)
def test_the_same_holds_on_the_bid_side(last_bid: tuple[int, int], accepted: bool) -> None:
    rows = list(SOUND[:11])
    rows[10] = (rows[10][0], (100_300, 300, 100_000, 100, 100_500, 400, *last_bid))
    assert marked(*tables(rows)) == ([] if accepted else [10])


def test_nothing_can_come_into_sight_on_a_side_that_was_not_full() -> None:
    # Before row 14 the bid side shows one level and an empty place: nothing is waiting out of sight.
    # So once the bid at 9.99 goes, the side must be empty: a level may show in neither place.
    messages, book = tables(SOUND)
    book.loc[14:, ["bid_price_1", "bid_size_1"]] = [99_800, 10]
    assert marked(messages, book) == [14]
    messages, book = tables(SOUND)
    book.loc[14:, ["bid_price_2", "bid_size_2"]] = [99_800, 10]
    assert marked(messages, book) == [14]


def test_the_first_row_is_checked_only_if_the_book_is_known_to_start_empty() -> None:
    # Cut off the first three rows: the table now begins with two orders already resting.
    messages, book = tables(SOUND[3:])
    assert marked(messages, book, starts_empty=False) == []
    assert marked(messages, book, starts_empty=True) == [0]
    # A sound table is explained from its first row on.
    assert marked(*tables(SOUND), starts_empty=True) == []
    # If the book is not known to start empty, nothing is claimed about the first row.
    messages, book = tables(SOUND)
    messages.loc[0, "size"] = 999
    assert marked(messages, book, starts_empty=False) == []
    assert marked(messages, book, starts_empty=True) == [0]


@pytest.mark.parametrize("chunk_rows", [1, 2, 5, 16, 17, 1000])
def test_working_in_pieces_gives_the_same_answer(chunk_rows: int) -> None:
    messages, book = tables(SOUND)
    assert not rows_not_explained(messages, book, True, chunk_rows).any()
    book.loc[5, "ask_size_1"] = 221
    book.loc[9, "ask_size_1"] = 301
    assert np.flatnonzero(rows_not_explained(messages, book, True, chunk_rows)).tolist() == [5, 6, 9, 10]


def test_row_by_row_refuses_tables_of_different_lengths() -> None:
    messages, book = tables(SOUND)
    with pytest.raises(ValueError, match="16 message rows but 17 order book rows"):
        rows_not_explained(messages.iloc[:16], book, True)


# --- the counts over a stretch of the day -----------------------------------


def checks_between(
    messages: pd.DataFrame,
    book: pd.DataFrame,
    first_second: int,
    end_second: int,
    not_explained: list[bool] | None,
    tick: int = 100,  # one cent
) -> dict[str, int]:
    flags = np.zeros(len(messages), dtype=bool) if not_explained is None else np.array(not_explained)
    return check_rows(
        messages, book, TEN_O_CLOCK + first_second * SECOND, TEN_O_CLOCK + end_second * SECOND, flags, tick
    )


def test_the_checks_count_only_the_rows_inside_the_stretch() -> None:
    messages, book = tables(SOUND)
    # Rows 2 to 13: their times are 10:00:02 up to 10:00:13, and the end, 10:00:14, is left out.
    assert checks_between(messages, book, 2, 14, None) == {
        "rows": 12,
        "times_out_of_order_in_whole_table": 0,
        "executions": 1,  # row 6
        "executions_at_best": 1,  # at 10.02, the best ask in row 5
        "executions_with_no_row_before": 0,
        "executions_marked_not_printable": 0,
        "executions_straight_after_one_on_the_other_side": 0,
        "rows_crossed": 0,
        "rows_locked": 0,
        "rows_without_bid": 0,
        "rows_without_ask": 0,
        "rows_with_levels_out_of_order": 0,
        "rows_with_bad_sizes": 0,
        # A second level on BOTH sides exists in rows 8 to 12 only: 12 - 5 = 7.
        "rows_without_level_2": 7,
        "rows_with_best_quote_off_the_tick": 0,
        "rows_not_explained_by_their_event": 0,
        "order_events_that_change_no_visible_level": 2,  # rows 4 and 9
    }
    whole_day = checks_between(messages, book, -36_000, 50_400, None)  # midnight to midnight
    assert whole_day["rows"] == 17
    assert whole_day["rows_without_ask"] == 1  # row 0
    assert whole_day["rows_without_bid"] == 3  # rows 14, 15 and 16
    assert whole_day["rows_without_level_2"] == 12  # all but rows 8 to 12
    # An empty stretch counts nothing.
    assert set(checks_between(messages, book, 100, 200, None).values()) == {0}


def test_rows_marked_by_the_row_by_row_check_are_counted_inside_the_stretch() -> None:
    messages, book = tables(SOUND)
    flags = [False] * 17
    for row in (1, 5, 6, 14):
        flags[row] = True
    assert checks_between(messages, book, 2, 14, flags)["rows_not_explained_by_their_event"] == 2  # rows 5 and 6
    assert checks_between(messages, book, 0, 17, flags)["rows_not_explained_by_their_event"] == 4


def test_order_events_out_of_sight_are_counted() -> None:
    messages, book = tables(SOUND)
    # The book is the same as in the row before in rows 4 and 9 (orders that join out of sight),
    # 7 (a hidden trade), 15 (a halt) and 16 (an auction trade). The first row has no row before it.
    assert np.flatnonzero(same_as_row_before(book)).tolist() == [4, 7, 9, 15, 16]
    # Only the first two are order events. The hidden trade, the halt and the auction are not.
    assert checks_between(messages, book, 0, 17, None)["order_events_that_change_no_visible_level"] == 2
    assert checks_between(messages, book, 5, 17, None)["order_events_that_change_no_visible_level"] == 1  # row 9
    assert checks_between(messages, book, 10, 17, None)["order_events_that_change_no_visible_level"] == 0
    # A first row that repeats nothing: a table of one row, and a table of none.
    assert same_as_row_before(book.iloc[:1]).tolist() == [False]
    assert same_as_row_before(book.iloc[:0]).tolist() == []
    # One number changed anywhere in the row is enough for it to count as changed.
    book.loc[4, "bid_size_2"] = 1
    assert np.flatnonzero(same_as_row_before(book)).tolist() == [7, 9, 15, 16]


def test_crossed_locked_and_off_tick_rows_are_counted() -> None:
    hidden = (HIDDEN, 1, 100_100, 0)
    messages, book = tables(
        [
            (hidden, (100_200, 100, 100_000, 100)),  # 0: an ordinary book, 10.00 bid and 10.02 offered
            (hidden, (100_000, 100, 100_000, 100)),  # 1: locked, the bid equals the ask
            (hidden, (99_900, 100, 100_000, 100)),  # 2: crossed, the bid is above the ask
            (hidden, (100_150, 100, 100_000, 100)),  # 3: the ask is at 10.015
            (hidden, (100_200, 100, 100_001, 100)),  # 4: the bid is at 10.0001
            (hidden, (100_200, 0, 100_000, -5)),  # 5: a level with no shares, and one with fewer than none
            (hidden, (99_800, 100, 100_000, 100)),  # 6: crossed again
        ]
    )
    checks = checks_between(messages, book, 0, 7, None)
    assert (checks["rows_crossed"], checks["rows_locked"]) == (2, 1)
    assert checks["rows_with_best_quote_off_the_tick"] == 2
    assert checks["rows_with_bad_sizes"] == 1
    assert checks["rows_without_level_1"] == 0
    # With a tick of half a cent, 10.015 is on the tick and 10.0001 is not.
    assert checks_between(messages, book, 0, 7, None, tick=50)["rows_with_best_quote_off_the_tick"] == 1
    # The same faults outside the stretch are not counted.
    outside = checks_between(messages, book, 0, 1, None)
    assert (outside["rows"], outside["rows_crossed"], outside["rows_locked"]) == (1, 0, 0)
    assert (outside["rows_with_best_quote_off_the_tick"], outside["rows_with_bad_sizes"]) == (0, 0)


def test_levels_out_of_order_are_counted() -> None:
    hidden = (HIDDEN, 1, 100_100, 0)
    messages, book = tables(
        [
            (hidden, (100_200, 100, 100_000, 100, 100_300, 100, 99_900, 100)),  # in order
            (hidden, (100_300, 100, 100_000, 100, 100_200, 100, 99_900, 100)),  # the asks fall
            (hidden, (100_200, 100, 99_900, 100, 100_300, 100, 100_000, 100)),  # the bids rise
            (hidden, (NA, 0, 100_000, 100, 100_300, 100, 99_900, 100)),  # a level behind an empty place
        ]
    )
    assert checks_between(messages, book, 0, 4, None)["rows_with_levels_out_of_order"] == 3
    # Only the rows inside the stretch are counted: row 0 alone, then rows 1 and 2.
    assert checks_between(messages, book, 0, 1, None)["rows_with_levels_out_of_order"] == 0
    assert checks_between(messages, book, 1, 3, None)["rows_with_levels_out_of_order"] == 2


def test_the_fifth_level_and_the_deepest_level_are_both_looked_at() -> None:
    # Six levels a side: asks from 10.02 upwards and bids from 10.00 downwards, a cent apart.
    def row(asks_shown: int, bids_shown: int) -> list[int]:
        values: list[int] = []
        for level in range(6):
            values += [100_200 + 100 * level, 100] if level < asks_shown else [NA, 0]
            values += [100_000 - 100 * level, 100] if level < bids_shown else [NB, 0]
        return values

    # A full book, then one without its sixth ask, then one without its fifth and sixth bids.
    book = pd.DataFrame([row(6, 6), row(5, 6), row(6, 4)], columns=book_columns(6))
    messages, _ = tables([((HIDDEN, 1, 100_100, 0), (100_200, 100, 100_000, 100))] * 3)
    checks = checks_between(messages, book, 0, 3, None)
    assert (checks["rows_without_level_5"], checks["rows_without_level_6"]) == (1, 2)
    assert "rows_without_level_2" not in checks


def test_an_execution_is_compared_with_the_best_price_just_before_it() -> None:
    messages, book = tables(
        [
            ((NEW, 100, 100_300, SELL), (100_200, 100, 100_000, 100, 100_300, 100, NB, 0)),
            # 100 shares trade at 10.03 while 10.02 is on offer: not at the best price.
            ((EXECUTION, 100, 100_300, SELL), (100_200, 100, 100_000, 100, NA, 0, NB, 0)),
            # 50 shares of the bid at 10.00 trade: that is the best bid.
            ((EXECUTION, 50, 100_000, BUY), (100_200, 100, 100_000, 50, NA, 0, NB, 0)),
            # A hidden trade at a price inside the quote is not an execution of a displayed order.
            ((HIDDEN, 10, 100_100, 0), (100_200, 100, 100_000, 50, NA, 0, NB, 0)),
        ]
    )
    checks = checks_between(messages, book, 0, 4, None)
    assert (checks["executions"], checks["executions_at_best"], checks["executions_with_no_row_before"]) == (2, 1, 0)


def test_an_execution_away_from_the_best_bid_is_not_counted_as_at_the_best() -> None:
    messages, book = tables(
        [
            ((NEW, 100, 99_900, BUY), (100_200, 100, 100_000, 100, NA, 0, 99_900, 100)),
            # 100 shares bid at 9.99 trade while 10.00 is bid: not at the best price.
            ((EXECUTION, 100, 99_900, BUY), (100_200, 100, 100_000, 100, NA, 0, NB, 0)),
        ]
    )
    checks = checks_between(messages, book, 0, 2, None)
    assert (checks["executions"], checks["executions_at_best"]) == (1, 0)


def test_an_execution_with_no_side_is_never_at_the_best_price() -> None:
    for price in (100_200, 100_000):  # the best ask, then the best bid
        messages, book = tables(
            [
                ((HIDDEN, 1, 100_100, 0), (100_200, 100, 100_000, 100)),
                ((EXECUTION, 10, price, 0), (100_200, 100, 100_000, 100)),
            ]
        )
        checks = checks_between(messages, book, 0, 2, None)
        assert (checks["executions"], checks["executions_at_best"]) == (1, 0)


def test_a_trade_listed_twice_is_counted_by_its_mark_and_by_how_it_looks() -> None:
    messages, book = tables(
        [
            ((NEW, 100, 100_000, BUY), (100_100, 300, 100_000, 100)),  # 0
            # The sell order displayed at 10.01 sells 40 shares at 10.00 to the buy order there:
            # two executions at one instant, on opposite sides, the first marked as not a trade of its own.
            ((EXECUTION, 40, 100_100, SELL), (100_100, 260, 100_000, 100)),  # 1
            ((EXECUTION, 40, 100_000, BUY), (100_100, 260, 100_000, 60)),  # 2
            # Two executions at one instant on the same side are two trades.
            ((EXECUTION, 10, 100_000, BUY), (100_100, 260, 100_000, 50)),  # 3
            ((EXECUTION, 10, 100_000, BUY), (100_100, 260, 100_000, 40)),  # 4
            # An execution on the other side a second later is another trade.
            ((EXECUTION, 60, 100_100, SELL), (100_100, 200, 100_000, 40)),  # 5
            # A hidden trade, and an execution at the same instant: only one of the two is an execution.
            ((HIDDEN, 5, 100_050, 0), (100_100, 200, 100_000, 40)),  # 6
            ((EXECUTION, 5, 100_000, BUY), (100_100, 200, 100_000, 35)),  # 7
        ]
    )
    messages.loc[1, "printable"] = 0
    for row, earlier_row in ((2, 1), (4, 3), (7, 6)):
        messages.loc[row, "time_ns"] = messages.loc[earlier_row, "time_ns"]
    checks = checks_between(messages, book, 0, 8, None)
    assert checks["executions"] == 6
    assert checks["executions_marked_not_printable"] == 1  # row 1
    assert checks["executions_straight_after_one_on_the_other_side"] == 1  # row 2
    # Only rows inside the stretch are counted.
    later = checks_between(messages, book, 3, 8, None)
    assert later["executions_marked_not_printable"] == 0
    assert later["executions_straight_after_one_on_the_other_side"] == 0
    # Two executions that name no side are not "on opposite sides".
    messages.loc[[1, 2], "direction"] = 0
    assert checks_between(messages, book, 0, 8, None)["executions_straight_after_one_on_the_other_side"] == 0


def test_only_executions_are_counted_as_marked_not_printable() -> None:
    messages, book = tables(SOUND)
    # Row 5 is a partial cancellation and row 7 a hidden trade. Neither is an execution, whatever its mark says.
    messages.loc[[5, 7], "printable"] = 0
    assert checks_between(messages, book, 0, 17, None)["executions_marked_not_printable"] == 0
    messages.loc[6, "printable"] = 0  # row 6 is the execution
    assert checks_between(messages, book, 0, 17, None)["executions_marked_not_printable"] == 1


def test_one_order_trading_with_two_is_counted_at_every_change_of_side() -> None:
    messages, book = tables(
        [
            ((NEW, 100, 100_000, BUY), (100_100, 300, 100_000, 100)),  # 0
            # The sell order displayed at 10.01 sells 40 shares at 10.00 to each of two buy orders
            # there. Each trade takes two rows, the first of them marked, and all four share one instant.
            ((EXECUTION, 40, 100_100, SELL), (100_100, 260, 100_000, 100)),  # 1
            ((EXECUTION, 40, 100_000, BUY), (100_100, 260, 100_000, 60)),  # 2
            ((EXECUTION, 40, 100_100, SELL), (100_100, 220, 100_000, 60)),  # 3
            ((EXECUTION, 40, 100_000, BUY), (100_100, 220, 100_000, 20)),  # 4
        ]
    )
    messages.loc[[1, 3], "printable"] = 0
    messages.loc[[2, 3, 4], "time_ns"] = messages.loc[1, "time_ns"]
    checks = checks_between(messages, book, 0, 5, None)
    assert checks["executions_marked_not_printable"] == 2  # rows 1 and 3: two trades
    # Rows 2, 3 and 4 each follow an execution on the other side, so the second count is 3, not 2.
    assert checks["executions_straight_after_one_on_the_other_side"] == 3


def test_an_execution_in_the_first_row_has_nothing_to_be_compared_with() -> None:
    messages, book = tables(
        [
            ((EXECUTION, 50, 100_000, BUY), (100_200, 100, 100_000, 50, NA, 0, NB, 0)),
            ((EXECUTION, 50, 100_000, BUY), (100_200, 100, NB, 0, NA, 0, NB, 0)),
        ]
    )
    checks = checks_between(messages, book, 0, 2, None)
    assert (checks["executions"], checks["executions_at_best"], checks["executions_with_no_row_before"]) == (2, 1, 1)
    # Leave the first row out of the stretch, and nothing is left unchecked.
    later = checks_between(messages, book, 1, 2, None)
    assert (later["executions"], later["executions_at_best"], later["executions_with_no_row_before"]) == (1, 1, 0)


def test_time_running_backwards_is_counted_wherever_it_happens() -> None:
    messages, book = tables(SOUND)
    messages.loc[15, "time_ns"] = TEN_O_CLOCK  # row 15 is stamped earlier than row 14
    assert checks_between(messages, book, 2, 5, None)["times_out_of_order_in_whole_table"] == 1


def test_two_rows_with_the_same_time_are_in_order() -> None:
    messages, book = tables(SOUND)
    messages.loc[3, "time_ns"] = messages.loc[2, "time_ns"]
    assert checks_between(messages, book, 0, 17, None)["times_out_of_order_in_whole_table"] == 0


def test_the_checks_refuse_tables_of_different_lengths() -> None:
    messages, book = tables(SOUND)
    flags = np.zeros(17, dtype=bool)
    with pytest.raises(ValueError, match="16 message rows, 17 order book rows, 17 row-by-row results"):
        check_rows(messages.iloc[:16], book, 0, 1, flags, 100)
    with pytest.raises(ValueError, match="17 message rows, 17 order book rows, 3 row-by-row results"):
        check_rows(messages, book, 0, 1, flags[:3], 100)
