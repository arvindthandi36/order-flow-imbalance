"""The book builder, checked against a sequence of messages worked out by hand."""

from __future__ import annotations

from pathlib import Path

import pytest

import messages as make
from ofi import itch
from ofi.book import EMPTY_ASK_PRICE as NO_ASK
from ofi.book import EMPTY_BID_PRICE as NO_BID
from ofi.build import (
    CROSS,
    DELETE,
    EXECUTION,
    HIDDEN_EXECUTION,
    MESSAGE_COLUMNS,
    NEW_ORDER,
    PARTIAL_CANCEL,
    TRADING_ACTION,
    BookBuilder,
    book_columns,
    build_from_file,
    when_sent,
)

# Prices in 1/10,000 dollar.
P1000, P1001, P1002, P1003 = 100_000, 100_100, 100_200, 100_300  # $10.00 ... $10.03
T0 = 36_000 * 10**9  # 10:00:00 in nanoseconds after midnight
SECOND = 10**9


def t(n: int) -> int:
    """The time of the n-th message: n seconds after 10:00:00."""
    return T0 + n * SECOND


# Character codes of the ITCH message type letters, as stored in the last column.
A, F, E, C, X, D, U, P, Q, H = (ord(letter) for letter in "AFECXDUPQH")


# The hand-worked example. Twelve messages for an imaginary stock "TEST".
# After each message the book is written as  asks | bids  (best level first).
HAND_WORKED: list[bytes] = [
    #  1. Add     order 1: BUY  100 @ 10.00      asks: -                 | bids: 10.00 x100
    make.add(t(1), 1, b"B", 100, P1000),
    #  2. Add     order 2: SELL 200 @ 10.02      asks: 10.02 x200        | bids: 10.00 x100
    make.add(t(2), 2, b"S", 200, P1002),
    #  3. Add (with market participant name) order 3: BUY 50 @ 10.01
    #                                            asks: 10.02 x200        | bids: 10.01 x50, 10.00 x100
    make.add(t(3), 3, b"B", 50, P1001, mpid=b"MMMM"),
    #  4. Add     order 4: SELL 100 @ 10.02      asks: 10.02 x300        | bids: 10.01 x50, 10.00 x100
    make.add(t(4), 4, b"S", 100, P1002),
    #  5. Add     order 5: SELL 70 @ 10.03       asks: 10.02 x300, 10.03 x70 | (unchanged)
    make.add(t(5), 5, b"S", 70, P1003),
    #  6. Executed  order 2 for 150 (50 left)    asks: 10.02 x150, 10.03 x70
    make.executed(t(6), 2, 150),
    #  7. Cancel    40 shares of order 4 (60 left)   asks: 10.02 x110, 10.03 x70
    make.cancel(t(7), 4, 40),
    #  8. Replace   order 3 by order 6: BUY 80 @ 10.00   (two steps)
    #       8a. order 3 leaves                   bids: 10.00 x100
    #       8b. order 6 joins                    bids: 10.00 x180
    make.replace(t(8), 3, 6, 80, P1000),
    #  9. Delete    order 1                      bids: 10.00 x80
    make.delete(t(9), 1),
    # 10. Executed with price: order 2 for its last 50   asks: 10.02 x60, 10.03 x70
    make.executed_with_price(t(10), 2, 50, P1002),
    # 11. Trade against a hidden order, 30 @ 10.01       (displayed book unchanged)
    make.trade(t(11), b"B", 30, P1001),
    # 12. Executed  order 4 for its last 60      asks: 10.03 x70         | bids: 10.00 x80
    make.executed(t(12), 4, 60),
]

# Expected message table:
# time, event, order, size, price, direction, printable, message index, ITCH message type.
# (printable is 1 on every row here: no trade of this example is reported twice.)
EXPECTED_MESSAGES: list[list[int]] = [
    [t(1), NEW_ORDER, 1, 100, P1000, +1, 1, 0, A],
    [t(2), NEW_ORDER, 2, 200, P1002, -1, 1, 1, A],
    [t(3), NEW_ORDER, 3, 50, P1001, +1, 1, 2, F],
    [t(4), NEW_ORDER, 4, 100, P1002, -1, 1, 3, A],
    [t(5), NEW_ORDER, 5, 70, P1003, -1, 1, 4, A],
    [t(6), EXECUTION, 2, 150, P1002, -1, 1, 5, E],
    [t(7), PARTIAL_CANCEL, 4, 40, P1002, -1, 1, 6, X],
    [t(8), DELETE, 3, 50, P1001, +1, 1, 7, U],  # 8a
    [t(8), NEW_ORDER, 6, 80, P1000, +1, 1, 7, U],  # 8b: same message, same index
    [t(9), DELETE, 1, 100, P1000, +1, 1, 8, D],
    [t(10), EXECUTION, 2, 50, P1002, -1, 1, 9, C],
    # A hidden trade has no displayed order, and its side is not published: 0.
    [t(11), HIDDEN_EXECUTION, 0, 30, P1001, 0, 1, 10, P],
    [t(12), EXECUTION, 4, 60, P1002, -1, 1, 11, E],
]

# Expected order book table with two levels:
# ask price 1, ask size 1, bid price 1, bid size 1, ask price 2, ask size 2, bid price 2, bid size 2
EXPECTED_BOOK: list[list[int]] = [
    [NO_ASK, 0, P1000, 100, NO_ASK, 0, NO_BID, 0],  # 1
    [P1002, 200, P1000, 100, NO_ASK, 0, NO_BID, 0],  # 2
    [P1002, 200, P1001, 50, NO_ASK, 0, P1000, 100],  # 3
    [P1002, 300, P1001, 50, NO_ASK, 0, P1000, 100],  # 4
    [P1002, 300, P1001, 50, P1003, 70, P1000, 100],  # 5
    [P1002, 150, P1001, 50, P1003, 70, P1000, 100],  # 6   300 - 150
    [P1002, 110, P1001, 50, P1003, 70, P1000, 100],  # 7   150 - 40
    [P1002, 110, P1000, 100, P1003, 70, NO_BID, 0],  # 8a  the 10.01 bid level is gone
    [P1002, 110, P1000, 180, P1003, 70, NO_BID, 0],  # 8b  100 + 80
    [P1002, 110, P1000, 80, P1003, 70, NO_BID, 0],  # 9   180 - 100
    [P1002, 60, P1000, 80, P1003, 70, NO_BID, 0],  # 10  110 - 50
    [P1002, 60, P1000, 80, P1003, 70, NO_BID, 0],  # 11  unchanged
    [P1003, 70, P1000, 80, NO_ASK, 0, NO_BID, 0],  # 12  the 10.02 ask level is gone
]


def build(messages: list[bytes], levels: int = 2) -> BookBuilder:
    builder = BookBuilder("TEST", levels)
    for message in messages:
        builder.apply(message)
    return builder


def test_hand_worked_sequence_gives_the_expected_tables() -> None:
    message_table, book_table = build(HAND_WORKED).tables()

    assert list(message_table.columns) == MESSAGE_COLUMNS
    assert list(book_table.columns) == book_columns(2)
    assert message_table.to_numpy().tolist() == EXPECTED_MESSAGES
    assert book_table.to_numpy().tolist() == EXPECTED_BOOK


def test_hand_worked_sequence_leaves_the_expected_orders() -> None:
    builder = build(HAND_WORKED)
    # Only order 5 (SELL 70 @ 10.03) and order 6 (BUY 80 @ 10.00) are still waiting.
    assert builder.book.orders == {5: [-1, P1003, 70], 6: [+1, P1000, 80]}

    report = builder.report()
    assert report["itch_messages"] == 12
    assert report["events"] == 13  # the replace counts twice
    assert report["itch_messages_by_type"] == {
        "A": 4, "C": 1, "D": 1, "E": 2, "F": 1, "P": 1, "U": 1, "X": 1,
    }  # fmt: skip
    assert report["messages_that_did_not_fit_the_book"] == {}
    assert report["orders_left_in_book"] == 2
    assert report["shares_left_bid"] == 80
    assert report["shares_left_ask"] == 70


def test_shares_are_conserved_in_the_hand_worked_sequence() -> None:
    # Shares added minus shares removed must equal the shares still waiting.
    message_table, _ = build(HAND_WORKED).tables()
    added = message_table[message_table["event"] == NEW_ORDER]
    removed = message_table[message_table["event"].isin([PARTIAL_CANCEL, DELETE, EXECUTION])]
    for direction, still_waiting in [(+1, 80), (-1, 70)]:
        shares_in = int(added.loc[added["direction"] == direction, "size"].sum())
        shares_out = int(removed.loc[removed["direction"] == direction, "size"].sum())
        assert shares_in - shares_out == still_waiting
    # Buys: 100 + 50 + 80 = 230 in, 50 + 100 = 150 out.  Sells: 370 in, 150 + 40 + 50 + 60 = 300 out.


def test_messages_that_do_not_fit_are_counted_and_skipped() -> None:
    builder = build(
        [
            make.add(t(1), 1, b"B", 100, P1000),
            make.executed(t(2), 99, 10),  # order 99 was never added
            make.delete(t(3), 99),
            make.cancel(t(4), 1, 500),  # order 1 only has 100 shares
            make.replace(t(5), 98, 2, 10, P1000),  # order 98 was never added
            make.add(t(6), 1, b"B", 100, P1000),  # order 1 already exists
        ]
    )
    message_table, book_table = builder.tables()
    assert builder.report()["messages_that_did_not_fit_the_book"] == {
        "BadShares": 1,
        "DuplicateOrder": 1,
        "UnknownOrder": 3,
    }
    # Only the first message produced an event, and the book still shows it alone.
    assert message_table.to_numpy().tolist() == [[t(1), NEW_ORDER, 1, 100, P1000, +1, 1, 0, A]]
    assert book_table.to_numpy().tolist() == [[NO_ASK, 0, P1000, 100, NO_ASK, 0, NO_BID, 0]]


def test_a_replace_that_does_not_fit_changes_nothing() -> None:
    builder = build(
        [
            make.add(t(1), 1, b"B", 100, P1000),
            make.add(t(2), 2, b"B", 50, P1001),
            make.replace(t(3), 1, 2, 70, P1002),  # the new reference, 2, is already in use
            make.replace(t(4), 1, 3, 0, P1002),  # a new order of 0 shares
        ]
    )
    message_table, book_table = builder.tables()
    assert builder.report()["messages_that_did_not_fit_the_book"] == {"BadShares": 1, "DuplicateOrder": 1}
    # Order 1 was NOT removed: neither half of either replace was applied.
    assert builder.book.orders == {1: [+1, P1000, 100], 2: [+1, P1001, 50]}
    assert len(message_table) == len(book_table) == 2
    assert book_table.to_numpy().tolist()[-1] == [NO_ASK, 0, P1001, 50, NO_ASK, 0, P1000, 100]


def test_cross_and_trading_action_are_recorded_without_touching_the_book() -> None:
    builder = build(
        [
            make.trading_action(t(0), "TEST", b"T"),
            make.add(t(1), 1, b"B", 100, P1000),
            make.cross(t(2), 5_000, P1001, b"O"),
            make.other(b"L"),  # a message type the project does not decode: counted, otherwise ignored
        ],
        levels=1,
    )
    message_table, book_table = builder.tables()
    assert message_table.to_numpy().tolist() == [
        [t(0), TRADING_ACTION, 0, 0, 0, 0, 1, 0, H],
        [t(1), NEW_ORDER, 1, 100, P1000, +1, 1, 1, A],
        [t(2), CROSS, 0, 5_000, P1001, 0, 1, 2, Q],
    ]
    assert book_table.to_numpy().tolist() == [
        [NO_ASK, 0, NO_BID, 0],
        [NO_ASK, 0, P1000, 100],
        [NO_ASK, 0, P1000, 100],
    ]
    report = builder.report()
    assert report["itch_messages"] == 4
    assert report["trading_actions"] == [{"time_ns": t(0), "state": "T", "reason": ""}]
    assert report["crosses"] == [{"time_ns": t(2), "type": "O", "shares": 5_000, "price": P1001}]


def test_imbalance_messages_are_timed_by_auction_and_make_no_rows() -> None:
    builder = build(
        [
            make.add(t(1), 1, b"B", 100, P1000),
            # Four before the opening auction, 1.1, then 0.8, then 2.1 seconds apart ...
            make.imbalance(t(2), b"O"),
            make.imbalance(t(2) + 1_100_000_000, b"O"),
            make.imbalance(t(2) + 1_900_000_000, b"O"),
            make.imbalance(t(6), b"O"),
            # ... and one before the closing auction.
            make.imbalance(t(9), b"C"),
        ],
        levels=1,
    )
    message_table, book_table = builder.tables()
    # Only the order made a row: the book did not change after it.
    assert message_table.to_numpy().tolist() == [[t(1), NEW_ORDER, 1, 100, P1000, +1, 1, 0, A]]
    assert book_table.to_numpy().tolist() == [[NO_ASK, 0, P1000, 100]]
    report = builder.report()
    assert report["itch_messages"] == 6
    assert report["itch_messages_by_type"] == {"A": 1, "I": 5}
    assert report["auction_imbalance_messages"] == {
        "C": {"messages": 1, "first_time_ns": t(9), "last_time_ns": t(9), "gaps_to_the_nearest_second": {}},
        "O": {
            "messages": 4,
            "first_time_ns": t(2),
            "last_time_ns": t(6),
            "gaps_to_the_nearest_second": {"1": 2, "2": 1},
        },
    }


def test_a_day_with_no_imbalance_messages_reports_none() -> None:
    assert build(HAND_WORKED).report()["auction_imbalance_messages"] == {}


def test_when_sent_counts_the_gaps_between_neighbours_to_the_nearest_second() -> None:
    # Gaps of 1.1 s, 0.8 s and 2.1 s: two of about one second, one of about two.
    times = [0, 1_100_000_000, 1_900_000_000, 4_000_000_000]
    assert when_sent(times) == {
        "messages": 4,
        "first_time_ns": 0,
        "last_time_ns": 4_000_000_000,
        "gaps_to_the_nearest_second": {"1": 2, "2": 1},
    }
    # Exactly half a second rounds up, a nanosecond less rounds down, and gaps
    # are listed in order of size (10 after 2, not before it as text would sort).
    times = [0, 500_000_000, 999_999_999, 10_999_999_999, 12_999_999_999]
    assert when_sent(times)["gaps_to_the_nearest_second"] == {"0": 1, "1": 1, "2": 1, "10": 1}
    assert list(when_sent(times)["gaps_to_the_nearest_second"]) == ["0", "1", "2", "10"]
    assert when_sent([7]) == {
        "messages": 1,
        "first_time_ns": 7,
        "last_time_ns": 7,
        "gaps_to_the_nearest_second": {},
    }
    with pytest.raises(ValueError, match="no messages"):
        when_sent([])


def test_executed_with_price_counts_prints_away_from_the_order_price() -> None:
    builder = build(
        [
            make.add(t(1), 1, b"S", 100, P1002),
            make.executed_with_price(t(2), 1, 30, P1001, printable=b"Y"),  # traded at 10.01, not at its 10.02
            make.executed_with_price(t(3), 1, 30, P1001, printable=b"Y"),  # and again
            make.executed_with_price(t(4), 1, 40, P1002, printable=b"N"),  # at its own price, not printable
        ],
        levels=1,
    )
    message_table, book_table = builder.tables()
    # Each event carries the order's own price level (10.02), where the book
    # changed, whatever price the trade itself was done at.
    assert message_table["price"].tolist() == [P1002, P1002, P1002, P1002]
    assert book_table["ask_size_1"].tolist() == [100, 70, 40, 0]
    # The mark travels with the row: 1 for the new order and the printable trades, 0 for the last.
    assert message_table["printable"].tolist() == [1, 1, 1, 0]
    # Two different counts, so that the two counters cannot be mixed up:
    # two trades at another price (both printable), one non-printable trade
    # (at the order's own price).
    report = builder.report()
    assert report["executions_with_price_at_another_price"] == 2
    assert report["executions_with_price_not_printable"] == 1


@pytest.mark.parametrize(
    "message",
    [
        make.add(t(1), 1, b"B", 100, P1000, ticker="OTHR"),
        make.add(t(1), 1, b"B", 100, P1000, ticker="OTHR", mpid=b"MMMM"),
        make.trade(t(1), b"B", 30, P1001, ticker="OTHR"),
        make.cross(t(1), 5_000, P1001, b"O", ticker="OTHR"),
        make.trading_action(t(1), "OTHR", b"T"),
        make.imbalance(t(1), b"O", ticker="OTHR"),
    ],
)
def test_a_message_that_names_another_stock_stops_the_build(message: bytes) -> None:
    # Every message type that carries a ticker is checked against the book's own.
    builder = BookBuilder("TEST", 1)
    with pytest.raises(ValueError, match="reached the book of TEST"):
        builder.apply(message)


def test_an_unknown_buy_sell_letter_stops_the_build() -> None:
    # The specification allows only "B" and "S". Anything else means the file
    # is not being read correctly, and guessing a side would hide that.
    builder = BookBuilder("TEST", 1)
    with pytest.raises(ValueError, match="unknown buy/sell indicator"):
        builder.apply(make.add(t(1), 1, b"X", 100, P1000))


def test_a_trade_between_two_displayed_orders_makes_two_rows_and_one_is_marked() -> None:
    # 10.00 is bid and 10.01 offered. The sell order displayed at 10.01 sells 40 shares at 10.00
    # to the buy order displayed there. Nasdaq reports this one trade twice at the same instant:
    # for the sell order (with the trade price, marked not printable) and for the buy order.
    builder = build(
        [
            make.add(t(1), 1, b"B", 100, P1000),
            make.add(t(2), 2, b"S", 300, P1001),
            make.executed_with_price(t(3), 2, 40, P1000, printable=b"N"),
            make.executed(t(3), 1, 40),
        ],
        levels=1,
    )
    message_table, book_table = builder.tables()
    assert message_table[["event", "order_id", "size", "direction", "printable"]].to_numpy().tolist() == [
        [NEW_ORDER, 1, 100, +1, 1],
        [NEW_ORDER, 2, 300, -1, 1],
        [EXECUTION, 2, 40, -1, 0],  # the sell order's shares leave the book: not a second trade
        [EXECUTION, 1, 40, +1, 1],  # the trade
    ]
    # The book loses the 40 shares on both sides, one row after the other.
    assert book_table.to_numpy().tolist() == [
        [NO_ASK, 0, P1000, 100],
        [P1001, 300, P1000, 100],
        [P1001, 260, P1000, 100],
        [P1001, 260, P1000, 60],
    ]
    assert builder.report()["executions_with_price_not_printable"] == 1


def test_an_unknown_printable_letter_stops_the_build() -> None:
    # The specification allows only "Y" and "N". Guessing would decide whether a trade is counted.
    builder = BookBuilder("TEST", 1)
    builder.apply(make.add(t(1), 1, b"S", 100, P1002))
    with pytest.raises(ValueError, match="unknown printable indicator"):
        builder.apply(make.executed_with_price(t(2), 1, 30, P1002, printable=b"?"))
    assert builder.book.orders == {1: [-1, P1002, 100]}  # the refused message changed nothing


def test_a_number_too_large_for_the_tables_stops_the_build() -> None:
    # An order reference number is an 8-byte field, so it can be as large as
    # 2**64 - 1. The tables hold signed 64-bit integers, which stop at 2**63 - 1.
    builder = BookBuilder("TEST", 1)
    builder.apply(make.add(t(1), 2**63 - 1, b"B", 100, P1000))  # the largest that fits
    with pytest.raises(OverflowError):
        builder.apply(make.add(t(2), 2**63, b"B", 100, P1000))


def test_build_from_file_reads_a_file_of_framed_messages(tmp_path: Path) -> None:
    path = tmp_path / "TEST.itch"
    path.write_bytes(b"".join(itch.frame(message) for message in HAND_WORKED))
    message_table, book_table = build_from_file(path, "TEST", levels=2).tables()
    assert message_table.to_numpy().tolist() == EXPECTED_MESSAGES
    assert book_table.to_numpy().tolist() == EXPECTED_BOOK
