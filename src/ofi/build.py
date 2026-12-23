"""Rebuild a stock's order book from its ITCH messages.

The result is two tables with one row per event, laid out like the message and
order book files of LOBSTER (the academic service that publishes Nasdaq books
rebuilt from this same feed):

* the message table says what happened: time, event type, order, size, price, side;
* the order book table gives the best prices and sizes on each side straight
  AFTER that event.

Row i of one table belongs with row i of the other.

One ITCH message makes one row, with one exception. A Replace message swaps
an order for a new one, which is two changes to the book, so it makes two
rows: the old order's deletion, then the new order. Both rows carry the same
time and the same message_index. The book shown on the first of them (old
order gone, new order not yet in) never existed at Nasdaq, where the swap is
a single step. Anything that asks "what did the market look like after this
message?" must therefore read the LAST row of each message_index.

A trade can also make two rows. Nasdaq marks an execution message
"non-printable" when another message already reports the trade: the marked
message must not be listed or counted as a trade a second time. The marked
row is kept here, because the order did trade and the book changes, and the
mark is carried in the column `printable`: 0 on the marked row, 1 on every
other row. On 27 March 2019 the five stocks have 247 marked rows, of three
kinds. In each, the next row has the same time and reports the trade.

* 235: a displayed order traded against a displayed order waiting on the
  other side, at that order's price, which was the best price of its side.
  Both leave the book and Nasdaq sends an execution message for each, with
  one match number. The next row is the other order's execution.
* 10: a displayed order traded against a hidden order. The next row is the
  hidden order's trade (event 5). All ten were made halfway between the best
  bid and the best ask. That is what was seen on this day, not a rule of the
  feed.
* 2: after 16:00, a displayed order was filled in the closing auction, at
  the auction's price. The next row is the auction trade (event 6).

So anything that counts trades or traded shares must not count a marked row
as one more trade. In the second kind the marked row is still the only one
that says a displayed order traded: ofi.days.trades_with_displayed_orders
counts it for that reason.

Messages that say nothing about orders or trades make no row. One kind of
them is still noted: the auction-imbalance messages that Nasdaq sends before
the opening and the closing auction. The report says when they were sent,
because the minutes before the close in which they are sent are one reason
why the analysis leaves out the end of the session (see ofi.session).
"""

from __future__ import annotations

from array import array
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ofi import config, itch
from ofi.book import BUY, SELL, BookError, OrderBook

# Event types in the message table (the same codes as LOBSTER message files).
NEW_ORDER: int = 1  # a displayed order joins the book
PARTIAL_CANCEL: int = 2  # part of an order is cancelled
DELETE: int = 3  # an order is removed entirely
EXECUTION: int = 4  # a displayed order trades, wholly or in part
HIDDEN_EXECUTION: int = 5  # a non-displayed order trades: the displayed book is unchanged
CROSS: int = 6  # an auction trade (opening or closing cross): the displayed book is unchanged
TRADING_ACTION: int = 7  # trading in the stock is halted, paused or resumed

MESSAGE_COLUMNS: list[str] = [
    "time_ns",  # nanoseconds after midnight
    "event",  # one of the event types above
    "order_id",  # the order's reference number (0 when no displayed order is involved)
    "size",  # shares added, cancelled, deleted or traded
    "price",  # the order's price level, in 1/10,000 dollar (trade price for events 5 and 6)
    "direction",  # +1 for a buy order, -1 for a sell order, 0 when it does not apply
    "printable",  # 0 on an execution that the row beside it already reports as a trade, otherwise 1
    "message_index",  # position of the source ITCH message in the stock's stream
    "itch_type",  # the source message's type letter as a character code (65 = "A")
]


def book_columns(levels: int) -> list[str]:
    """Column names of the order book table: ask_price_1, ask_size_1, bid_price_1, ..."""
    return [
        f"{side}_{field}_{level}"
        for level in range(1, levels + 1)
        for side in ("ask", "bid")
        for field in ("price", "size")
    ]


class BookBuilder:
    """Feeds one stock's ITCH messages into an OrderBook and records every event."""

    def __init__(self, ticker: str, levels: int) -> None:
        self.ticker = ticker
        self.symbol_field = ticker.encode("ascii").ljust(8)  # as it appears in a message
        self.levels = levels
        self.book = OrderBook()
        # Rows are kept as flat lists of signed 64-bit integers ("q"), which is
        # compact and fast. Prices and share counts are 4-byte fields and always
        # fit. Two fields are 8 bytes wide and could in principle hold a number
        # of 2**63 or more: order reference numbers, and the share count of a
        # Cross Trade. Such a number would stop the build with an OverflowError;
        # it would not be stored wrongly.
        self.message_rows = array("q")  # one value per column per event
        self.book_rows = array("q")  # flat list of 64-bit integers, 4 * levels per event
        self.message_index = -1
        self.itch_type = 0
        self.message_counts: Counter[str] = Counter()
        self.problems: Counter[str] = Counter()
        self.prints_at_another_price = 0
        self.non_printable_executions = 0
        self.trading_actions: list[dict[str, Any]] = []
        self.crosses: list[dict[str, Any]] = []
        self.imbalance_times: dict[str, list[int]] = {}  # by auction: "O" opening, "C" closing

    def apply(self, message: bytes) -> None:
        """Process one ITCH message: update the book and record what happened."""
        kind = message[:1]
        self.message_index += 1
        self.itch_type = kind[0]
        self.message_counts[kind.decode("ascii")] += 1
        layout = itch.LAYOUTS.get(kind)
        if layout is None:
            return  # a message type that says nothing about orders or trades
        fields = layout.unpack(message)
        time_ns = itch.timestamp_ns(fields[3])
        book = self.book
        try:
            if kind == itch.ADD_ORDER or kind == itch.ADD_ORDER_MPID:
                reference, side_letter, shares, stock, price = fields[4:9]
                self._check_stock(stock)
                side = _side(side_letter)
                book.add(reference, side, price, shares)
                self._record(time_ns, NEW_ORDER, reference, shares, price, side)

            elif kind == itch.ORDER_DELETE:
                reference = fields[4]
                side, price, shares = book.delete(reference)
                self._record(time_ns, DELETE, reference, shares, price, side)

            elif kind == itch.ORDER_REPLACE:
                # One order is swapped for a new one with a new reference number,
                # size and price, on the same side. That is two elementary changes,
                # so it is recorded as two events: a deletion, then a new order.
                old_reference, new_reference, shares, price = fields[4:8]
                # Check the second step before taking the first, so that a
                # replace that does not fit the book changes nothing at all.
                book.check_new(new_reference, shares)
                side, old_price, old_shares = book.delete(old_reference)
                self._record(time_ns, DELETE, old_reference, old_shares, old_price, side)
                book.add(new_reference, side, price, shares)
                self._record(time_ns, NEW_ORDER, new_reference, shares, price, side)

            elif kind == itch.ORDER_EXECUTED:
                reference, shares = fields[4:6]
                side, price = book.reduce(reference, shares)
                self._record(time_ns, EXECUTION, reference, shares, price, side)

            elif kind == itch.ORDER_EXECUTED_WITH_PRICE:
                # This message states the trade price itself, which can differ
                # from the price the order was displayed at. Whatever the trade
                # price, the book loses the shares at the order's own price level.
                reference, shares, _match, printable_letter, execution_price = fields[4:9]
                printable = _printable(printable_letter)
                side, price = book.reduce(reference, shares)
                self._record(time_ns, EXECUTION, reference, shares, price, side, printable)
                self.prints_at_another_price += execution_price != price
                self.non_printable_executions += printable == 0

            elif kind == itch.ORDER_CANCEL:
                reference, shares = fields[4:6]
                side, price = book.reduce(reference, shares)
                self._record(time_ns, PARTIAL_CANCEL, reference, shares, price, side)

            elif kind == itch.TRADE:
                # A trade against an order that was never displayed. Since 2014
                # the buy/sell field of this message is always "B" whatever the
                # resting side was, so the direction is recorded as 0 (unknown).
                reference, _side_letter, shares, stock, price = fields[4:9]
                self._check_stock(stock)
                self._record(time_ns, HIDDEN_EXECUTION, reference, shares, price, 0)

            elif kind == itch.CROSS_TRADE:
                shares, stock, price, _match, cross_type = fields[4:9]
                self._check_stock(stock)
                self._record(time_ns, CROSS, 0, shares, price, 0)
                self.crosses.append(
                    {"time_ns": time_ns, "type": cross_type.decode("ascii"), "shares": shares, "price": price}
                )

            elif kind == itch.IMBALANCE:
                # Sent in the minutes before an auction to say how unbalanced it
                # is. It changes nothing in the book, so it makes no row: only
                # the time it was sent is kept, by auction.
                _paired, _unpaired, _side_letter, stock, _far, _near, _reference, cross_type = fields[4:12]
                self._check_stock(stock)
                self.imbalance_times.setdefault(cross_type.decode("ascii"), []).append(time_ns)

            elif kind == itch.TRADING_ACTION:
                stock, state, _reserved, reason = fields[4:8]
                self._check_stock(stock)
                self._record(time_ns, TRADING_ACTION, 0, 0, 0, 0)
                self.trading_actions.append(
                    {"time_ns": time_ns, "state": state.decode("ascii"), "reason": itch.symbol(reason)}
                )
        except BookError as error:
            # The message does not fit the book. Count it and carry on, so that
            # the checks can report how often (if ever) this happens.
            self.problems[type(error).__name__] += 1

    def _check_stock(self, stock: bytes) -> None:
        if stock != self.symbol_field:
            raise ValueError(f"message for {stock!r} reached the book of {self.ticker}")

    def _record(
        self, time_ns: int, event: int, order_id: int, size: int, price: int, direction: int, printable: int = 1
    ) -> None:
        self.message_rows.extend(
            (time_ns, event, order_id, size, price, direction, printable, self.message_index, self.itch_type)
        )
        self.book_rows.extend(self.book.snapshot(self.levels))

    def tables(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Return the message table and the order book table."""
        messages = np.array(self.message_rows, dtype=np.int64).reshape(-1, len(MESSAGE_COLUMNS))
        book = np.array(self.book_rows, dtype=np.int64).reshape(-1, 4 * self.levels)
        return (
            pd.DataFrame(messages, columns=MESSAGE_COLUMNS),
            pd.DataFrame(book, columns=book_columns(self.levels)),
        )

    def report(self) -> dict[str, Any]:
        """Counts gathered while building, for the data-quality checks."""
        return {
            "itch_messages": self.message_index + 1,
            "itch_messages_by_type": dict(sorted(self.message_counts.items())),
            "events": len(self.message_rows) // len(MESSAGE_COLUMNS),
            "messages_that_did_not_fit_the_book": dict(sorted(self.problems.items())),
            "executions_with_price_at_another_price": int(self.prints_at_another_price),
            "executions_with_price_not_printable": int(self.non_printable_executions),
            "orders_left_in_book": len(self.book.orders),
            "shares_left_bid": self.book.shares_waiting(BUY),
            "shares_left_ask": self.book.shares_waiting(SELL),
            "trading_actions": self.trading_actions,
            "crosses": self.crosses,
            "auction_imbalance_messages": {
                auction: when_sent(times) for auction, times in sorted(self.imbalance_times.items())
            },
        }


def when_sent(times_ns: list[int]) -> dict[str, Any]:
    """Summarise the times at which a run of messages was sent.

    Gives how many there were, the first and the last time, and how far apart
    neighbours were: each gap is rounded to the nearest whole second (half a
    second rounds up) and the gaps are counted. Example: messages sent at 0.0,
    1.1, 1.9 and 4.0 seconds are 1.1, 0.8 and 2.1 seconds apart, which is
    counted as {"1": 2, "2": 1}: two gaps of about a second and one of about two.
    """
    if not times_ns:
        raise ValueError("no messages to summarise")
    second = config.NS_PER_SECOND
    gaps = Counter((later - earlier + second // 2) // second for earlier, later in zip(times_ns, times_ns[1:]))
    return {
        "messages": len(times_ns),
        "first_time_ns": times_ns[0],
        "last_time_ns": times_ns[-1],
        "gaps_to_the_nearest_second": {str(seconds): gaps[seconds] for seconds in sorted(gaps)},
    }


def _side(letter: bytes) -> int:
    if letter == b"B":
        return BUY
    if letter == b"S":
        return SELL
    raise ValueError(f"unknown buy/sell indicator {letter!r}")


def _printable(letter: bytes) -> int:
    """The printable mark of an Order Executed With Price message, as 1 (count the trade) or 0."""
    if letter == b"Y":
        return 1
    if letter == b"N":
        return 0
    raise ValueError(f"unknown printable indicator {letter!r}")


def build_from_file(path: Path, ticker: str, levels: int) -> BookBuilder:
    """Rebuild the book of `ticker` from a file holding only its ITCH messages."""
    builder = BookBuilder(ticker, levels)
    with path.open("rb") as source:
        for message in itch.read_messages(source):
            builder.apply(message)
    return builder
