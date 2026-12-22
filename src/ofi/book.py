"""A limit order book for one stock: the resting orders, and the best prices.

The book is the list of displayed orders that are waiting to trade. Buyers'
orders ("bids") wait below the sellers' orders ("asks"). The book keeps, for
each side, how many shares are waiting at each price. The highest bid and the
lowest ask are the "best" prices: level 1. The next prices away from them are
level 2, level 3 and so on.

Prices are whole numbers of 1/10,000 dollar (the unit of the ITCH feed), so
$10.01 is 100,100. Using whole numbers keeps every comparison exact.
"""

from __future__ import annotations

from bisect import bisect_left, insort

BUY: int = 1
SELL: int = -1

# Prices written for a level that has no orders, following the convention of
# LOBSTER order book files: an impossibly low bid and an impossibly high ask,
# with size 0. They sort correctly ("no bid" is below every real bid).
EMPTY_BID_PRICE: int = -9_999_999_999
EMPTY_ASK_PRICE: int = 9_999_999_999


class BookError(Exception):
    """A message does not fit the book."""


class UnknownOrder(BookError):
    """The message refers to an order that is not in the book."""


class DuplicateOrder(BookError):
    """A new order arrived with a reference number that is already in the book."""


class BadShares(BookError):
    """The message takes more shares than the order holds, or a size that is not positive."""


class OrderBook:
    """The displayed limit order book of one stock."""

    def __init__(self) -> None:
        # order reference number -> [side, price, shares still waiting]
        self.orders: dict[int, list[int]] = {}
        # side -> {price: total shares waiting at that price}
        self.depth: dict[int, dict[int, int]] = {BUY: {}, SELL: {}}
        # side -> the prices that have shares waiting, in ascending order.
        # The best bid is the LAST bid price; the best ask is the FIRST ask price.
        self.prices: dict[int, list[int]] = {BUY: [], SELL: []}

    def check_new(self, reference: int, shares: int) -> None:
        """Raise an error unless a new order with this reference and size could join."""
        if reference in self.orders:
            raise DuplicateOrder(f"order {reference} is already in the book")
        if shares <= 0:
            raise BadShares(f"order {reference} has {shares} shares")

    def add(self, reference: int, side: int, price: int, shares: int) -> None:
        """A new order joins the book."""
        self.check_new(reference, shares)
        self.orders[reference] = [side, price, shares]
        level = self.depth[side]
        if price in level:
            level[price] += shares
        else:
            level[price] = shares
            insort(self.prices[side], price)  # insert, keeping the list sorted

    def reduce(self, reference: int, shares: int) -> tuple[int, int]:
        """Take `shares` off an order: an execution or a partial cancellation.

        Returns the order's (side, price). An order left with no shares leaves
        the book, and a price left with no shares stops being a level.
        """
        order = self.orders.get(reference)
        if order is None:
            raise UnknownOrder(f"order {reference} is not in the book")
        side, price, waiting = order
        if shares <= 0 or shares > waiting:
            raise BadShares(f"cannot take {shares} shares from order {reference}: it has {waiting}")
        if shares == waiting:
            del self.orders[reference]
        else:
            order[2] = waiting - shares
        level = self.depth[side]
        left_at_price = level[price] - shares
        if left_at_price == 0:
            del level[price]
            prices = self.prices[side]
            del prices[bisect_left(prices, price)]  # find the price by binary search
        else:
            level[price] = left_at_price
        return side, price

    def delete(self, reference: int) -> tuple[int, int, int]:
        """Remove an order entirely. Returns its (side, price, shares)."""
        order = self.orders.get(reference)
        if order is None:
            raise UnknownOrder(f"order {reference} is not in the book")
        shares = order[2]
        side, price = self.reduce(reference, shares)
        return side, price, shares

    def best_bid(self) -> int | None:
        """The highest price any buyer is waiting at, or None with no bids."""
        bids = self.prices[BUY]
        return bids[-1] if bids else None

    def best_ask(self) -> int | None:
        """The lowest price any seller is waiting at, or None with no asks."""
        asks = self.prices[SELL]
        return asks[0] if asks else None

    def best(self, side: int) -> int | None:
        """The best price on one side of the book."""
        return self.best_bid() if side == BUY else self.best_ask()

    def snapshot(self, levels: int) -> list[int]:
        """The best `levels` prices and sizes on each side, as one flat row.

        The order follows LOBSTER order book files:
        ask price 1, ask size 1, bid price 1, bid size 1, ask price 2, ...
        """
        asks = self.prices[SELL][:levels]  # lowest first
        bids = self.prices[BUY][-levels:][::-1]  # highest first
        ask_depth, bid_depth = self.depth[SELL], self.depth[BUY]
        row: list[int] = []
        for level in range(levels):
            if level < len(asks):
                row += [asks[level], ask_depth[asks[level]]]
            else:
                row += [EMPTY_ASK_PRICE, 0]
            if level < len(bids):
                row += [bids[level], bid_depth[bids[level]]]
            else:
                row += [EMPTY_BID_PRICE, 0]
        return row

    def shares_waiting(self, side: int) -> int:
        """Total shares waiting on one side, over all prices."""
        return sum(self.depth[side].values())
