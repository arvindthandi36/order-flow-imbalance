"""Tests for the order book itself."""

from __future__ import annotations

import pytest

from ofi.book import (
    BUY,
    EMPTY_ASK_PRICE,
    EMPTY_BID_PRICE,
    SELL,
    BadShares,
    DuplicateOrder,
    OrderBook,
    UnknownOrder,
)


def test_an_empty_book_has_no_best_prices() -> None:
    book = OrderBook()
    assert book.best_bid() is None
    assert book.best_ask() is None
    assert book.snapshot(levels=1) == [EMPTY_ASK_PRICE, 0, EMPTY_BID_PRICE, 0]


def test_best_bid_is_the_highest_bid_and_best_ask_the_lowest_ask() -> None:
    book = OrderBook()
    for reference, price in enumerate([99_800, 100_000, 99_900]):
        book.add(reference, BUY, price, 100)
    for reference, price in enumerate([100_300, 100_100, 100_200], start=10):
        book.add(reference, SELL, price, 100)
    assert book.best_bid() == 100_000
    assert book.best_ask() == 100_100
    assert book.best(BUY) == 100_000
    assert book.best(SELL) == 100_100


def test_orders_at_the_same_price_add_up() -> None:
    book = OrderBook()
    book.add(1, BUY, 100_000, 100)
    book.add(2, BUY, 100_000, 250)
    assert book.depth[BUY] == {100_000: 350}
    assert book.prices[BUY] == [100_000]  # still one level


def test_snapshot_lists_levels_from_the_best_outwards() -> None:
    book = OrderBook()
    book.add(1, BUY, 99_900, 10)
    book.add(2, BUY, 100_000, 20)
    book.add(3, BUY, 99_800, 30)
    book.add(4, SELL, 100_200, 40)
    book.add(5, SELL, 100_100, 50)
    # ask 1, bid 1, ask 2, bid 2, ask 3 (empty), bid 3
    assert book.snapshot(levels=3) == [
        100_100, 50, 100_000, 20,
        100_200, 40, 99_900, 10,
        EMPTY_ASK_PRICE, 0, 99_800, 30,
    ]  # fmt: skip
    # Asking for fewer levels returns only the best ones.
    assert book.snapshot(levels=1) == [100_100, 50, 100_000, 20]


def test_reduce_takes_shares_off_the_order_and_its_price_level() -> None:
    book = OrderBook()
    book.add(1, SELL, 100_100, 300)
    book.add(2, SELL, 100_100, 200)
    assert book.reduce(1, 120) == (SELL, 100_100)
    assert book.orders[1] == [SELL, 100_100, 180]
    assert book.depth[SELL] == {100_100: 380}


def test_an_order_reduced_to_nothing_leaves_the_book() -> None:
    book = OrderBook()
    book.add(1, SELL, 100_100, 300)
    book.add(2, SELL, 100_200, 200)
    book.reduce(1, 300)
    assert 1 not in book.orders
    assert book.prices[SELL] == [100_200]  # the 100,100 level is gone
    assert book.best_ask() == 100_200


def test_delete_removes_whatever_the_order_still_holds() -> None:
    book = OrderBook()
    book.add(1, BUY, 100_000, 300)
    book.reduce(1, 100)
    assert book.delete(1) == (BUY, 100_000, 200)
    assert book.orders == {}
    assert book.best_bid() is None


def test_shares_waiting_sums_one_side() -> None:
    book = OrderBook()
    book.add(1, BUY, 100_000, 300)
    book.add(2, BUY, 99_900, 50)
    book.add(3, SELL, 100_100, 70)
    assert book.shares_waiting(BUY) == 350
    assert book.shares_waiting(SELL) == 70


def test_messages_that_do_not_fit_are_refused_and_leave_the_book_unchanged() -> None:
    book = OrderBook()
    book.add(1, BUY, 100_000, 300)
    with pytest.raises(DuplicateOrder):
        book.add(1, SELL, 100_100, 10)
    with pytest.raises(BadShares):
        book.add(2, BUY, 100_000, 0)
    with pytest.raises(UnknownOrder):
        book.reduce(99, 10)
    with pytest.raises(UnknownOrder):
        book.delete(99)
    with pytest.raises(BadShares):
        book.reduce(1, 301)  # more than the order holds
    with pytest.raises(BadShares):
        book.reduce(1, 0)
    assert book.orders == {1: [BUY, 100_000, 300]}
    assert book.depth == {BUY: {100_000: 300}, SELL: {}}


def test_check_new_accepts_a_fresh_order_and_rejects_the_rest() -> None:
    book = OrderBook()
    book.add(1, BUY, 100_000, 100)
    book.check_new(2, 50)  # a reference not in use and a positive size: no error
    with pytest.raises(DuplicateOrder):
        book.check_new(1, 50)
    with pytest.raises(BadShares):
        book.check_new(2, 0)
    assert book.orders == {1: [BUY, 100_000, 100]}  # checking never changes the book
