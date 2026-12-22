"""The book builder against a slow, obviously correct book, on random message streams.

The hand-worked example checks twelve messages that a person can follow. This
test checks many thousands that nobody could, by keeping a second book in the
simplest way possible: a plain list of the orders that are waiting. To get the
price levels it adds up the shares at each price and sorts, from scratch,
after every message. That is far too slow for a real day and hard to get wrong.

The streams are random but repeatable: each is generated from a fixed seed.
"""

from __future__ import annotations

import random

import messages as make
from ofi.book import BUY, EMPTY_ASK_PRICE, EMPTY_BID_PRICE, SELL
from ofi.book_checks import compare_with_replay
from ofi.build import BookBuilder
from test_build import t

LEVELS = 3
Order = tuple[int, int, int]  # side, price, shares still waiting


def slow_row(orders: dict[int, Order]) -> list[int]:
    """The best LEVELS levels on each side, worked out from scratch."""
    shares: dict[int, dict[int, int]] = {BUY: {}, SELL: {}}
    for side, price, waiting in orders.values():
        shares[side][price] = shares[side].get(price, 0) + waiting
    asks = sorted(shares[SELL].items())[:LEVELS]  # lowest prices first
    bids = sorted(shares[BUY].items(), reverse=True)[:LEVELS]  # highest prices first
    row: list[int] = []
    for level in range(LEVELS):
        row += list(asks[level]) if level < len(asks) else [EMPTY_ASK_PRICE, 0]
        row += list(bids[level]) if level < len(bids) else [EMPTY_BID_PRICE, 0]
    return row


def random_price(rng: random.Random, side: int) -> int:
    """Bids between $9.95 and $10.00, asks between $10.01 and $10.06, in whole cents."""
    cents = rng.randint(995, 1000) if side == BUY else rng.randint(1001, 1006)
    return cents * 100


def random_stream(seed: int, length: int) -> tuple[list[bytes], list[list[int]]]:
    """Random valid ITCH messages, and the book rows the slow book gives for them."""
    rng = random.Random(seed)
    orders: dict[int, Order] = {}
    new_reference = 0
    stream: list[bytes] = []
    rows: list[list[int]] = []
    for n in range(length):
        kind = rng.choice("AAAAFEECXXDDUUP") if orders else "A"
        if kind in "AF":
            new_reference += 1
            side = rng.choice([BUY, SELL])
            price, shares = random_price(rng, side), rng.randint(1, 500)
            letter = b"B" if side == BUY else b"S"
            mpid = b"MMMM" if kind == "F" else None
            stream.append(make.add(t(n), new_reference, letter, shares, price, mpid=mpid))
            orders[new_reference] = (side, price, shares)
        elif kind == "P":
            # A trade against a hidden order: nothing on display changes.
            stream.append(make.trade(t(n), b"B", rng.randint(1, 500), random_price(rng, BUY)))
        else:
            reference = rng.choice(sorted(orders))
            side, price, waiting = orders[reference]
            if kind == "D":
                stream.append(make.delete(t(n), reference))
                del orders[reference]
            elif kind == "U":
                new_reference += 1
                price, shares = random_price(rng, side), rng.randint(1, 500)
                stream.append(make.replace(t(n), reference, new_reference, shares, price))
                del orders[reference]
                rows.append(slow_row(orders))  # the row between the two halves of a replace
                orders[new_reference] = (side, price, shares)
            else:
                # An execution (E or C) may take the whole order; a partial
                # cancellation (X) must leave at least one share.
                most = waiting if kind in "EC" else waiting - 1
                if most == 0:
                    stream.append(make.delete(t(n), reference))  # a one-share order: delete it instead
                    del orders[reference]
                else:
                    shares = rng.randint(1, most)
                    if kind == "E":
                        stream.append(make.executed(t(n), reference, shares))
                    elif kind == "C":
                        stream.append(make.executed_with_price(t(n), reference, shares, price + 100))
                    else:
                        stream.append(make.cancel(t(n), reference, shares))
                    if shares == waiting:
                        del orders[reference]
                    else:
                        orders[reference] = (side, price, waiting - shares)
        rows.append(slow_row(orders))
    return stream, rows


def test_builder_matches_the_slow_book_on_random_streams() -> None:
    events = 0
    for seed in range(300):
        stream, expected_rows = random_stream(seed, length=150)
        builder = BookBuilder("TEST", LEVELS)
        for message in stream:
            builder.apply(message)
        message_table, book_table = builder.tables()

        assert builder.report()["messages_that_did_not_fit_the_book"] == {}, seed
        assert book_table.to_numpy().tolist() == expected_rows, seed
        # The third, independent rebuild (from the message table alone) agrees too.
        assert compare_with_replay(message_table, book_table, chunk_rows=64) == (0, 0), seed
        events += len(message_table)
    assert events > 45_000  # 300 streams of 150 messages, plus one extra row per replace


def test_random_streams_use_every_kind_of_message() -> None:
    # A random test only proves something if it reaches every branch of the builder.
    seen: set[bytes] = set()
    for seed in range(20):
        stream, _ = random_stream(seed, length=150)
        seen |= {message[:1] for message in stream}
    assert seen == {b"A", b"F", b"E", b"C", b"X", b"D", b"U", b"P"}
