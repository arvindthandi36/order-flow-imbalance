"""Tests for the numbers read off the best bid and ask."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ofi.quotes import depth_at_best, mid_ticks, off_tick, spread_ticks, two_sided

NO_ASK, NO_BID = 9_999_999_999, -9_999_999_999


def book_rows(*rows: tuple[int, int, int, int]) -> pd.DataFrame:
    """An order book table of one level: (ask price, ask size, bid price, bid size) per row."""
    return pd.DataFrame(list(rows), columns=["ask_price_1", "ask_size_1", "bid_price_1", "bid_size_1"])


def test_mid_spread_and_depth_of_the_first_row_of_the_aapl_file() -> None:
    # Best ask 585.94 for 200 shares, best bid 585.33 for 18 shares.
    book = book_rows((5_859_400, 200, 5_853_300, 18))
    assert spread_ticks(book).tolist() == [61.0]  # (5,859,400 - 5,853,300) / 100
    assert mid_ticks(book).tolist() == [58_563.5]  # 11,712,700 / 200, which is $585.635
    assert depth_at_best(book).tolist() == [109.0]  # (200 + 18) / 2


def test_a_one_tick_spread_puts_the_mid_on_a_half_tick() -> None:
    # Bid 10.00, ask 10.01: mid 10.005 dollars = 1,000.5 ticks. Then the ask moves to 10.02: mid 1,001 ticks.
    book = book_rows((100_100, 300, 100_000, 500), (100_200, 100, 100_000, 500))
    assert mid_ticks(book).tolist() == [1_000.5, 1_001.0]
    assert spread_ticks(book).tolist() == [1.0, 2.0]
    assert np.diff(mid_ticks(book)).tolist() == [0.5]  # the mid moved by half a tick


def test_there_is_no_quote_when_a_side_of_the_book_is_empty() -> None:
    book = book_rows(
        (NO_ASK, 0, 100_000, 500),  # no sellers
        (100_100, 300, NO_BID, 0),  # no buyers
        (NO_ASK, 0, NO_BID, 0),  # an empty book
        (100_100, 300, 100_000, 500),
    )
    assert two_sided(book).tolist() == [False, False, False, True]
    for measure in (mid_ticks, spread_ticks, depth_at_best):
        values = measure(book)
        assert np.isnan(values[:3]).all()
        assert not np.isnan(values[3])
    assert depth_at_best(book)[3] == 400.0


def test_off_tick_finds_quotes_that_are_not_on_a_whole_cent() -> None:
    book = book_rows(
        (100_100, 300, 100_000, 500),  # 10.01 and 10.00: on the cent
        (100_150, 300, 100_000, 500),  # ask 10.015
        (100_100, 300, 100_001, 500),  # bid 10.0001
        (NO_ASK, 0, 100_000, 500),  # an empty side is not a quote off the cent
        (100_100, 300, NO_BID, 0),
    )
    assert off_tick(book, tick=100).tolist() == [False, True, True, False, False]
    # With a tick of half a cent, 10.015 is on the tick and 10.0001 still is not.
    assert off_tick(book, tick=50).tolist() == [False, False, True, False, False]
