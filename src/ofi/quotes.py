"""Numbers read off the best bid and ask: mid price, spread and depth.

Prices in the tables are whole numbers of 1/10,000 dollar. The regression of
this project works in ticks, the smallest step a quote can move: one cent for
these stocks, which is 100 price units.

    dollars = price / 10,000        ticks = price / 100

Worked example: the first row of LOBSTER's AAPL file has a best bid of
5,853,300 and a best ask of 5,859,400.

    spread = (5,859,400 - 5,853,300) / 100 = 61 ticks
    mid    = (5,853,300 + 5,859,400) / 2 / 100 = 58,563.5 ticks = $585.635

Quotes sit on whole cents, so bid + ask is a whole number of cents and the mid
price in ticks is either whole or ends in .5. Halves are exact in a computer's
binary fractions, so mid prices in ticks carry no rounding error.

Each function takes an order book table and returns one value per row.
mid_ticks, spread_ticks and depth_at_best return a number. Where a side of the
book is empty there is no quote, and the number is NaN ("not a number"), which
later steps treat as "not known". two_sided and off_tick return True or False.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ofi import config
from ofi.book import EMPTY_ASK_PRICE, EMPTY_BID_PRICE


def two_sided(book: pd.DataFrame) -> np.ndarray:
    """True for the rows in which both a best bid and a best ask exist."""
    has_bid = book["bid_price_1"].to_numpy() != EMPTY_BID_PRICE
    has_ask = book["ask_price_1"].to_numpy() != EMPTY_ASK_PRICE
    result: np.ndarray = has_bid & has_ask
    return result


def mid_ticks(book: pd.DataFrame) -> np.ndarray:
    """The mid price after each event, in ticks: halfway between the best bid and the best ask."""
    total = book["bid_price_1"].to_numpy() + book["ask_price_1"].to_numpy()
    return np.where(two_sided(book), total / (2 * config.TICK), np.nan)


def spread_ticks(book: pd.DataFrame) -> np.ndarray:
    """The quoted spread after each event, in ticks: the best ask minus the best bid."""
    gap = book["ask_price_1"].to_numpy() - book["bid_price_1"].to_numpy()
    return np.where(two_sided(book), gap / config.TICK, np.nan)


def depth_at_best(book: pd.DataFrame) -> np.ndarray:
    """The average of the best bid size and the best ask size after each event, in shares."""
    total = book["bid_size_1"].to_numpy() + book["ask_size_1"].to_numpy()
    return np.where(two_sided(book), total / 2, np.nan)


def off_tick(book: pd.DataFrame, tick: int) -> np.ndarray:
    """True for the rows whose best bid or best ask is not a whole number of ticks of `tick` price units."""
    bid = book["bid_price_1"].to_numpy()
    ask = book["ask_price_1"].to_numpy()
    bid_off = (bid != EMPTY_BID_PRICE) & (bid % tick != 0)
    ask_off = (ask != EMPTY_ASK_PRICE) & (ask % tick != 0)
    result: np.ndarray = bid_off | ask_off
    return result
