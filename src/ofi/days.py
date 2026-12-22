"""The two days studied, in one shape.

Each stock on each day is described by two tables with one row per event:

* the message table says what happened (time, event type, order, size, price, side);
* the order book table gives the best prices and sizes on each side straight
  AFTER that event.

Row i of one table belongs with row i of the other. The tables of 27 March 2019
are rebuilt here from Nasdaq's ITCH file (ofi.prepare). Those of 21 June 2012
were rebuilt by LOBSTER and are read from its sample files (ofi.lobster). Both
are saved in the same layout, so every later step reads either day with the
same code and never needs to know where a table came from.

Columns that both days have
---------------------------
time_ns    nanoseconds after midnight (Eastern time)
event      1 new order, 2 partial cancellation, 3 deletion, 4 execution of a
           displayed order, 5 execution of a hidden order, 6 auction trade,
           7 trading halt or resumption
order_id   the order's reference number
size       shares
price      in 1/10,000 dollar
direction  +1 for a buy order, -1 for a sell order: the side of the order that
           was RESTING in the book. An execution with direction -1 is a sell
           order being lifted, so the aggressor was a buyer.

The order book table has, for each level from 1 (the best) outwards:
ask_price, ask_size, bid_price, bid_size.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ofi import config
from ofi.build import book_columns
from ofi.files import write_table

# The columns every day's message table has, in this order.
COMMON_COLUMNS: list[str] = ["time_ns", "event", "order_id", "size", "price", "direction"]

# The event types, by the code used in the `event` column (LOBSTER's codes).
EVENT_NAMES: dict[int, str] = {
    1: "new_order",
    2: "partial_cancel",
    3: "delete",
    4: "execution",
    5: "hidden_execution",
    6: "cross",
    7: "trading_action",
}

DESCRIPTIONS: dict[str, str] = {
    config.ITCH_DAY: "order books rebuilt in this repository from Nasdaq's TotalView-ITCH file",
    config.LOBSTER_DAY: "order books rebuilt by LOBSTER, read from its free sample files",
}


# Whether a day's tables begin with the day's first order, so that the book
# before their first row is known to be empty. Nasdaq's file starts before the
# first order of the day. LOBSTER's files start at 09:30:00, with orders
# already resting in the book.
STARTS_EMPTY: dict[str, bool] = {config.ITCH_DAY: True, config.LOBSTER_DAY: False}


def table_paths(day: str, ticker: str) -> tuple[Path, Path]:
    """Where a stock's message table and order book table for one day are kept."""
    folder = config.PROCESSED_DIR / day
    return folder / f"{ticker}_message.parquet", folder / f"{ticker}_orderbook.parquet"


def save_tables(messages: pd.DataFrame, book: pd.DataFrame, day: str, ticker: str) -> None:
    """Save a stock's two tables for one day."""
    if len(messages) != len(book):
        raise ValueError(f"{len(messages)} message rows but {len(book)} order book rows")
    for table, path in zip((messages, book), table_paths(day, ticker)):
        write_table(table, path)


def load_tables(day: str, ticker: str, levels: int | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read a stock's message table and order book table for one day.

    With `levels`, only the best `levels` levels of the order book are read,
    which is quicker when the deeper ones are not needed.
    """
    message_path, book_path = table_paths(day, ticker)
    messages = pd.read_parquet(message_path)
    book = pd.read_parquet(book_path, columns=None if levels is None else book_columns(levels))
    if len(messages) != len(book):
        raise ValueError(f"{message_path} has {len(messages)} rows but {book_path} has {len(book)}")
    return messages, book


def events_by_type(messages: pd.DataFrame) -> dict[str, int]:
    """How many events of each type a message table holds."""
    codes = messages["event"].to_numpy()
    unknown = sorted(set(np.unique(codes).tolist()) - set(EVENT_NAMES))
    if unknown:
        raise ValueError(f"event codes that are not in the list of event types: {unknown}")
    counts = np.bincount(codes, minlength=len(EVENT_NAMES) + 1)
    return {name: int(counts[code]) for code, name in EVENT_NAMES.items()}
