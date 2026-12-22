"""Project-wide settings: which day, which stocks, which units, where files live."""

from __future__ import annotations

from datetime import date
from pathlib import Path

# The five stocks studied (Nasdaq ticker symbols).
TICKERS: tuple[str, ...] = ("AAPL", "AMZN", "GOOG", "INTC", "MSFT")

# The trading day studied and the Nasdaq TotalView-ITCH sample file that holds it.
# This day's file is named MMDDYYYY.NASDAQ_ITCH50.gz. Nasdaq has named other
# sample days differently (results/day_choice.json lists every file), so the
# name is not taken on trust: ofi.day_choice stops if the name built below is
# not the file that Nasdaq's folder lists for this date.
TRADE_DATE: date = date(2019, 3, 27)
ITCH_FOLDER_URL: str = "https://emi.nasdaq.com/ITCH/Nasdaq%20ITCH/"
ITCH_FILENAME: str = TRADE_DATE.strftime("%m%d%Y") + ".NASDAQ_ITCH50.gz"
ITCH_URL: str = ITCH_FOLDER_URL + ITCH_FILENAME

# Units used by the ITCH feed.
PRICE_UNITS_PER_DOLLAR: int = 10_000  # prices are whole numbers of 1/10,000 dollar
TICK: int = 100  # one cent, the minimum price step for these stocks, in price units
NS_PER_SECOND: int = 1_000_000_000  # timestamps are nanoseconds after midnight

# Regular trading session, in seconds after midnight (Eastern time).
MARKET_OPEN_S: int = 9 * 3600 + 30 * 60  # 09:30:00 -> 34,200
MARKET_CLOSE_S: int = 16 * 3600  # 16:00:00 -> 57,600

# How many price levels per side the rebuilt order book files keep.
BOOK_LEVELS: int = 10

# Folders. Everything under data/raw, data/interim and data/processed is rebuilt
# by code and is git-ignored; the manifest, results and figures are committed.
REPO_ROOT: Path = Path(__file__).resolve().parents[2]
RAW_DIR: Path = REPO_ROOT / "data" / "raw" / "itch"
CALENDAR_DIR: Path = REPO_ROOT / "data" / "raw" / "calendar"
INTERIM_DIR: Path = REPO_ROOT / "data" / "interim"
PROCESSED_DIR: Path = REPO_ROOT / "data" / "processed"
MANIFEST_PATH: Path = REPO_ROOT / "data" / "manifest.json"
RESULTS_DIR: Path = REPO_ROOT / "results"
FIGURES_DIR: Path = REPO_ROOT / "figures"
