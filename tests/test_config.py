"""The settings that everything else depends on, written out in full.

These values are fixed for the study. A slip here (the day and month of the
file name the wrong way round, say) would otherwise only show up as a failed
download, so each one is pinned to the value it is meant to have.
"""

from __future__ import annotations

from datetime import date

from ofi import config


def test_the_study_day_and_the_file_that_holds_it() -> None:
    assert config.TRADE_DATE == date(2019, 3, 27)
    assert config.TRADE_DATE.strftime("%A") == "Wednesday"
    assert config.ITCH_FILENAME == "03272019.NASDAQ_ITCH50.gz"  # month, day, year
    assert config.ITCH_URL == "https://emi.nasdaq.com/ITCH/Nasdaq%20ITCH/03272019.NASDAQ_ITCH50.gz"


def test_the_five_stocks() -> None:
    assert config.TICKERS == ("AAPL", "AMZN", "GOOG", "INTC", "MSFT")


def test_units_and_session_hours() -> None:
    assert config.PRICE_UNITS_PER_DOLLAR == 10_000  # a price of 1,884,700 is $188.47
    assert config.TICK == 100  # one cent is 100 price units
    assert config.TICK / config.PRICE_UNITS_PER_DOLLAR == 0.01
    assert config.NS_PER_SECOND == 10**9
    assert config.MARKET_OPEN_S == 34_200  # 09:30:00 = 9 x 3,600 + 30 x 60 seconds after midnight
    assert config.MARKET_CLOSE_S == 57_600  # 16:00:00 = 16 x 3,600
    assert config.BOOK_LEVELS == 10


def test_the_second_day_and_where_its_files_come_from() -> None:
    assert config.LOBSTER_DATE == date(2012, 6, 21)
    assert config.LOBSTER_DATE.strftime("%A") == "Thursday"
    assert config.LOBSTER_LEVELS == 10
    assert config.LOBSTER_PAGE_URL == "https://php.lobsterdata.com/info/DataSamples.php"
    assert config.LOBSTER_FILES_URL == "https://php.lobsterdata.com/info/sample/"
    assert config.LOBSTER_PRESENT_PAGE_URL == "https://lobsterdata.com/info/DataSamples.php"


def test_each_day_is_named_by_its_date() -> None:
    assert config.ITCH_DAY == "2019-03-27"
    assert config.LOBSTER_DAY == "2012-06-21"
    assert config.DAYS == ("2019-03-27", "2012-06-21")


def test_the_minutes_left_out_at_each_end_of_the_session() -> None:
    assert config.SESSION_TRIM_MINUTES == 30
    # What is left: 390 minutes of session less 30 at each end.
    session_minutes = (config.MARKET_CLOSE_S - config.MARKET_OPEN_S) // 60
    assert session_minutes == 390
    assert session_minutes - 2 * config.SESSION_TRIM_MINUTES == 330
