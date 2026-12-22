"""Tests for the trading-day screen (no network: the pages are small samples)."""

from __future__ import annotations

from datetime import date

from ofi.day_choice import (
    business_days_between,
    earnings_filing_dates,
    parse_fed_meetings,
    parse_listing,
    screen_day,
)

LISTING = (
    '<pre><A HREF="/ITCH/">[To Parent Directory]</A><br><br>'
    ' 3/28/2019  1:26 PM   5510131732 <A HREF="/ITCH/Nasdaq%20ITCH/03272019.NASDAQ_ITCH50.gz">'
    "03272019.NASDAQ_ITCH50.gz</A><br>"
    ' 3/28/2019  2:57 PM           67 <A HREF="/ITCH/Nasdaq%20ITCH/03272019.NASDAQ_ITCH50.gz.md5sum">'
    "03272019.NASDAQ_ITCH50.gz.md5sum</A><br>"
    ' 1/31/2019 12:18 AM   4764426091 <A HREF="/ITCH/Nasdaq%20ITCH/01302019.NASDAQ_ITCH50.gz">'
    "01302019.NASDAQ_ITCH50.gz</A><br>"
    ' 7/14/2021  9:01 AM   5996745270 <A HREF="/ITCH/Nasdaq%20ITCH/S071321-v50.txt.gz">'
    "S071321-v50.txt.gz</A><br></pre>"
)

FED_PAGE = """
<h5>January 29-30 Meeting - 2019</h5>
<h5 class="x"><a href="#">April/May 30-1 Meeting - 2019</a></h5>
<h5>October 4 (unscheduled) - 2019</h5>
<h5>Not a meeting heading</h5>
"""


def test_parse_listing_finds_the_daily_files_with_their_sizes() -> None:
    assert parse_listing(LISTING) == [
        {"file": "01302019.NASDAQ_ITCH50.gz", "date": date(2019, 1, 30), "bytes": 4_764_426_091},
        {"file": "03272019.NASDAQ_ITCH50.gz", "date": date(2019, 3, 27), "bytes": 5_510_131_732},
    ]  # sorted by date; the checksum file and the differently named file are not included


def test_parse_fed_meetings_reads_one_day_two_day_and_month_spanning_meetings() -> None:
    meetings = parse_fed_meetings(FED_PAGE)
    assert [(m["first_day"], m["last_day"], m["kind"]) for m in meetings] == [
        (date(2019, 1, 29), date(2019, 1, 30), "Meeting"),
        (date(2019, 4, 30), date(2019, 5, 1), "Meeting"),  # April 30 to May 1
        (date(2019, 10, 4), date(2019, 10, 4), "(unscheduled)"),
    ]


def test_earnings_filing_dates_keeps_only_8k_filings_with_item_2_02() -> None:
    filings = {
        "form": ["8-K", "8-K", "10-Q", "8-K", "8-K/A"],
        "filingDate": ["2019-04-30", "2019-03-25", "2019-05-01", "2019-01-29", "2019-02-01"],
        "items": ["2.02,9.01", "5.02", "", "9.01,2.02", "2.02"],
    }
    assert earnings_filing_dates(filings) == [date(2019, 1, 29), date(2019, 4, 30)]


def test_business_days_between_skips_weekends() -> None:
    wednesday = date(2019, 3, 27)
    assert business_days_between(wednesday, wednesday) == 0
    assert business_days_between(date(2019, 3, 26), wednesday) == 1
    assert business_days_between(wednesday, date(2019, 3, 26)) == 1  # order does not matter
    assert business_days_between(date(2019, 3, 29), date(2019, 4, 1)) == 1  # Friday to Monday
    assert business_days_between(date(2019, 3, 22), wednesday) == 3  # Friday to Wednesday


MEETINGS = parse_fed_meetings(FED_PAGE)


def test_screen_day_passes_an_ordinary_wednesday() -> None:
    result = screen_day(date(2019, 3, 27), MEETINGS, {"AAPL": [date(2019, 1, 29), date(2019, 4, 30)]})
    assert result == {
        "date": "2019-03-27",
        "weekday": "Wednesday",
        "midweek": True,
        "fed_meetings_that_day": [],
        "earnings_within_one_business_day": [],
        "passes": True,
    }


def test_screen_day_fails_on_a_fed_meeting_or_nearby_earnings() -> None:
    earnings = {"AAPL": [date(2019, 1, 29)], "MSFT": [date(2019, 1, 30)], "AMZN": [date(2019, 1, 31)]}
    result = screen_day(date(2019, 1, 30), MEETINGS, earnings)
    assert result["midweek"] is True
    assert result["fed_meetings_that_day"] == ["January 29-30 Meeting - 2019"]
    assert result["earnings_within_one_business_day"] == [
        {"ticker": "AAPL", "filed": "2019-01-29"},  # the evening before
        {"ticker": "MSFT", "filed": "2019-01-30"},  # the same day
        {"ticker": "AMZN", "filed": "2019-01-31"},  # the next day
    ]
    assert result["passes"] is False


def test_screen_day_fails_on_a_monday_or_friday() -> None:
    assert screen_day(date(2019, 8, 30), [], {})["passes"] is False  # a Friday
    assert screen_day(date(2019, 12, 30), [], {})["passes"] is False  # a Monday
    assert screen_day(date(2019, 8, 29), [], {})["passes"] is True  # the Thursday before
