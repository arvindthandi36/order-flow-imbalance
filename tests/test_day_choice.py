"""Tests for the trading-day screen (no network: the pages are small samples)."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pytest

from ofi import config, day_choice
from ofi.day_choice import (
    business_days_between,
    earnings_filing_dates,
    month_number,
    parse_fed_calendar,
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
    ' 7/13/2021  7:13 PM           13 <A HREF="/ITCH/Nasdaq%20ITCH/S071321-v50.txt.done">'
    "S071321-v50.txt.done</A><br>"
    ' 7/13/2021  7:13 PM   5996745270 <A HREF="/ITCH/Nasdaq%20ITCH/S071321-v50.txt.gz">'
    "S071321-v50.txt.gz</A><br>"
    ' 6/29/2022  2:07 PM        &lt;dir&gt; <A HREF="/ITCH/Nasdaq%20ITCH/FEB%202022%20Files/">'
    "FEB 2022 Files</A><br>"
    '  6/9/2026  2:13 PM  13047496628 <A HREF="/ITCH/Nasdaq%20ITCH/itch50_05_15.gz">itch50_05_15.gz</A><br>'
    ' 3/31/2023  8:19 AM     58907174 <A HREF="/ITCH/Nasdaq%20ITCH/S010303-v2.zip">S010303-v2.zip</A><br></pre>'
)

FED_PAGE = """
<h5>January 29-30 Meeting - 2019</h5>
<h5 class="x"><a href="#">April/May 30-1 Meeting - 2019</a></h5>
<h5>October 4 (unscheduled) - 2019</h5>
"""

# A cut-down copy of the layout of the Federal Reserve's calendar page.
FED_CALENDAR = """
<div class="panel-heading"><h4><a id="1">2021 FOMC Meetings</a></h4></div>
<div class="row fomc-meeting">
  <div class="fomc-meeting__month col-xs-5"><strong>January</strong></div>
  <div class="fomc-meeting__date col-xs-4">26-27</div>
  <div class="col-xs-12"><a href="/x.htm">Statement</a></div>
</div>
<div class="fomc-meeting--shaded row fomc-meeting">
  <div class="fomc-meeting--shaded fomc-meeting__month col-xs-5"><strong>July</strong></div>
  <div class="fomc-meeting__date col-xs-4">27-28*</div>
</div>
<div class="panel-heading"><h4><a id="2">2020 FOMC Meetings</a></h4></div>
<div class="row fomc-meeting">
  <div class="fomc-meeting__month col-xs-5"><strong>Apr/May</strong></div>
  <div class="fomc-meeting__date col-xs-4">30-1</div>
</div>
<div class="row fomc-meeting">
  <div class="fomc-meeting__month col-xs-5"><strong>August</strong></div>
  <div class="fomc-meeting__date col-xs-4">22 (notation vote)</div>
</div>
"""


def test_parse_listing_sorts_the_folder_into_day_files_and_the_rest() -> None:
    day_files, left_out = parse_listing(LISTING)
    assert day_files == [  # both ways of naming a day, sorted by date
        {"file": "01302019.NASDAQ_ITCH50.gz", "bytes": 4_764_426_091, "date": date(2019, 1, 30)},
        {"file": "03272019.NASDAQ_ITCH50.gz", "bytes": 5_510_131_732, "date": date(2019, 3, 27)},
        {"file": "S071321-v50.txt.gz", "bytes": 5_996_745_270, "date": date(2021, 7, 13)},
    ]
    # The checksum file, the marker file and the sub-folder are ignored. Every
    # other file is reported, with the reason it cannot be screened.
    assert left_out == [
        {"file": "itch50_05_15.gz", "bytes": 13_047_496_628, "reason": "the name gives a month and a day but no year"},
        {"file": "S010303-v2.zip", "bytes": 58_907_174, "reason": "not named as a full day of ITCH 5.0 messages"},
    ]


def test_month_number_reads_names_and_abbreviations() -> None:
    assert [month_number(name) for name in ("January", "Apr", "May", "September", "Dec")] == [1, 4, 5, 9, 12]


def test_parse_fed_meetings_reads_one_day_two_day_and_month_spanning_meetings() -> None:
    meetings = parse_fed_meetings(FED_PAGE)
    assert [(m["first_day"], m["last_day"], m["kind"]) for m in meetings] == [
        (date(2019, 1, 29), date(2019, 1, 30), "Meeting"),
        (date(2019, 4, 30), date(2019, 5, 1), "Meeting"),  # April 30 to May 1
        (date(2019, 10, 4), date(2019, 10, 4), "(unscheduled)"),
    ]


def test_parse_fed_meetings_stops_at_a_heading_it_cannot_read() -> None:
    with pytest.raises(ValueError, match="Emergency session"):
        parse_fed_meetings(FED_PAGE + "<h5>Emergency session, third week of March</h5>")


def test_parse_fed_calendar_reads_every_form_of_entry() -> None:
    meetings = parse_fed_calendar(FED_CALENDAR)
    assert [(m["heading"], m["first_day"], m["last_day"], m["kind"]) for m in meetings] == [
        ("January 26-27 - 2021", date(2021, 1, 26), date(2021, 1, 27), "Meeting"),
        ("July 27-28* - 2021", date(2021, 7, 27), date(2021, 7, 28), "Meeting"),
        ("Apr/May 30-1 - 2020", date(2020, 4, 30), date(2020, 5, 1), "Meeting"),  # April 30 to May 1
        ("August 22 (notation vote) - 2020", date(2020, 8, 22), date(2020, 8, 22), "(notation vote)"),
    ]


def test_parse_fed_calendar_stops_at_anything_it_cannot_read() -> None:
    with pytest.raises(ValueError, match="mid-month"):
        parse_fed_calendar(FED_CALENDAR.replace("26-27", "mid-month"))
    with pytest.raises(ValueError, match="2021 panel"):  # a month without its days
        parse_fed_calendar(FED_CALENDAR.replace('<div class="fomc-meeting__date col-xs-4">26-27</div>', ""))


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


def test_screen_day_fails_on_a_fed_meeting_alone() -> None:
    # No earnings anywhere near. The January 2019 meeting ran over Tuesday 29
    # and Wednesday 30, and both days fail.
    first_day = screen_day(date(2019, 1, 29), MEETINGS, {})
    assert first_day["midweek"] is True
    assert first_day["fed_meetings_that_day"] == ["January 29-30 Meeting - 2019"]
    assert first_day["passes"] is False
    assert screen_day(date(2019, 1, 30), MEETINGS, {})["passes"] is False
    # Thursday 31, the day after the meeting ended, is not a meeting day.
    day_after = screen_day(date(2019, 1, 31), MEETINGS, {})
    assert day_after["fed_meetings_that_day"] == []
    assert day_after["passes"] is True
    # A meeting that runs from one month into the next: Tuesday 30 April and Wednesday 1 May.
    assert screen_day(date(2019, 4, 30), MEETINGS, {})["passes"] is False
    assert screen_day(date(2019, 5, 1), MEETINGS, {})["passes"] is False
    assert screen_day(date(2019, 5, 2), MEETINGS, {})["passes"] is True


def test_screen_day_fails_on_nearby_earnings_alone() -> None:
    wednesday = date(2019, 3, 27)  # no Fed meeting on or near this day

    def passes(filed: date) -> bool:
        result = screen_day(wednesday, MEETINGS, {"INTC": [filed]})
        assert result["fed_meetings_that_day"] == []
        return bool(result["passes"])

    assert passes(date(2019, 3, 26)) is False  # results filed the day before
    assert passes(date(2019, 3, 27)) is False  # the same day
    assert passes(date(2019, 3, 28)) is False  # the day after
    assert passes(date(2019, 3, 25)) is True  # Monday: two business days before
    assert passes(date(2019, 3, 29)) is True  # Friday: two business days after
    # Business days, not calendar days: for a Tuesday, the Friday before is two
    # business days away (passes) and the Monday before is one (fails).
    tuesday = date(2019, 3, 26)
    assert screen_day(tuesday, MEETINGS, {"INTC": [date(2019, 3, 22)]})["passes"] is True
    assert screen_day(tuesday, MEETINGS, {"INTC": [date(2019, 3, 25)]})["passes"] is False


def test_screen_day_fails_on_a_monday_or_friday() -> None:
    assert screen_day(date(2019, 8, 30), [], {})["passes"] is False  # a Friday
    assert screen_day(date(2019, 12, 30), [], {})["passes"] is False  # a Monday
    assert screen_day(date(2019, 8, 29), [], {})["passes"] is True  # the Thursday before


def fake_sources(name: str, url: str) -> bytes:
    """Stand-ins for the web pages the screen reads, keyed by the name they are saved under."""
    apple_number = day_choice.SEC_COMPANY_NUMBERS["AAPL"]
    older_file = f"CIK{apple_number}-submissions-001.json"
    pages: dict[str, str] = {
        "nasdaq_sample_folder.html": LISTING,
        "fed_calendar.html": FED_CALENDAR,  # covers 2021 and 2020 only
        "fed_meetings_2019.html": FED_PAGE,
        "sec_AAPL.json": json.dumps(
            {
                "tickers": ["AAPL"],
                "filings": {
                    "recent": {
                        "form": ["8-K", "8-K"],
                        # The first is inside the dates screened; the second is too late to matter.
                        "filingDate": ["2020-04-30", "2021-07-27"],
                        "items": ["2.02,9.01", "2.02,9.01"],
                    },
                    "files": [
                        {"name": older_file, "filingFrom": "2015-01-01", "filingTo": "2019-12-31"},
                        {"name": "too-old.json", "filingFrom": "2000-01-01", "filingTo": "2014-12-31"},
                    ],
                },
            }
        ),
        f"sec_AAPL_{older_file}": json.dumps(
            {"form": ["8-K", "8-K"], "filingDate": ["2019-01-29", "2019-03-25"], "items": ["2.02", "8.01"]}
        ),
    }
    return pages[name].encode()  # a KeyError here means the screen asked for a page it should not need


@pytest.fixture
def screen_offline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(day_choice, "fetch", fake_sources)
    monkeypatch.setattr(config, "TICKERS", ("AAPL",))
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(config, "TRADE_DATE", date(2019, 3, 27))
    return tmp_path


def test_run_screens_every_dated_day_file(screen_offline: Path) -> None:
    result = day_choice.run()
    assert [(day["date"], day["file"], day["passes"]) for day in result["days"]] == [
        ("2019-01-30", "01302019.NASDAQ_ITCH50.gz", False),  # Fed meeting, and earnings the evening before
        ("2019-03-27", "03272019.NASDAQ_ITCH50.gz", True),
        ("2021-07-13", "S071321-v50.txt.gz", True),  # the other way of naming a day is screened too
    ]
    assert result["days"][0]["fed_meetings_that_day"] == ["January 29-30 Meeting - 2019"]
    assert result["days"][0]["earnings_within_one_business_day"] == [{"ticker": "AAPL", "filed": "2019-01-29"}]
    assert result["days_that_pass"] == ["2019-03-27", "2021-07-13"]
    assert result["chosen"] == "2019-03-27"
    assert [entry["file"] for entry in result["files_not_screened"]] == ["itch50_05_15.gz", "S010303-v2.zip"]
    # 2021 comes from the calendar page, 2019 from its own page.
    assert [meeting["heading"] for meeting in result["fed_meetings"]] == [
        "January 29-30 Meeting - 2019",
        "April/May 30-1 Meeting - 2019",
        "October 4 (unscheduled) - 2019",
        "January 26-27 - 2021",
        "July 27-28* - 2021",
    ]
    # Earnings filings come from the older file that overlaps the days screened
    # (2019-01-29) and from the recent block (2020-04-30). The window runs from a
    # week before the first day to a week after the last, 2019-01-23 to
    # 2021-07-20, so the filing of 2021-07-27 is left out.
    assert result["earnings_filings"] == {"AAPL": ["2019-01-29", "2020-04-30"]}
    assert json.loads((screen_offline / "day_choice.json").read_text()) == result


def test_run_refuses_a_configured_day_that_fails_the_screen(
    screen_offline: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(config, "TRADE_DATE", date(2019, 1, 30))
    with pytest.raises(ValueError, match="does not pass the screen"):
        day_choice.run()


def test_run_refuses_a_configured_file_that_nasdaq_does_not_list_for_the_day(
    screen_offline: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The day passes the screen, but the file name in the settings is not the
    # one in Nasdaq's folder for that day (here: day and month the wrong way round).
    monkeypatch.setattr(config, "ITCH_FILENAME", "27032019.NASDAQ_ITCH50.gz")
    with pytest.raises(ValueError, match="is not what Nasdaq's folder lists for 2019-03-27"):
        day_choice.run()
    assert not (screen_offline / "day_choice.json").exists()  # nothing was written


def test_a_year_with_no_meetings_found_stops_the_screen(
    screen_offline: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The page for 2019 comes back without a single meeting heading (a changed
    # layout, say). Carrying on would let every 2019 meeting day pass.
    def no_headings(name: str, url: str) -> bytes:
        if name == "fed_meetings_2019.html":
            return b"<html><body><p>Page not found</p></body></html>"
        return fake_sources(name, url)

    monkeypatch.setattr(day_choice, "fetch", no_headings)
    with pytest.raises(ValueError, match="no FOMC meetings found for 2019"):
        day_choice.run()


def test_the_sec_file_must_be_for_the_right_company(screen_offline: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def wrong_company(name: str, url: str) -> bytes:
        if name == "sec_AAPL.json":
            return json.dumps({"tickers": ["MSFT"], "filings": {"recent": {}, "files": []}}).encode()
        return fake_sources(name, url)

    monkeypatch.setattr(day_choice, "fetch", wrong_company)
    with pytest.raises(ValueError, match="not AAPL"):
        day_choice.run()
