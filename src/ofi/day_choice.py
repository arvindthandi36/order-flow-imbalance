"""Why this trading day? Screen Nasdaq's sample days against the calendar.

Run with:  python -m ofi.day_choice

Nasdaq publishes some full trading days as sample files. This script checks
every one whose name states its date against three public sources and writes
the outcome to results/day_choice.json:

* Nasdaq's sample folder listing: which days exist and how big the files are;
* the Federal Reserve's lists of FOMC meetings (the committee that sets US
  interest rates) for the years involved;
* the SEC's filing index of each of the five companies. A quarterly earnings
  release is filed as Form 8-K under Item 2.02, "Results of Operations and
  Financial Condition".

A day passes the screen if it is a Tuesday, Wednesday or Thursday, is not a day
of an FOMC meeting, and none of the five companies filed an Item 2.02 report on
that day or within one business day of it.

The screen is a first filter, not a full news check: it knows nothing about
other scheduled releases (inflation or jobs figures, for example), company
news, or the day after a Fed decision. More than one day can pass it.
"""

from __future__ import annotations

import html
import json
import re
from datetime import date, timedelta
from typing import Any

from ofi import config
from ofi.download import fetch_small_file
from ofi.files import write_json

# The Federal Reserve lists recent years' meetings on one calendar page, and
# gives each older year a page of its own.
FED_CALENDAR_URL: str = "https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm"
FED_MEETINGS_URL: str = "https://www.federalreserve.gov/monetarypolicy/fomchistorical{year}.htm"
SEC_FILINGS_URL: str = "https://data.sec.gov/submissions/{name}"

# The SEC's company number (CIK) for each ticker. The script checks each one
# against the ticker list in the file the SEC returns for it.
SEC_COMPANY_NUMBERS: dict[str, str] = {
    "AAPL": "0000320193",
    "AMZN": "0001018724",
    "GOOG": "0001652044",
    "INTC": "0000050863",
    "MSFT": "0000789019",
}
EARNINGS_ITEM: str = "2.02"
MIDWEEK: tuple[str, ...] = ("Tuesday", "Wednesday", "Thursday")
MONTH_NUMBERS: dict[str, int] = {
    name: number
    for number, name in enumerate(
        ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], start=1
    )
}


def month_number(name: str) -> int:
    """The number of a month from its English name or abbreviation ("April", "Apr")."""
    return MONTH_NUMBERS[name[:3]]


def plain_text(fragment: str) -> str:
    """The text of a piece of a web page: tags removed, runs of spaces made single."""
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", fragment))).strip()


def parse_listing(page: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Sort the files in Nasdaq's folder listing into day files and the rest.

    A day file holds one full day of ITCH 5.0 messages. Nasdaq has named such
    files in two ways that state the date:

        MMDDYYYY.NASDAQ_ITCH50.gz    for example 03272019.NASDAQ_ITCH50.gz
        SMMDDYY-v50.txt.gz           for example S071321-v50.txt.gz

    Returns the day files, sorted by date, and then every other file in the
    folder with the reason it is left out of the screen. Small companion files
    (checksums ending ".md5sum", markers ending ".done") and sub-folders are
    ignored. The listing shows each file's size in bytes just before its link.
    """
    day_files: list[dict[str, Any]] = []
    left_out: list[dict[str, Any]] = []
    for size, name in re.findall(r'(\d+)\s+<A HREF="[^"]*">([^<]+)</A>', page):
        if name.endswith((".md5sum", ".done")):
            continue
        entry: dict[str, Any] = {"file": name, "bytes": int(size)}
        long_name = re.fullmatch(r"(\d{2})(\d{2})(\d{4})\.NASDAQ_ITCH50\.gz", name)
        short_name = re.fullmatch(r"S(\d{2})(\d{2})(\d{2})-v50\.txt\.gz", name)
        if long_name:
            month, day, year = (int(part) for part in long_name.groups())
            day_files.append({**entry, "date": date(year, month, day)})
        elif short_name:
            month, day, year = (int(part) for part in short_name.groups())
            day_files.append({**entry, "date": date(2000 + year, month, day)})
        elif re.fullmatch(r"itch50_\d{2}_\d{2}\.gz", name):
            left_out.append({**entry, "reason": "the name gives a month and a day but no year"})
        else:
            left_out.append({**entry, "reason": "not named as a full day of ITCH 5.0 messages"})
    return sorted(day_files, key=lambda entry: entry["date"]), left_out


def parse_fed_meetings(page: str) -> list[dict[str, Any]]:
    """Read the meeting headings of a Federal Reserve "FOMC historical" page.

    Headings look like "January 29-30 Meeting - 2019", "April/May 30-1 Meeting
    - 2019" (a meeting that starts in one month and ends in the next) and
    "October 4 (unscheduled) - 2019". A heading that cannot be read stops the
    script: skipping it could let a meeting day pass the screen unnoticed.
    """
    meetings = []
    for raw in re.findall(r"<h5[^>]*>(.*?)</h5>", page, flags=re.DOTALL | re.IGNORECASE):
        heading = plain_text(raw)
        match = re.fullmatch(
            r"([A-Za-z]+)(?:/([A-Za-z]+))? (\d{1,2})(?:-(\d{1,2}))? (.*) - (\d{4})", heading
        )
        if match is None:
            raise ValueError(f"cannot read the Federal Reserve heading {heading!r}")
        first_month, last_month, first_day, last_day, kind, year = match.groups()
        start = date(int(year), month_number(first_month), int(first_day))
        end = date(int(year), month_number(last_month or first_month), int(last_day or first_day))
        meetings.append({"heading": heading, "kind": kind, "first_day": start, "last_day": end})
    return meetings


def parse_fed_calendar(page: str) -> list[dict[str, Any]]:
    """Read the Federal Reserve's meeting calendar page, which covers recent years.

    Each year has a panel headed, for example, "2025 FOMC Meetings". In it
    every meeting has a month ("January", or "Apr/May" for a meeting that
    starts in one month and ends in the next) and its days: "28-29", "18-19*"
    (the star marks a meeting with economic projections), "30-1", or
    "22 (notation vote)". Anything that cannot be read stops the script.
    """
    meetings = []
    # With one group in the pattern, re.split returns
    # [text before the first panel, year, panel, year, panel, ...].
    pieces = re.split(r"<h4>\s*<a[^>]*>(\d{4}) FOMC Meetings</a>\s*</h4>", page)
    for year, panel in zip(pieces[1::2], pieces[2::2]):
        months = re.findall(r"fomc-meeting__month[^>]*>(.*?)</div>", panel, flags=re.DOTALL)
        days = re.findall(r"fomc-meeting__date[^>]*>(.*?)</div>", panel, flags=re.DOTALL)
        if not months or len(months) != len(days):
            raise ValueError(f"cannot read the {year} panel of the Federal Reserve calendar")
        for month_text, day_text in zip(map(plain_text, months), map(plain_text, days)):
            heading = f"{month_text} {day_text} - {year}"
            match = re.fullmatch(r"(\d{1,2})(?:-(\d{1,2}))?\*?(?: \((.+)\))?", day_text)
            if match is None or not re.fullmatch(r"[A-Za-z]+(/[A-Za-z]+)?", month_text):
                raise ValueError(f"cannot read the Federal Reserve calendar entry {heading!r}")
            first_day, last_day, note = match.groups()
            first_month, _, last_month = month_text.partition("/")
            start = date(int(year), month_number(first_month), int(first_day))
            end = date(int(year), month_number(last_month or first_month), int(last_day or first_day))
            kind = f"({note})" if note else "Meeting"
            meetings.append({"heading": heading, "kind": kind, "first_day": start, "last_day": end})
    return meetings


def earnings_filing_dates(filings: dict[str, list[Any]]) -> list[date]:
    """Dates of Form 8-K filings that report results (Item 2.02).

    `filings` is one block of the SEC's filing index: parallel lists, where
    entry i of each list describes filing i.
    """
    return sorted(
        date.fromisoformat(filed)
        for form, filed, items in zip(filings["form"], filings["filingDate"], filings["items"])
        if form == "8-K" and EARNINGS_ITEM in items.split(",")
    )


def business_days_between(first: date, second: date) -> int:
    """Number of weekdays (Monday to Friday) from `first` to `second`.

    Counts the steps, so the same day gives 0 and Friday to Monday gives 1.
    Public holidays are not known to this function and count as business days.
    """
    start, end = sorted((first, second))
    steps = 0
    while start < end:
        start += timedelta(days=1)
        if start.weekday() < 5:  # Monday is 0, Friday is 4
            steps += 1
    return steps


def screen_day(
    day: date, meetings: list[dict[str, Any]], earnings: dict[str, list[date]]
) -> dict[str, Any]:
    """Apply the three tests to one day and say whether it passes."""
    weekday = day.strftime("%A")
    fed = [meeting["heading"] for meeting in meetings if meeting["first_day"] <= day <= meeting["last_day"]]
    nearby_earnings = [
        {"ticker": ticker, "filed": filed.isoformat()}
        for ticker, dates in earnings.items()
        for filed in dates
        if business_days_between(filed, day) <= 1
    ]
    return {
        "date": day.isoformat(),
        "weekday": weekday,
        "midweek": weekday in MIDWEEK,
        "fed_meetings_that_day": fed,
        "earnings_within_one_business_day": nearby_earnings,
        "passes": weekday in MIDWEEK and not fed and not nearby_earnings,
    }


def fetch(name: str, url: str) -> bytes:
    """Download one calendar source, once, and record it in the manifest."""
    return fetch_small_file(url, config.CALENDAR_DIR / name, config.MANIFEST_PATH, f"calendar/{name}")


def company_earnings_dates(ticker: str, first: date, last: date) -> list[date]:
    """Item 2.02 filing dates of one company between `first` and `last`."""
    number = SEC_COMPANY_NUMBERS[ticker]
    index = json.loads(fetch(f"sec_{ticker}.json", SEC_FILINGS_URL.format(name=f"CIK{number}.json")))
    if ticker not in index["tickers"]:
        raise ValueError(f"SEC company {number} lists tickers {index['tickers']}, not {ticker}")
    blocks = [index["filings"]["recent"]]
    # Older filings are kept in separate files, each covering a range of dates.
    for older in index["filings"]["files"]:
        if date.fromisoformat(older["filingFrom"]) <= last and date.fromisoformat(older["filingTo"]) >= first:
            blocks.append(
                json.loads(fetch(f"sec_{ticker}_{older['name']}", SEC_FILINGS_URL.format(name=older["name"])))
            )
    dates = {filed for block in blocks for filed in earnings_filing_dates(block)}
    return sorted(filed for filed in dates if first <= filed <= last)


def fed_meetings(years: list[int]) -> list[dict[str, Any]]:
    """The FOMC meetings of the given years, from whichever page lists each year."""
    calendar = parse_fed_calendar(fetch("fed_calendar.html", FED_CALENDAR_URL).decode("utf-8", "replace"))
    meetings: list[dict[str, Any]] = []
    for year in years:
        in_year = [meeting for meeting in calendar if meeting["first_day"].year == year]
        if not in_year:  # a year that has left the calendar page has a page of its own
            page = fetch(f"fed_meetings_{year}.html", FED_MEETINGS_URL.format(year=year))
            in_year = parse_fed_meetings(page.decode("utf-8", "replace"))
        if not in_year:
            raise ValueError(f"no FOMC meetings found for {year}")
        meetings += in_year
    return meetings


def run() -> dict[str, Any]:
    """Screen every dated sample day and write results/day_choice.json."""
    listing = fetch("nasdaq_sample_folder.html", config.ITCH_FOLDER_URL)
    files, left_out = parse_listing(listing.decode("utf-8", "replace"))
    days = [entry["date"] for entry in files]
    first, last = min(days) - timedelta(days=7), max(days) + timedelta(days=7)
    meetings = fed_meetings(sorted({day.year for day in days}))
    earnings = {ticker: company_earnings_dates(ticker, first, last) for ticker in config.TICKERS}

    screened = [
        {**screen_day(entry["date"], meetings, earnings), "file": entry["file"], "bytes": entry["bytes"]}
        for entry in files
    ]
    result = {
        "rule": "Tuesday to Thursday, no FOMC meeting that day, no Item 2.02 (earnings) filing "
        "by any of the five companies within one business day",
        "tickers": list(config.TICKERS),
        "days": screened,
        "files_not_screened": left_out,
        "days_that_pass": [entry["date"] for entry in screened if entry["passes"]],
        "chosen": config.TRADE_DATE.isoformat(),
        "fed_meetings": [
            {**meeting, "first_day": meeting["first_day"].isoformat(), "last_day": meeting["last_day"].isoformat()}
            for meeting in meetings
        ],
        "earnings_filings": {
            ticker: [filed.isoformat() for filed in dates] for ticker, dates in earnings.items()
        },
    }
    if config.TRADE_DATE.isoformat() not in result["days_that_pass"]:
        raise ValueError(f"the configured day {config.TRADE_DATE} does not pass the screen")
    # The download uses the file name written in ofi/config.py. It must be the
    # file that Nasdaq's folder lists for the chosen day.
    listed = [entry["file"] for entry in files if entry["date"] == config.TRADE_DATE]
    if config.ITCH_FILENAME not in listed:
        raise ValueError(
            f"the configured file {config.ITCH_FILENAME} is not what Nasdaq's folder lists "
            f"for {config.TRADE_DATE}: {listed}"
        )
    write_json(config.RESULTS_DIR / "day_choice.json", result)
    return result


if __name__ == "__main__":
    outcome = run()
    for entry in outcome["days"]:
        reasons = []
        if not entry["midweek"]:
            reasons.append(f"a {entry['weekday']}")
        reasons += entry["fed_meetings_that_day"]
        reasons += [f"{e['ticker']} earnings filed {e['filed']}" for e in entry["earnings_within_one_business_day"]]
        verdict = "PASSES" if entry["passes"] else "fails: " + "; ".join(reasons)
        print(f"{entry['date']} {entry['weekday']:<9} {entry['bytes']:>14,} bytes  {verdict}")
    for entry in outcome["files_not_screened"]:
        print(f"not screened: {entry['file']} ({entry['bytes']:,} bytes): {entry['reason']}")
    print(f"days that pass: {', '.join(outcome['days_that_pass'])}; chosen: {outcome['chosen']}")
