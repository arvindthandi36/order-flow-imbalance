"""Why this trading day? Screen Nasdaq's sample days against the calendar.

Run with:  python -m ofi.day_choice

Nasdaq publishes a handful of full trading days as sample files. This script
checks each of them against three public sources and writes the outcome to
results/day_choice.json:

* Nasdaq's sample folder listing: which days exist and how big the files are;
* the Federal Reserve's lists of FOMC meetings (the committee that sets US
  interest rates) for the years involved;
* the SEC's filing index of each of the five companies. A quarterly earnings
  release is filed as Form 8-K under Item 2.02, "Results of Operations and
  Financial Condition".

A day passes the screen if it is a Tuesday, Wednesday or Thursday, is not a day
of an FOMC meeting, and none of the five companies filed an Item 2.02 report on
that day or within one business day of it.
"""

from __future__ import annotations

import html
import json
import re
from datetime import date, timedelta
from typing import Any

from ofi import config
from ofi.download import fetch_small_file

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
MONTHS: dict[str, int] = {
    name: number
    for number, name in enumerate(
        ["January", "February", "March", "April", "May", "June", "July", "August", "September",
         "October", "November", "December"],
        start=1,
    )
}  # fmt: skip


def parse_listing(page: str) -> list[dict[str, Any]]:
    """Find the daily sample files in Nasdaq's folder listing.

    The files are named MMDDYYYY.NASDAQ_ITCH50.gz and the listing shows each
    file's size in bytes just before its link.
    """
    found = re.findall(r'(\d+)\s+<A HREF="[^"]*">((\d{2})(\d{2})(\d{4})\.NASDAQ_ITCH50\.gz)</A>', page)
    files = [
        {"file": name, "date": date(int(year), int(month), int(day)), "bytes": int(size)}
        for size, name, month, day, year in found
    ]
    return sorted(files, key=lambda entry: entry["date"])


def parse_fed_meetings(page: str) -> list[dict[str, Any]]:
    """Read the meeting headings of a Federal Reserve "FOMC historical" page.

    Headings look like "January 29-30 Meeting - 2019", "April/May 30-1 Meeting
    - 2019" (a meeting that starts in one month and ends in the next) and
    "October 4 (unscheduled) - 2019".
    """
    meetings = []
    for raw in re.findall(r"<h5[^>]*>(.*?)</h5>", page, flags=re.DOTALL | re.IGNORECASE):
        heading = re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", raw))).strip()
        match = re.fullmatch(
            r"([A-Za-z]+)(?:/([A-Za-z]+))? (\d{1,2})(?:-(\d{1,2}))? (.*) - (\d{4})", heading
        )
        if match is None:
            continue
        first_month, last_month, first_day, last_day, kind, year = match.groups()
        start = date(int(year), MONTHS[first_month], int(first_day))
        end = date(int(year), MONTHS[last_month or first_month], int(last_day or first_day))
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


def run() -> dict[str, Any]:
    """Screen every sample day and write results/day_choice.json."""
    listing = fetch("nasdaq_sample_folder.html", config.ITCH_FOLDER_URL)
    files = parse_listing(listing.decode("utf-8", "replace"))
    days = [entry["date"] for entry in files]
    first, last = min(days) - timedelta(days=7), max(days) + timedelta(days=7)

    meetings: list[dict[str, Any]] = []
    for year in sorted({day.year for day in days}):
        page = fetch(f"fed_meetings_{year}.html", FED_MEETINGS_URL.format(year=year))
        meetings += parse_fed_meetings(page.decode("utf-8", "replace"))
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
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (config.RESULTS_DIR / "day_choice.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    for entry in run()["days"]:
        reasons = []
        if not entry["midweek"]:
            reasons.append(f"a {entry['weekday']}")
        reasons += entry["fed_meetings_that_day"]
        reasons += [f"{e['ticker']} earnings filed {e['filed']}" for e in entry["earnings_within_one_business_day"]]
        verdict = "PASSES" if entry["passes"] else "fails: " + "; ".join(reasons)
        print(f"{entry['date']} {entry['weekday']:<9} {entry['bytes']:>13,} bytes  {verdict}")
