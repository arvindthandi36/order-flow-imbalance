"""Write README.md and INTERVIEW_NOTES.md from their templates and the saved results.

Run with:  python -m ofi.report

No number in either document is typed by hand. The templates in
docs/templates hold the words; wherever a number belongs they hold a
placeholder in double curly brackets, which is filled in from the files in
results/ (and data/manifest.json) when this runs. There are two kinds:

    {{regressions: days / 2019-03-27 / stocks / AAPL / windows / 10s / same_window / r_squared | .3f}}

        The value found by following those keys in results/regressions.json,
        printed with Python's format `.3f`. A step `* 1000` before the format
        multiplies first: `| * 1000 | .3f`. A number in a list is reached by
        its position, counted from 0.

    {{table: main_results}}

        A table (or a sentence of counts) built by the function of that name
        in this file, again only from the saved results.

Printing a number to a fixed number of digits is the only rounding there is,
and the files in results/ keep every digit. A placeholder that names a key
which does not exist stops the run: nothing is left blank or guessed. A key
that itself contains a slash or a bar cannot be reached this way (some file
names in data/manifest.json do); a table function has to read those.

What is and is not filled in: every number quoted to digits, and every count
("7 of the 10"). Plain statements in the templates that sum the numbers up
in words ("tight", "the direction is confirmed") are fixed text and
were checked against the results; they would not change by themselves if
the data did.
"""

from __future__ import annotations

import json
import math
import re
import statistics
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ofi import config

PLACEHOLDER = re.compile(r"\{\{(.+?)\}\}", re.DOTALL)
DOCUMENTS: tuple[str, ...] = ("README.md", "INTERVIEW_NOTES.md")
MAIN_DAY, SECOND_DAY = "2019-03-27", "2012-06-21"
DAY_NAMES: dict[str, str] = {MAIN_DAY: "27 March 2019", SECOND_DAY: "21 June 2012"}


def template_folder() -> Path:
    return config.REPO_ROOT / "docs" / "templates"


def sources() -> dict[str, Path]:
    """The name a placeholder uses for each file of saved numbers."""
    names = ("day_choice", "lobster_files", "order_books", "day_checks", "session_profile", "imbalance",
             "regressions", "quantlab")
    found = {name: config.RESULTS_DIR / f"{name}.json" for name in names}
    found["manifest"] = config.MANIFEST_PATH
    return found


class Results:
    """The saved numbers, each file read once, the first time it is asked for."""

    def __init__(self) -> None:
        self._read: dict[str, Any] = {}

    def file(self, name: str) -> Any:
        if name not in self._read:
            paths = sources()
            if name not in paths:
                raise KeyError(f"no file of results is called {name!r}; the names are {sorted(paths)}")
            self._read[name] = json.loads(paths[name].read_text())
        return self._read[name]

    def at(self, name: str, *keys: str | int) -> Any:
        """The value reached by following `keys` into the file called `name`."""
        value = self.file(name)
        for position, key in enumerate(keys):
            try:
                value = value[int(key)] if isinstance(value, list) else value[str(key)]
            except (KeyError, IndexError, ValueError):
                followed = " / ".join(str(part) for part in keys[: position + 1])
                raise KeyError(f"{name} has nothing at {followed}") from None
        return value


def formatted(value: Any, steps: list[str]) -> str:
    """Apply the steps after the path: any number of `* factor`, then at most one format."""
    if isinstance(value, (dict, list)):
        raise ValueError("a placeholder must end at one value, not at a group of them")
    if value is None or isinstance(value, bool) or (isinstance(value, float) and not math.isfinite(value)):
        raise ValueError(f"a placeholder must end at a number or at text, not at {value!r}")
    for position, step in enumerate(steps):
        if not step:
            raise ValueError("an empty step after a bar")
        if step.startswith("*"):
            value = value * float(step[1:])
        elif position == len(steps) - 1:
            return format(value, step)
        else:
            raise ValueError(f"the format {step!r} must come last")
    if steps:
        raise ValueError("a factor must be followed by a format, so that the digits printed are chosen")
    return str(value)


def fill(text: str, results: Results, tables: dict[str, Callable[[Results], str]]) -> str:
    """Replace every placeholder in `text`."""

    def replace(match: re.Match[str]) -> str:
        source, colon, rest = match.group(1).partition(":")
        source = source.strip()
        if not colon:
            raise ValueError(f"the placeholder {match.group(0)!r} has no colon")
        if source == "table":
            name = rest.strip()
            if name not in tables:
                raise KeyError(f"no table is called {name!r}; the names are {sorted(tables)}")
            return tables[name](results)
        path, *steps = (part.strip() for part in rest.split("|"))
        keys = [key.strip() for key in path.split("/")]
        return formatted(results.at(source, *keys), steps)

    return PLACEHOLDER.sub(replace, text)


# ---------------------------------------------------------------------------
# Tables. Each takes the saved results and returns Markdown.
# ---------------------------------------------------------------------------


def markdown_table(header: list[str], rows: list[list[str]], right_from: int = 1) -> str:
    """A Markdown table whose columns from `right_from` on are right-aligned."""
    rule = ["---" if column < right_from else "---:" for column in range(len(header))]
    lines = [header, rule, *rows]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def interval(pair: list[float], spec: str, factor: float = 1.0) -> str:
    return f"[{format(pair[0] * factor, spec)}, {format(pair[1] * factor, spec)}]"


def stocks_of(results: Results, day: str) -> list[str]:
    return list(results.at("regressions", "days", day, "stocks"))


def line_of(results: Results, day: str, ticker: str, seconds: int, which: str) -> dict[str, Any]:
    windows = results.at("regressions", "days", day, "stocks", ticker, "windows", f"{seconds}s")
    found: dict[str, Any] = windows[which]
    return found


def main_results(results: Results) -> str:
    """Price change on the imbalance of the same 10 second window: one row per stock and day."""
    rows = []
    for day in (MAIN_DAY, SECOND_DAY):
        for ticker in stocks_of(results, day):
            fit = line_of(results, day, ticker, 10, "same_window")
            rows.append([
                DAY_NAMES[day],
                ticker,
                f"{fit['windows']:,}",
                f"{fit['average_depth_shares']:,.1f}",
                f"{fit['slope_ticks_per_share'] * 1000:.3f}",
                interval(fit["slope_interval_95"], ".3f", 1000),
                interval(fit["slope_interval_95_bootstrap"], ".3f", 1000),
                f"{fit['r_squared']:.3f}",
                interval(fit["r_squared_interval_95"], ".3f"),
            ])
    header = ["Day", "Stock", "Windows", "Average depth (shares)", "Slope (ticks per 1,000 shares)",
              "95% interval (Newey-West)", "95% interval (bootstrap)", "R²", "95% interval of R² (bootstrap)"]
    return markdown_table(header, rows, right_from=2)


def r_squared_summary(results: Results) -> str:
    """The average and the range of the ten R² values of the main table, by day."""
    parts = []
    for day in (MAIN_DAY, SECOND_DAY):
        values = {t: line_of(results, day, t, 10, "same_window")["r_squared"] for t in stocks_of(results, day)}
        low, high = min(values, key=values.__getitem__), max(values, key=values.__getitem__)
        mean = sum(values.values()) / len(values)
        parts.append(
            f"on {DAY_NAMES[day]} the average R² of the five stocks is {mean:.3f}, "
            f"from {values[low]:.3f} ({low}) to {values[high]:.3f} ({high})"
        )
    return "; ".join(parts)


def half_hour_r_squared(results: Results) -> str:
    """The average over stocks of the average R² of the half-hour fits, by day: the paper's way of counting."""
    parts = []
    for day in (MAIN_DAY, SECOND_DAY):
        values = [line_of(results, day, t, 10, "by_half_hour")["average_r_squared"] for t in stocks_of(results, day)]
        parts.append(f"{sum(values) / len(values):.3f} on {DAY_NAMES[day]}")
    return " and ".join(parts)


def stock_day_names(results: Results) -> list[str]:
    return [f"{ticker} on {DAY_NAMES[day]}" for day in (MAIN_DAY, SECOND_DAY) for ticker in stocks_of(results, day)]


def listed(names: list[str]) -> str:
    """Names joined as a phrase: "a", "a and b", "a, b and c"; "none" if there are none."""
    if not names:
        return "none"
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def day_check_sentence(results: Results) -> str:
    """What the checks of the books found in regular hours, by day, added over the five stocks."""
    parts = []
    for day in (MAIN_DAY, SECOND_DAY):
        stocks = results.at("day_checks", "days", day, "stocks")
        checks = [stocks[ticker]["regular_hours"]["checks"] for ticker in stocks]

        def total(key: str) -> int:
            return sum(int(check[key]) for check in checks)

        comparable = total("executions") - total("executions_with_no_row_before")
        sentence = (
            f"on {DAY_NAMES[day]}, {total('executions_at_best'):,} of the {comparable:,} executions of displayed "
            f"orders that can be compared happened at the best bid or ask"
        )
        if total("executions_with_no_row_before"):
            sentence += (f" ({total('executions_with_no_row_before')} more are the first row of their file, with no "
                         f"book before them)")
        sentence += (
            f", {total('rows_crossed') + total('rows_locked'):,} of {total('rows'):,} rows have the bid at or above "
            f"the ask, and {total('rows_not_explained_by_their_event'):,} rows show a change in the ten visible "
            f"levels that their own message does not explain"
        )
        parts.append(sentence)
    return "; ".join(parts)


def row_by_row_sentence(results: Results) -> str:
    """How far R² moves on the main day when the imbalance is computed row by row, stock by stock."""
    changes = {}
    for ticker in stocks_of(results, MAIN_DAY):
        by_state = line_of(results, MAIN_DAY, ticker, 10, "same_window")["r_squared"]
        by_row = line_of(results, MAIN_DAY, ticker, 10, "imbalance_row_by_row")["r_squared"]
        changes[ticker] = (by_state, by_row)
    most = max(changes, key=lambda ticker: abs(changes[ticker][1] - changes[ticker][0]))
    least = min(changes, key=lambda ticker: abs(changes[ticker][1] - changes[ticker][0]))
    return (
        f"R² moves most for {most} ({changes[most][0]:.4f} by state, {changes[most][1]:.4f} row by row) and least "
        f"for {least} ({changes[least][0]:.4f} and {changes[least][1]:.4f})"
    )


def unchanged_price_shares(results: Results) -> str:
    """Per stock-day, the share of the absolute imbalance that comes from events moving no best price."""
    rows = []
    for ticker in stocks_of(results, MAIN_DAY):
        cells = [ticker]
        for day in (MAIN_DAY, SECOND_DAY):
            share = results.at("imbalance", "days", day, ticker, "in_analysis_window",
                               "share_of_absolute_imbalance_at_unchanged_prices")
            cells.append(f"{share:.1%}")
        rows.append(cells)
    return markdown_table(["Stock", DAY_NAMES[MAIN_DAY], DAY_NAMES[SECOND_DAY]], rows)


def window_lengths(results: Results) -> str:
    """R² and slope of the same-window line at 1, 10 and 60 seconds."""
    rows = []
    for day in (MAIN_DAY, SECOND_DAY):
        for ticker in stocks_of(results, day):
            fits = [line_of(results, day, ticker, seconds, "same_window") for seconds in (1, 10, 60)]
            rows.append([DAY_NAMES[day], ticker]
                        + [f"{fit['r_squared']:.3f}" for fit in fits]
                        + [f"{fit['slope_ticks_per_share'] * 1000:.3f}" for fit in fits])
    header = ["Day", "Stock", "R² 1 s", "R² 10 s", "R² 60 s", "Slope 1 s", "Slope 10 s", "Slope 60 s"]
    return markdown_table(header, rows, right_from=2)


def out_of_sample(results: Results) -> str:
    """Fitted on the first half of the hours kept, tested on the second half."""
    rows = []
    for day in (MAIN_DAY, SECOND_DAY):
        for ticker in stocks_of(results, day):
            halves = line_of(results, day, ticker, 10, "same_window")["fitted_on_first_half"]
            first, second = halves["first_half"], halves["second_half"]
            rows.append([
                DAY_NAMES[day],
                ticker,
                f"{first['slope_ticks_per_share'] * 1000:.3f}",
                f"{second['slope_ticks_per_share_fitted_there'] * 1000:.3f}",
                f"{first['r_squared']:.3f}",
                f"{second['r_squared_out_of_sample']:.3f}",
            ])
    header = ["Day", "Stock", "Slope fitted on the first half", "Slope if fitted on the second half",
              "R² in the first half", "Out-of-sample R² in the second half"]
    return markdown_table(header, rows, right_from=2)


def next_window(results: Results) -> str:
    """Does the imbalance of one 10 second window say anything about the price change of the next?"""
    rows = []
    for day in (MAIN_DAY, SECOND_DAY):
        for ticker in stocks_of(results, day):
            fit = line_of(results, day, ticker, 10, "next_window")
            rows.append([
                DAY_NAMES[day],
                ticker,
                f"{fit['slope_ticks_per_share'] * 1000:.4f}",
                interval(fit["slope_interval_95"], ".4f", 1000),
                f"{fit['correlation']:.4f}",
                f"{fit['r_squared']:.4f}",
                f"{fit['fitted_on_first_half']['second_half']['r_squared_out_of_sample']:.4f}",
            ])
    header = ["Day", "Stock", "Slope (ticks per 1,000 shares)", "95% interval of the slope", "Correlation",
              "R²", "Out-of-sample R²"]
    return markdown_table(header, rows, right_from=2)


def next_window_counts(results: Results) -> str:
    """How many of the ten next-window lines clear the bars a forecast has to clear, and which clear them all."""
    fits = [line_of(results, day, ticker, 10, "next_window")
            for day in (MAIN_DAY, SECOND_DAY) for ticker in stocks_of(results, day)]

    def leaves_out_zero(pair: list[float]) -> bool:
        return pair[0] > 0 or pair[1] < 0

    by_newey_west = [leaves_out_zero(fit["slope_interval_95"]) for fit in fits]
    by_bootstrap = [leaves_out_zero(fit["slope_interval_95_bootstrap"]) for fit in fits]
    positive = [fit["fitted_on_first_half"]["second_half"]["r_squared_out_of_sample"] > 0 for fit in fits]
    all_three = [name for name, a, b, c in zip(stock_day_names(results), by_newey_west, by_bootstrap, positive)
                 if a and b and c]
    return (
        f"The Newey-West 95% interval of the slope leaves out zero for {sum(by_newey_west)} of the {len(fits)} "
        f"stock-days and the bootstrap interval for {sum(by_bootstrap)}; the out-of-sample R² is above zero for "
        f"{sum(positive)} of {len(fits)}; the highest in-sample R² of the {len(fits)} is "
        f"{max(fit['r_squared'] for fit in fits):.4f}. All three tests are passed by {listed(all_three)}"
    )


def depth_law(results: Results) -> str:
    """The exponent of slope = c / depth^lambda: across the stocks, and within stocks."""
    rows = []
    days: list[tuple[str, dict[str, Any]]] = [
        (DAY_NAMES[day], results.at("regressions", "days", day, "depth_relation")) for day in (MAIN_DAY, SECOND_DAY)
    ]
    days.append(("Both days", results.at("regressions", "depth_relation_both_days")))
    for name, relation in days:
        across, within = relation["across_stocks"], relation["within_stocks"]
        rows.append([name, "across stocks: one point per stock", f"{across['points']}", f"{across['lam']:.2f}",
                     interval(across["lam_interval_95"], ".2f"), f"{across['c']:.2f}"])
        rows.append([name, "within stocks: one point per half hour, each stock its own c", f"{within['points']}",
                     f"{within['lam']:.2f}", interval(within["lam_interval_95"], ".2f"), "one per stock"])
    header = ["Day", "What is compared", "Points", "λ", "95% interval of λ", "c"]
    return markdown_table(header, rows, right_from=2)


def rank_sentence(results: Results) -> str:
    """The rank correlation of depth and slope across the five stocks of each day, with its exact chance."""
    parts = []
    for day in (MAIN_DAY, SECOND_DAY):
        relation = results.at("regressions", "days", day, "depth_relation", "across_stocks")
        parts.append(
            f"{relation['rank_correlation']:.2f} on {DAY_NAMES[day]} (the chance of a ranking at least this strong "
            f"among {relation['points']} unrelated points is {relation['rank_correlation_p_value']:.3f}, "
            f"{relation['rank_correlation_p_value_method']})"
        )
    return " and ".join(parts)


def low_to_high(values: list[float], spec: str) -> str:
    return f"{format(min(values), spec)} to {format(max(values), spec)}"


POLICY_NAMES: dict[str, str] = {"fixed": "fixed quotes", "inventory": "inventory-aware quotes"}
SETS: tuple[str, ...] = ("long_sessions", "study")
REAL_RULE: str = "rule_of_the_real_data"
EXTENDED_RULE: str = "empty_side_counted_as_no_shares"
SENDERS: dict[str, str] = {
    "market_maker": "the market maker's re-placed quotes",
    "noise_arrival": "noise traders' limit orders",
    "informed_arrival": "informed traders' orders",
    "liquidity_arrival": "liquidity traders' market orders",
}


def study_policies(results: Results, which: str = "long_sessions") -> dict[str, Any]:
    """The quoting policies of one set of simulated sessions: "long_sessions" or "study"."""
    return dict(results.at("quantlab", which, "policies"))


def study_line(policy: dict[str, Any], length: int, rule: str) -> dict[str, Any]:
    line = dict(policy["windows"][f"{length}s"][rule])
    if not line.get("fitted"):
        raise ValueError(f"the simulated exchange has no fitted line for {length} second windows under {rule}")
    return line


def each_policy(results: Results, value: Any, form: str, which: str = "long_sessions") -> str:
    """One value per quoting policy, in the order the results give them: "0.622 (fixed quotes) and 0.632 (...)"."""
    policies = study_policies(results, which)
    return listed([f"{value(policy):{form}} ({POLICY_NAMES[name]})" for name, policy in policies.items()])


def spanned(values: list[float], spec: str) -> str:
    """Lowest to highest, or the one value if they all print the same."""
    low, high = format(min(values), spec), format(max(values), spec)
    return low if low == high else f"{low} to {high}"


def quantlab_table(results: Results) -> str:
    """The results table of the simulated exchange: each set of sessions and quoting policy, then the real market.

    Ten second windows. The last row gives the lowest and the highest of the
    five stocks of the main day over the hours kept.
    """
    tickers = stocks_of(results, MAIN_DAY)
    fits = [line_of(results, MAIN_DAY, ticker, 10, "same_window") for ticker in tickers]
    kept = [results.at("session_profile", "days", MAIN_DAY, "stocks", ticker, "kept") for ticker in tickers]
    seconds = [period["minutes"] * 60 for period in kept]
    rows = []
    for which in SETS:
        length = results.at("quantlab", which, "session_seconds")
        for name, policy in study_policies(results, which).items():
            first, second = study_line(policy, 10, REAL_RULE), study_line(policy, 10, EXTENDED_RULE)
            rows.append([
                f"QuantLab, {policy['sessions']:,} sessions of {length} s, {POLICY_NAMES[name]}",
                f"{policy['share_of_time_with_bid_and_ask']:.1%}",
                f"{policy['average_depth_shares']:.2f}",
                f"{first['windows_with_both']:,} of {first['whole_windows_in_all_sessions']:,}",
                f"{first['slope_ticks_per_share']:.4f}",
                f"{first['slope_times_average_depth']:.3f}",
                f"{first['r_squared']:.3f} {interval(first['r_squared_interval_95'], '.3f')}",
                f"{second['windows_with_both']:,}",
                f"{second['slope_times_average_depth']:.3f}",
                f"{second['r_squared']:.3f}",
            ])
    rows.append([
        f"Nasdaq, {DAY_NAMES[MAIN_DAY]}, five stocks, hours kept",
        spanned([period["seconds_quoted"] / length for period, length in zip(kept, seconds)], ".1%"),
        low_to_high([fit["average_depth_shares"] for fit in fits], ",.1f"),
        f"{spanned([fit['windows'] for fit in fits], ',d')} of {seconds[0] // 10:,}",
        low_to_high([fit["slope_ticks_per_share"] for fit in fits], ".5f"),
        low_to_high([fit["slope_times_average_depth"] for fit in fits], ".3f"),
        low_to_high([fit["r_squared"] for fit in fits], ".3f"),
        "the same windows",
        "the same",
        "the same",
    ])
    header = ["", "Time with a bid and an ask", "Average depth (shares a side)", "Windows used",
              "Slope (ticks per share)", "Slope × depth", "R² [95% interval]", "Empty side as no shares: windows",
              "Empty side as no shares: slope × depth", "Empty side as no shares: R²"]
    return markdown_table(header, rows, right_from=1)


def quantlab_comparison(results: Results) -> str:
    """The simulated and the real R² and slope times depth at 10 seconds, by the rule of the real data."""
    fits = [line_of(results, MAIN_DAY, ticker, 10, "same_window") for ticker in stocks_of(results, MAIN_DAY)]
    values = [fit["r_squared"] for fit in fits]
    products = [fit["slope_times_average_depth"] for fit in fits]

    def of(key: str, which: str) -> str:
        return each_policy(results, lambda p: study_line(p, 10, REAL_RULE)[key], ".3f", which)

    return (
        f"R² is {of('r_squared', 'long_sessions')} in the long sessions and {of('r_squared', 'study')} in the study's "
        f"own, against {low_to_high(values, '.3f')} for the five stocks on {DAY_NAMES[MAIN_DAY]} (average "
        f"{sum(values) / len(values):.3f}). The slope times the average depth is "
        f"{of('slope_times_average_depth', 'long_sessions')} in the long sessions and "
        f"{of('slope_times_average_depth', 'study')} in the study's own, against {low_to_high(products, '.3f')} for "
        f"the five stocks"
    )


def quantlab_one_sided(results: Results) -> str:
    """How often the simulated book lacks a side, and what the two rules for those instants give, per set."""
    parts = []
    for which, name in (("long_sessions", "In the long sessions"), ("study", "In the study's own sessions")):
        def of(value: Any, form: str, which: str = which) -> str:
            return each_policy(results, value, form, which)

        first = next(iter(study_policies(results, which).values()))
        whole = first["windows"]["10s"][REAL_RULE]["whole_windows_in_all_sessions"]
        parts.append(
            f"{name} the book lacks a bid or an ask for {of(lambda p: 1 - p['share_of_time_with_bid_and_ask'], '.1%')}"
            f" of the time; of {whole:,} ten-second windows the rule of the real data keeps "
            f"{of(lambda p: p['windows']['10s'][REAL_RULE]['windows_with_both'], ',d')} and the extension "
            f"{of(lambda p: p['windows']['10s'][EXTENDED_RULE]['windows_with_both'], ',d')}; the standard deviation "
            f"of the price change in the windows kept is "
            f"{of(lambda p: study_line(p, 10, REAL_RULE)['price_change_standard_deviation_ticks'], '.2f')} ticks by "
            f"the first rule and "
            f"{of(lambda p: study_line(p, 10, EXTENDED_RULE)['price_change_standard_deviation_ticks'], '.2f')} by the "
            f"second"
        )
    return ". ".join(parts)


def quantlab_other_lengths(results: Results) -> str:
    """R² of the long sessions at 1 and 60 seconds, by the rule of the real data, beside the five stocks."""
    parts = []
    for length in (1, 60):
        real = [line_of(results, MAIN_DAY, ticker, length, "same_window")["r_squared"]
                for ticker in stocks_of(results, MAIN_DAY)]
        simulated = each_policy(results, lambda p, length=length: study_line(p, length, REAL_RULE)["r_squared"], ".3f")
        parts.append(f"at {length} second{'s' if length > 1 else ''} R² is {simulated}, against "
                     f"{low_to_high(real, '.3f')} for the five stocks")
    return "; ".join(parts)


def quantlab_orders(results: Results) -> str:
    """Orders a second in the study's sessions, by who sent them, for each policy."""
    parts = []
    for name, policy in study_policies(results, "study").items():
        rates = policy["orders_per_second_by_sender"]
        unknown = set(rates) - set(SENDERS)
        if unknown:
            raise ValueError(f"orders from senders with no name here: {sorted(unknown)}")
        parts.append(f"with {POLICY_NAMES[name]}, " + listed(
            [f"{rates[sender]:.2f} {SENDERS[sender]}" for sender in SENDERS if sender in rates]))
    return "; ".join(parts)


def quantlab_sessions(results: Results) -> str:
    """Which sessions were run and whether each of the study's own is the one the study recorded."""
    study, long = results.at("quantlab", "study"), results.at("quantlab", "long_sessions")
    policies = study_policies(results, "study")
    first, first_long = next(iter(policies.values())), next(iter(study_policies(results).values()))
    matched = sum(policy["sessions_with_the_number_of_events_the_study_recorded"] for policy in policies.values())
    total = sum(policy["sessions"] for policy in policies.values())
    return (
        f"the {first['sessions']:,} sessions of {study['session_seconds']} seconds that the study registered for "
        f"its evaluation (seeds from `{study['source']['registration_file']}`), and {first_long['sessions']} long "
        f"sessions of {long['session_seconds']} seconds with the first {first_long['sessions']} of those seeds and "
        f"nothing but the length of the session changed. Each is run under both of the study's quoting policies. "
        f"{matched:,} of the {total:,} runs of the study's own sessions have exactly the number of events the study "
        f"recorded for them, which checks the seeds, the arrival rates and the length, though not the quoting policy"
    )


def quantlab_default(results: Results) -> str:
    """The default run, in one sentence."""
    run = results.at("quantlab", "run")
    return (
        f"With no settings at all, `run_simulation()` gives one session of {run['session_seconds']:g} seconds and "
        f"{run['orders_submitted']} orders with no market maker, in which the book has a bid and an ask together "
        f"in {run['states_with_bid_and_ask']} of {run['events']} states, so no line can be fitted to it"
    )


def key_results(results: Results) -> str:
    """The headline results as a short list, every number from the results files."""
    fits = all_fits(results, "next_window")
    across = {day: results.at("regressions", "days", day, "depth_relation", "across_stocks") for day in DAY_NAMES}
    within = {day: results.at("regressions", "days", day, "depth_relation", "within_stocks") for day in DAY_NAMES}
    bullets = [
        f"**Books.** The order books of {len(stocks_of(results, MAIN_DAY))} stocks were rebuilt from a Nasdaq "
        f"ITCH file of {results.at('order_books', 'file', 'total_messages'):,} messages and checked: "
        f"{day_check_sentence(results).split(';')[0]}.",
        f"**Same window.** Price change on order flow imbalance in 10 second windows: {r_squared_summary(results)}. "
        f"The 95% interval of the slope is wholly above zero for {slope_signs(results)} stock-days.",
        "**Depth.** The slope falls as depth rises. Fitting slope = c / depth^λ, λ is "
        + listed([f"{across[day]['lam']:.2f} across the five stocks and {within[day]['lam']:.2f} within stocks on "
                  f"{name}" for day, name in DAY_NAMES.items()]) + ".",
        f"**Next window.** The imbalance of one window explains at most "
        f"{max(fit['r_squared'] for fit in fits):.4f} of the variance of the next window's price change, over "
        f"{len(fits)} stock-days.",
    ]
    return "\n".join(f"* {bullet}" for bullet in bullets)


def depth_within_stocks(results: Results) -> str:
    """The depth law fitted through the half hours of each stock on its own."""
    rows = []
    for day in (MAIN_DAY, SECOND_DAY):
        each = results.at("regressions", "days", day, "depth_relation", "within_each_stock")
        for ticker in stocks_of(results, day):
            halves = line_of(results, day, ticker, 10, "by_half_hour")["half_hours"]
            depths = [half["average_depth_shares"] for half in halves if "average_depth_shares" in half]
            law = each[ticker]
            rows.append([DAY_NAMES[day], ticker, f"{law['points']}", low_to_high(depths, ",.0f"), f"{law['lam']:.2f}",
                         interval(law["lam_interval_95"], ".2f"), f"{law['rank_correlation']:.2f}"])
    header = ["Day", "Stock", "Half hours", "Average depth, lowest to highest (shares)", "λ", "95% interval of λ",
              "Rank correlation of depth and slope"]
    return markdown_table(header, rows, right_from=2)


def within_counts(results: Results) -> str:
    """Of the ten single-stock fits, how many intervals hold 1 and how many hold 0."""
    laws = [law for day in (MAIN_DAY, SECOND_DAY)
            for law in results.at("regressions", "days", day, "depth_relation", "within_each_stock").values()]
    return (
        f"Of the {len(laws)} single-stock intervals, {sum(1 for law in laws if law['interval_holds_lam_1'])} hold "
        f"λ = 1 and {sum(1 for law in laws if law['interval_holds_lam_0'])} also hold λ = 0 (no relation at all)"
    )


def lag_sentence(results: Results) -> str:
    """What allowing 30 lags instead of the rule of thumb does to the ten same-window standard errors."""
    fits = all_fits(results, "same_window")
    ratios = [fit["slope_standard_error_with_more_lags"]["30"] / fit["slope_standard_error"] for fit in fits]
    fewest = min(fit["slope_ticks_per_share"] / fit["slope_standard_error_with_more_lags"]["30"] for fit in fits)
    return (
        f"With 30 lags instead of {fits[0]['newey_west_lags']} the standard error of the slope is between "
        f"{min(ratios):.2f} and {max(ratios):.2f} times the one reported, and every one of the ten slopes is "
        f"still at least {fewest:.1f} standard errors from zero"
    )


def leverage_sentence(results: Results) -> str:
    """The stock-day whose line leans most on one window, and its two intervals."""
    names = [(day, ticker) for day in (MAIN_DAY, SECOND_DAY) for ticker in stocks_of(results, day)]
    fits = all_fits(results, "same_window")
    shares = [fit["largest_share_of_imbalance_spread_in_one_window"] for fit in fits]
    worst = shares.index(max(shares))
    fit, (day, ticker) = fits[worst], names[worst]
    return (
        f"For {ticker} on {DAY_NAMES[day]} a single window holds {max(shares):.1%} of the spread of the imbalance "
        f"(the median stock-day: {statistics.median(shares):.1%}). Its Newey-West interval is "
        f"{interval(fit['slope_interval_95'], '.3f', 1000)} and its bootstrap interval "
        f"{interval(fit['slope_interval_95_bootstrap'], '.3f', 1000)}"
    )


def slope_signs(results: Results) -> str:
    """How many of the ten same-window slopes have a 95% interval wholly above zero."""
    fits = [line_of(results, day, ticker, 10, "same_window")
            for day in (MAIN_DAY, SECOND_DAY) for ticker in stocks_of(results, day)]
    above = sum(1 for fit in fits if fit["slope_interval_95"][0] > 0)
    return f"{above} of {len(fits)}"


def half_hour_signs(results: Results) -> str:
    """In how many half hours of the ten stock-days the fitted slope is above zero."""
    halves = [line_of(results, day, ticker, 10, "by_half_hour")
              for day in (MAIN_DAY, SECOND_DAY) for ticker in stocks_of(results, day)]
    fitted = sum(half["half_hours_fitted"] for half in halves)
    above = sum(half["half_hours_with_slope_above_zero"] for half in halves)
    return f"{above} of {fitted}"


def all_fits(results: Results, which: str) -> list[dict[str, Any]]:
    return [line_of(results, day, ticker, 10, which)
            for day in (MAIN_DAY, SECOND_DAY) for ticker in stocks_of(results, day)]


def whole_session_counts(results: Results) -> str:
    """For how many stock-days R² is lower with no cut of the session than with the 30 minute cut."""
    cuts = all_fits(results, "other_cuts_of_the_session")
    lower = sum(1 for cut in cuts if cut["0"]["r_squared"] < cut["30"]["r_squared"])
    return f"{lower} of the {len(cuts)}"


def second_half_slopes(results: Results) -> str:
    """For how many stock-days the slope fitted on the second half is below the one fitted on the first."""
    names = [f"{ticker} on {DAY_NAMES[day]}" for day in (MAIN_DAY, SECOND_DAY) for ticker in stocks_of(results, day)]
    halves = [fit["fitted_on_first_half"] for fit in all_fits(results, "same_window")]
    lower = sum(1 for half in halves if half["second_half"]["slope_ticks_per_share_fitted_there"]
                < half["first_half"]["slope_ticks_per_share"])
    drops = [half["first_half"]["r_squared"] - half["second_half"]["r_squared_out_of_sample"] for half in halves]
    return (
        f"The slope fitted on the second half is the lower of the two for {lower} of the {len(halves)} stock-days. "
        f"The out-of-sample R² is below the first half's R² by {max(drops):.3f} at most "
        f"({names[drops.index(max(drops))]}), and is the higher of the two for "
        f"{sum(1 for drop in drops if drop < 0)} of the {len(halves)}"
    )


def days_passing(results: Results) -> str:
    """How many sample days were screened and how many pass."""
    screened, passing = results.at("day_choice", "days"), results.at("day_choice", "days_that_pass")
    return f"{len(passing)} of the {len(screened)} days screened pass"


def negative_next_window(results: Results) -> str:
    """What the next-window lines with a negative slope on the main day amount to."""
    fits = [line_of(results, MAIN_DAY, ticker, 10, "next_window") for ticker in stocks_of(results, MAIN_DAY)]
    negative = [fit for fit in fits if fit["slope_ticks_per_share"] < 0]
    holds_zero = sum(1 for fit in negative if fit["slope_interval_95"][0] <= 0 <= fit["slope_interval_95"][1])
    worse = sum(1 for fit in negative if fit["fitted_on_first_half"]["second_half"]["r_squared_out_of_sample"] < 0)
    return (
        f"of the {len(negative)} negative slopes, the 95% interval holds zero for {holds_zero}, "
        f"the largest R² is {max(fit['r_squared'] for fit in negative):.4f}, "
        f"and out of sample {worse} do worse than a constant"
    )


def cv_bullet(results: Results) -> str:
    """One line for a CV, built from numbers the README also prints."""
    values = [fit["r_squared"] for fit in all_fits(results, "same_window")[: len(stocks_of(results, MAIN_DAY))]]
    return (
        f"Rebuilt {len(values)} Nasdaq order books from a {results.at('order_books', 'file', 'total_messages'):,}-"
        f"message ITCH file in Python; order flow imbalance explained 10 s price moves with mean R² "
        f"{sum(values) / len(values):.3f}"
    )


TABLES: dict[str, Callable[[Results], str]] = {
    "main_results": main_results,
    "r_squared_summary": r_squared_summary,
    "window_lengths": window_lengths,
    "out_of_sample": out_of_sample,
    "next_window": next_window,
    "next_window_counts": next_window_counts,
    "depth_law": depth_law,
    "quantlab": quantlab_table,
    "quantlab_comparison": quantlab_comparison,
    "quantlab_one_sided": quantlab_one_sided,
    "quantlab_other_lengths": quantlab_other_lengths,
    "quantlab_orders": quantlab_orders,
    "quantlab_sessions": quantlab_sessions,
    "quantlab_default": quantlab_default,
    "key_results": key_results,
    "depth_within_stocks": depth_within_stocks,
    "slope_signs": slope_signs,
    "half_hour_signs": half_hour_signs,
    "whole_session_counts": whole_session_counts,
    "second_half_slopes": second_half_slopes,
    "days_passing": days_passing,
    "negative_next_window": negative_next_window,
    "cv_bullet": cv_bullet,
    "half_hour_r_squared": half_hour_r_squared,
    "day_check_sentence": day_check_sentence,
    "row_by_row_sentence": row_by_row_sentence,
    "unchanged_price_shares": unchanged_price_shares,
    "rank_sentence": rank_sentence,
    "within_counts": within_counts,
    "lag_sentence": lag_sentence,
    "leverage_sentence": leverage_sentence,
}


def render(document: str, results: Results | None = None) -> str:
    """The text of one document, from its template."""
    text = (template_folder() / document).read_text()
    return fill(text, results if results is not None else Results(), TABLES)


def run() -> list[Path]:
    """Write every document beside this repository's code."""
    results = Results()
    written = []
    for document in DOCUMENTS:
        path = config.REPO_ROOT / document
        path.write_text(render(document, results))
        written.append(path)
    return written


def main() -> None:
    for path in run():
        print(f"written: {path}")


if __name__ == "__main__":
    main()
