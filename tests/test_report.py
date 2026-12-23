"""Tests for the step that writes the README and the interview notes from templates and saved results."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import pytest

from ofi import config, report


@pytest.fixture
def small(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A project folder with two small files of results and an empty folder of templates."""
    monkeypatch.setattr(config, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(config, "MANIFEST_PATH", tmp_path / "data" / "manifest.json")
    (tmp_path / "results").mkdir()
    (tmp_path / "data").mkdir()
    (tmp_path / "docs" / "templates").mkdir(parents=True)
    numbers = {"slope": 0.000923066, "rows": 1626425, "name": "12:45:00.000000000", "list": [10, 20, {"deep": 0.5}],
               "day": {"2019-03-27": {"10s": 7}}, "missing": None, "yes": True, "no": False,
               "not_a_number": math.nan, "endless": math.inf, "zero": 0}
    (tmp_path / "results" / "imbalance.json").write_text(json.dumps(numbers))
    (tmp_path / "data" / "manifest.json").write_text(json.dumps({"files": {"a.gz": {"bytes": 5510131732}}}))
    return tmp_path


def filled(text: str) -> str:
    return report.fill(text, report.Results(), {"greeting": lambda results: "hello"})


def test_a_placeholder_is_replaced_by_the_value_at_its_keys(small: Path) -> None:
    assert filled("rows: {{imbalance: rows}}.") == "rows: 1626425."
    assert filled("{{imbalance: day / 2019-03-27 / 10s}} lags") == "7 lags"
    assert filled("{{ manifest : files / a.gz / bytes }}") == "5510131732"


def test_a_format_prints_the_value_to_a_fixed_number_of_digits(small: Path) -> None:
    assert filled("{{imbalance: rows | ,d}}") == "1,626,425"
    assert filled("{{imbalance: slope | .6f}}") == "0.000923"
    assert filled("{{imbalance: name | .5s}}") == "12:45"


def test_a_factor_multiplies_before_the_format(small: Path) -> None:
    # 0.000923066 ticks per share is 0.923066 ticks per 1,000 shares.
    assert filled("{{imbalance: slope | * 1000 | .3f}}") == "0.923"
    assert filled("{{imbalance: list / 2 / deep | * 4 | * 5 | .0f}}") == "10"


def test_a_number_in_a_list_is_reached_by_its_position(small: Path) -> None:
    assert filled("{{imbalance: list / 0}} and {{imbalance: list / 1}}") == "10 and 20"
    assert filled("{{imbalance: list / 2 / deep}}") == "0.5"


def test_a_table_placeholder_calls_the_function_of_that_name(small: Path) -> None:
    assert filled("say {{table: greeting}}") == "say hello"


def test_a_placeholder_may_run_over_two_lines(small: Path) -> None:
    assert filled("{{imbalance: day / 2019-03-27\n   / 10s}}") == "7"


def test_text_without_placeholders_is_left_alone(small: Path) -> None:
    text = "A line with {single} brackets, a | bar and 100% of nothing."
    assert filled(text) == text


@pytest.mark.parametrize(
    ("text", "error", "message"),
    [
        ("{{imbalance: no_such_key}}", KeyError, "imbalance has nothing at no_such_key"),
        ("{{imbalance: day / 2012-06-21 / 10s}}", KeyError, "nothing at day / 2012-06-21"),
        ("{{imbalance: list / 7}}", KeyError, "nothing at list / 7"),
        ("{{imbalance: list / first}}", KeyError, "nothing at list / first"),
        ("{{nowhere: rows}}", KeyError, "no file of results is called 'nowhere'"),
        ("{{table: no_such_table}}", KeyError, "no table is called 'no_such_table'"),
        ("{{rows}}", ValueError, "has no colon"),
        ("{{imbalance: day}}", ValueError, "must end at one value"),
        ("{{imbalance: slope | .3f | * 1000}}", ValueError, "must come last"),
        # A value that is not a number or text would be printed as "None", "True" or "nan".
        ("{{imbalance: missing}}", ValueError, "must end at a number or at text, not at None"),
        ("{{imbalance: missing | .3f}}", ValueError, "not at None"),
        ("{{imbalance: yes}}", ValueError, "not at True"),
        ("{{imbalance: no | d}}", ValueError, "not at False"),
        ("{{imbalance: not_a_number | .3f}}", ValueError, "not at nan"),
        ("{{imbalance: endless}}", ValueError, "not at inf"),
        # A bar with nothing after it, at the end or in the middle.
        ("{{imbalance: rows |}}", ValueError, "an empty step after a bar"),
        ("{{imbalance: slope | * 1000 | | .3f}}", ValueError, "an empty step after a bar"),
        # A factor alone would print every digit the multiplication gives.
        ("{{imbalance: slope | * 1000}}", ValueError, "a factor must be followed by a format"),
        ("{{imbalance: slope | * 10 | * 100}}", ValueError, "a factor must be followed by a format"),
    ],
)
def test_a_placeholder_that_cannot_be_filled_stops_the_run(
    small: Path, text: str, error: type[Exception], message: str
) -> None:
    with pytest.raises(error, match=re.escape(message)):
        filled(text)


def test_a_value_of_zero_and_text_are_printed_but_no_value_and_yes_or_no_are_refused(small: Path) -> None:
    assert filled("{{imbalance: zero}} and {{imbalance: zero | .2f}}") == "0 and 0.00"  # 0 is a number, not "nothing"
    assert report.formatted(0.0, []) == "0.0" and report.formatted("text", []) == "text"
    assert report.formatted(-2.5, ["* 2", ".1f"]) == "-5.0"
    for value in (None, True, False, math.nan, math.inf, -math.inf):
        with pytest.raises(ValueError, match="must end at a number or at text"):
            report.formatted(value, [])
        with pytest.raises(ValueError, match="must end at a number or at text"):
            report.formatted(value, [".3f"])


def test_the_steps_after_a_value_are_factors_and_then_one_format() -> None:
    assert report.formatted(1.5, []) == "1.5"  # no step: the value as it is
    assert report.formatted(1.5, [".2f"]) == "1.50"
    assert report.formatted(1.5, ["* 4", ".0f"]) == "6"
    assert report.formatted(1.5, ["* 4", "* 0.5", ".1f"]) == "3.0"
    with pytest.raises(ValueError, match="a factor must be followed by a format"):
        report.formatted(1.5, ["* 4"])
    with pytest.raises(ValueError, match="an empty step after a bar"):
        report.formatted(1.5, [""])
    with pytest.raises(ValueError, match="an empty step after a bar"):
        report.formatted(1.5, ["* 4", ""])
    with pytest.raises(ValueError, match=re.escape("the format '.2f' must come last")):
        report.formatted(1.5, [".2f", ".3f"])


def test_each_file_of_results_is_read_once(small: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    results = report.Results()
    assert results.at("imbalance", "rows") == 1626425
    (small / "results" / "imbalance.json").unlink()
    assert results.at("imbalance", "list", 1) == 20  # from memory: the file is gone


def test_a_markdown_table_aligns_its_number_columns_to_the_right() -> None:
    table = report.markdown_table(["Stock", "Slope"], [["AAPL", "0.923"], ["MSFT", "0.379"]])
    assert table.splitlines() == ["| Stock | Slope |", "| --- | ---: |", "| AAPL | 0.923 |", "| MSFT | 0.379 |"]
    assert report.markdown_table(["a", "b", "c"], [], right_from=2).splitlines()[1] == "| --- | --- | ---: |"


def test_an_interval_is_printed_in_square_brackets_after_any_scaling() -> None:
    assert report.interval([0.000885, 0.000961], ".3f", 1000) == "[0.885, 0.961]"
    assert report.interval([-1.5, 2.25], ".1f") == "[-1.5, 2.2]"
    assert report.low_to_high([3.0, 1.0, 2.0], ".1f") == "1.0 to 3.0"


def test_run_writes_each_document_from_its_template(small: Path) -> None:
    for document in report.DOCUMENTS:
        (small / "docs" / "templates" / document).write_text(f"# {document}\n\nrows {{{{imbalance: rows | ,d}}}}\n")
    written = report.run()
    assert written == [small / document for document in report.DOCUMENTS]
    assert (small / "README.md").read_text() == "# README.md\n\nrows 1,626,425\n"
    assert (small / "INTERVIEW_NOTES.md").read_text() == "# INTERVIEW_NOTES.md\n\nrows 1,626,425\n"


# --- Sentences and tables from small made-up results --------------------------------------------------------
#
# Each function below is given results small enough to count by hand: two to four stocks a day, with
# the few numbers the function reads. The stocks of a day are listed in the order given.

MAIN, SECOND = report.MAIN_DAY, report.SECOND_DAY


class Saved(report.Results):
    """Results held in dictionaries instead of files: Saved(regressions={...}, day_choice={...})."""

    def __init__(self, **files: Any) -> None:
        super().__init__()
        self.files = files

    def file(self, name: str) -> Any:
        return self.files[name]


def lines_of(which: str, main: dict[str, Any], second: dict[str, Any], seconds: int = 10) -> dict[str, Any]:
    """A regressions file with one kind of line per stock: `main` and `second` map stock to that line."""
    return {
        "days": {
            day: {"stocks": {ticker: {"windows": {f"{seconds}s": {which: line}}} for ticker, line in stocks.items()}}
            for day, stocks in ((MAIN, main), (SECOND, second))
        }
    }


def forecast(newey_west: list[float], bootstrap: list[float], out_of_sample: float, r_squared: float = 0.001,
             slope: float = 0.0) -> dict[str, Any]:
    """A next-window line: the two intervals of its slope, its out-of-sample R² and its R²."""
    return {
        "slope_ticks_per_share": slope,
        "slope_interval_95": newey_west,
        "slope_interval_95_bootstrap": bootstrap,
        "r_squared": r_squared,
        "fitted_on_first_half": {"second_half": {"r_squared_out_of_sample": out_of_sample}},
    }


def test_names_are_listed_as_a_phrase() -> None:
    assert report.listed([]) == "none"
    assert report.listed(["a"]) == "a"
    assert report.listed(["a", "b"]) == "a and b"
    assert report.listed(["a", "b", "c"]) == "a, b and c"
    assert report.listed(["a", "b", "c", "d"]) == "a, b, c and d"


def test_stock_days_are_named_main_day_first_in_the_order_of_the_results() -> None:
    saved = Saved(regressions=lines_of("same_window", {"BBB": {}, "AAA": {}}, {"CCC": {}}))
    assert report.stock_day_names(saved) == ["BBB on 27 March 2019", "AAA on 27 March 2019", "CCC on 21 June 2012"]
    assert report.stocks_of(saved, SECOND) == ["CCC"]


def test_the_next_window_counts_and_the_stock_days_that_pass_all_three_tests() -> None:
    main = {
        # A negative slope whose two intervals lie wholly below zero leaves out zero as well as a
        # positive one does, and its out-of-sample R² is above zero: all three.
        "AAA": forecast([-0.004, -0.001], [-0.005, -0.002], 0.01, r_squared=0.0042),
        # The Newey-West interval starts exactly at zero, so it holds zero: two of three.
        "BBB": forecast([0.0, 0.003], [0.001, 0.004], 0.02, r_squared=0.0123),
        # Both intervals leave out zero, but an out-of-sample R² of exactly 0 is not above zero: two of three.
        "CCC": forecast([0.001, 0.002], [0.001, 0.003], 0.0, r_squared=0.0051),
    }
    second = {
        # The Newey-West interval ends exactly at zero, the bootstrap one straddles it, and the forecast
        # does worse than a constant: none of three.
        "AAA": forecast([-0.002, 0.0], [-0.001, 0.001], -0.01, r_squared=0.0007),
        "BBB": forecast([0.002, 0.005], [0.001, 0.006], 0.03, r_squared=0.0098),  # all three
    }
    assert report.next_window_counts(Saved(regressions=lines_of("next_window", main, second))) == (
        "The Newey-West 95% interval of the slope leaves out zero for 3 of the 5 stock-days and the bootstrap "
        "interval for 4; the out-of-sample R² is above zero for 3 of 5; the highest in-sample R² of the 5 is "
        "0.0123. All three tests are passed by AAA on 27 March 2019 and BBB on 21 June 2012"
    )


def test_the_next_window_counts_say_none_when_no_stock_day_passes_all_three_tests() -> None:
    # Each stock-day fails a different one of the three tests, so each test is passed twice.
    main = {
        "AAA": forecast([-0.001, 0.002], [0.001, 0.002], 0.01),  # the Newey-West interval holds zero
        "BBB": forecast([0.001, 0.002], [-0.001, 0.002], 0.01),  # the bootstrap interval holds zero
    }
    second = {"AAA": forecast([0.001, 0.002], [0.001, 0.002], -0.01, r_squared=0.002)}  # worse than a constant
    assert report.next_window_counts(Saved(regressions=lines_of("next_window", main, second))) == (
        "The Newey-West 95% interval of the slope leaves out zero for 2 of the 3 stock-days and the bootstrap "
        "interval for 2; the out-of-sample R² is above zero for 2 of 3; the highest in-sample R² of the 3 is "
        "0.0020. All three tests are passed by none"
    )


def test_one_stock_day_passing_all_three_tests_is_named_alone() -> None:
    main = {"AAA": forecast([-0.001, 0.002], [0.001, 0.002], 0.01)}
    second = {"BBB": forecast([-0.003, -0.002], [-0.004, -0.001], 0.5, r_squared=0.25)}
    sentence = report.next_window_counts(Saved(regressions=lines_of("next_window", main, second)))
    assert sentence.endswith("the highest in-sample R² of the 2 is 0.2500. All three tests are passed by "
                             "BBB on 21 June 2012")


def test_the_negative_next_window_slopes_of_the_main_day() -> None:
    main = {
        # Negative, the interval holds zero, worse than a constant out of sample.
        "AAA": forecast([-0.003, 0.001], [0, 0], -0.02, r_squared=0.0004, slope=-0.001),
        # Negative, the interval lies wholly below zero, better than a constant.
        "BBB": forecast([-0.003, -0.001], [0, 0], 0.01, r_squared=0.0031, slope=-0.002),
        # Negative, the interval ends exactly at zero (which it then holds), and an out-of-sample R² of
        # exactly 0 is no worse than a constant.
        "CCC": forecast([-0.001, 0.0], [0, 0], 0.0, r_squared=0.0002, slope=-0.0005),
        # A slope of exactly zero is not negative: its large R² and its bad forecast are not counted.
        "DDD": forecast([-0.001, 0.001], [0, 0], -0.5, r_squared=0.5, slope=0.0),
        "EEE": forecast([0.001, 0.005], [0, 0], -0.5, r_squared=0.6, slope=0.003),  # positive: not counted
    }
    # A negative slope on the other day is not one of "the main day's".
    second = {"AAA": forecast([-0.002, 0.001], [0, 0], -0.9, r_squared=0.9, slope=-1.0)}
    assert report.negative_next_window(Saved(regressions=lines_of("next_window", main, second))) == (
        "of the 3 negative slopes, the 95% interval holds zero for 2, the largest R² is 0.0031, "
        "and out of sample 1 do worse than a constant"
    )


def test_a_slope_counts_as_above_zero_only_if_its_whole_interval_is() -> None:
    main = {
        "AAA": {"slope_interval_95": [0.001, 0.002]},  # wholly above zero
        "BBB": {"slope_interval_95": [0.0, 0.002]},  # starts exactly at zero: not above it
        "CCC": {"slope_interval_95": [-0.003, -0.001]},  # wholly below zero: leaves zero out, but is not above
        "DDD": {"slope_interval_95": [-0.001, 0.002]},  # straddles zero
    }
    second = {"AAA": {"slope_interval_95": [0.0005, 0.001]}}  # wholly above zero
    assert report.slope_signs(Saved(regressions=lines_of("same_window", main, second))) == "2 of 5"


def test_half_hours_with_a_slope_above_zero_are_counted_out_of_the_half_hours_fitted() -> None:
    # A day has 11 half hours. One of AAA's on the main day could not be fitted (too few windows),
    # so it has 10; 9 of those have a slope above zero. BBB has 11 of 11, and AAA on the other day 8 of 11.
    main = {
        "AAA": {"half_hours_fitted": 10, "half_hours_with_slope_above_zero": 9, "average_r_squared": 0.6},
        "BBB": {"half_hours_fitted": 11, "half_hours_with_slope_above_zero": 11, "average_r_squared": 0.7},
    }
    second = {"AAA": {"half_hours_fitted": 11, "half_hours_with_slope_above_zero": 8, "average_r_squared": 0.25}}
    saved = Saved(regressions=lines_of("by_half_hour", main, second))
    assert report.half_hour_signs(saved) == "28 of 32"  # not "of 33": the unfitted half hour has no slope
    # The average over the stocks of each day apart: (0.6 + 0.7) / 2, and 0.25 alone.
    assert report.half_hour_r_squared(saved) == "0.650 on 27 March 2019 and 0.250 on 21 June 2012"


def test_the_depths_within_a_stock_leave_out_a_half_hour_that_was_not_fitted() -> None:
    def halves(*depths: float | None) -> dict[str, Any]:
        return {"half_hours": [{"start": "10:00"} if depth is None else {"average_depth_shares": depth}
                               for depth in depths]}

    saved = Saved(regressions=lines_of("by_half_hour", {"AAA": halves(300.4, None, 120.6, 250.0)},
                                       {"AAA": halves(2000.0, 1500.0)}))
    for day, law in ((MAIN, {"points": 3, "lam": 0.456, "lam_interval_95": [-0.25, 1.25], "rank_correlation": -0.5}),
                     (SECOND, {"points": 2, "lam": 1.0, "lam_interval_95": [0.5, 1.5], "rank_correlation": -1.0})):
        saved.files["regressions"]["days"][day]["depth_relation"] = {"within_each_stock": {"AAA": law}}
    assert report.depth_within_stocks(saved).splitlines()[2:] == [
        "| 27 March 2019 | AAA | 3 | 121 to 300 | 0.46 | [-0.25, 1.25] | -0.50 |",
        "| 21 June 2012 | AAA | 2 | 1,500 to 2,000 | 1.00 | [0.50, 1.50] | -1.00 |",
    ]


def test_the_whole_session_counts_the_stock_days_whose_r_squared_is_lower_without_a_cut() -> None:
    def cuts(none: float, thirty: float) -> dict[str, Any]:
        # The cuts of 15 and 60 minutes are saved too; the sentence compares no cut with 30 minutes only.
        return {"0": {"r_squared": none}, "15": {"r_squared": 0.99}, "30": {"r_squared": thirty},
                "60": {"r_squared": 0.01}}

    main = {"AAA": cuts(0.50, 0.60), "BBB": cuts(0.55, 0.55)}  # lower; the same, which is not lower
    second = {"AAA": cuts(0.70, 0.65), "BBB": cuts(0.649, 0.65)}  # higher; lower
    saved = Saved(regressions=lines_of("other_cuts_of_the_session", main, second))
    assert report.whole_session_counts(saved) == "2 of the 4"


def halves_of(first_slope: float, second_slope: float, first_r_squared: float, out_of_sample: float) -> dict[str, Any]:
    """A same-window line with what was fitted on the first half and found in the second."""
    return {
        "fitted_on_first_half": {
            "first_half": {"slope_ticks_per_share": first_slope, "r_squared": first_r_squared},
            "second_half": {"slope_ticks_per_share_fitted_there": second_slope,
                            "r_squared_out_of_sample": out_of_sample},
        }
    }


def test_the_second_half_slopes_and_the_largest_drop_of_r_squared_out_of_sample() -> None:
    main = {
        "AAA": halves_of(0.002, 0.001, 0.70, 0.60),  # the second slope is lower; R² drops by 0.10
        "BBB": halves_of(0.002, 0.002, 0.50, 0.55),  # the same slope: not lower; R² is higher out of sample
    }
    second = {
        "AAA": halves_of(0.001, 0.003, 0.80, 0.55),  # the second slope is higher; R² drops by 0.25, the most
        "BBB": halves_of(0.004, 0.003, 0.60, 0.60),  # lower; R² is the same, which is not higher
    }
    assert report.second_half_slopes(Saved(regressions=lines_of("same_window", main, second))) == (
        "The slope fitted on the second half is the lower of the two for 2 of the 4 stock-days. "
        "The out-of-sample R² is below the first half's R² by 0.250 at most (AAA on 21 June 2012), "
        "and is the higher of the two for 1 of the 4"
    )


def test_the_single_stock_intervals_that_hold_one_and_zero_are_counted_apart() -> None:
    def law(holds_1: bool, holds_0: bool) -> dict[str, bool]:
        return {"interval_holds_lam_1": holds_1, "interval_holds_lam_0": holds_0}

    relation = {
        "days": {
            MAIN: {"depth_relation": {"within_each_stock": {"AAA": law(True, False), "BBB": law(True, True)}}},
            SECOND: {"depth_relation": {"within_each_stock": {"AAA": law(True, False), "BBB": law(False, False),
                                                              "CCC": law(True, True)}}},
        }
    }
    assert report.within_counts(Saved(regressions=relation)) == (
        "Of the 5 single-stock intervals, 4 hold λ = 1 and 2 also hold λ = 0 (no relation at all)"
    )


def test_the_lag_sentence_gives_the_range_of_the_ratios_and_the_fewest_standard_errors_from_zero() -> None:
    def line(slope: float, error: float, error_30: float) -> dict[str, Any]:
        # The error with 20 lags is saved too and must not be the one quoted.
        return {"slope_ticks_per_share": slope, "slope_standard_error": error, "newey_west_lags": 7,
                "slope_standard_error_with_more_lags": {"20": error * 100, "30": error_30}}

    main = {
        "AAA": line(10.0, 1.0, 1.2),  # the error grows 1.2 times; the slope is 10 / 1.2 = 8.3 errors from zero
        "BBB": line(20.0, 4.0, 2.0),  # the error halves: the lowest ratio; 20 / 2 = 10 errors
    }
    second = {"AAA": line(9.0, 1.0, 2.5)}  # 2.5 times: the highest ratio; 9 / 2.5 = 3.6 errors, the fewest
    # With the errors reported the slopes are 10, 5 and 9 errors from zero: the 3.6 is not one of those.
    # The ratios the other way up (reported over 30 lags) would run from 0.40 to 2.00.
    assert report.lag_sentence(Saved(regressions=lines_of("same_window", main, second))) == (
        "With 30 lags instead of 7 the standard error of the slope is between 0.50 and 2.50 times the one "
        "reported, and every one of the ten slopes is still at least 3.6 standard errors from zero"
    )


def test_the_leverage_sentence_names_the_largest_share_and_the_median_of_an_even_number() -> None:
    def line(share: float, newey_west: list[float], bootstrap: list[float]) -> dict[str, Any]:
        return {"largest_share_of_imbalance_spread_in_one_window": share, "slope_interval_95": newey_west,
                "slope_interval_95_bootstrap": bootstrap}

    main = {"AAA": line(0.02, [0.0001, 0.0002], [0.0001, 0.0003]), "BBB": line(0.10, [0.0002, 0.0003], [0.0, 0.0005])}
    second = {"AAA": line(0.30, [0.000885, 0.000961], [0.0007, 0.0011]),
              "BBB": line(0.04, [0.0004, 0.0005], [0.0003, 0.0006])}
    # The shares in order: 2%, 4%, 10%, 30%. With four of them the median is half-way between the
    # middle two, (4% + 10%) / 2 = 7%; their mean would be 11.5%. The intervals are per 1,000 shares.
    assert report.leverage_sentence(Saved(regressions=lines_of("same_window", main, second))) == (
        "For AAA on 21 June 2012 a single window holds 30.0% of the spread of the imbalance "
        "(the median stock-day: 7.0%). Its Newey-West interval is [0.885, 0.961] and its bootstrap interval "
        "[0.700, 1.100]"
    )


def test_the_leverage_sentence_with_an_odd_number_of_stock_days_gives_the_middle_one() -> None:
    def line(share: float) -> dict[str, Any]:
        return {"largest_share_of_imbalance_spread_in_one_window": share, "slope_interval_95": [0.001, 0.002],
                "slope_interval_95_bootstrap": [0.0005, 0.0025]}

    saved = Saved(regressions=lines_of("same_window", {"AAA": line(0.25), "BBB": line(0.03)}, {"AAA": line(0.05)}))
    assert report.leverage_sentence(saved) == (
        "For AAA on 27 March 2019 a single window holds 25.0% of the spread of the imbalance "
        "(the median stock-day: 5.0%). Its Newey-West interval is [1.000, 2.000] and its bootstrap interval "
        "[0.500, 2.500]"
    )


def test_the_rank_sentence_gives_each_day_its_correlation_and_its_chance() -> None:
    def across(correlation: float, points: int, chance: float, method: str) -> dict[str, Any]:
        return {"depth_relation": {"across_stocks": {
            "rank_correlation": correlation, "points": points, "rank_correlation_p_value": chance,
            "rank_correlation_p_value_method": method}}}

    # Five stocks in perfect opposite order: 2 of the 120 orderings are as strong, 2 / 120 = 0.017.
    relation = {"days": {MAIN: across(-0.9999999999999999, 5, 2 / 120, "exact"),
                         SECOND: across(-0.7, 4, 0.2344, "from a t distribution")}}
    assert report.rank_sentence(Saved(regressions=relation)) == (
        "-1.00 on 27 March 2019 (the chance of a ranking at least this strong among 5 unrelated points is 0.017, "
        "exact) and -0.70 on 21 June 2012 (the chance of a ranking at least this strong among 4 unrelated points "
        "is 0.234, from a t distribution)"
    )


def test_the_days_passing_are_counted_out_of_the_days_screened() -> None:
    choice = {"days": [{"day": "2019-03-27"}, {"day": "2021-07-13"}, {"day": "2025-12-11"}, {"day": "2025-12-16"}],
              "days_that_pass": ["2019-03-27", "2025-12-16"]}
    assert report.days_passing(Saved(day_choice=choice)) == "2 of the 4 days screened pass"
    none = {"days": [{"day": "2019-03-27"}], "days_that_pass": []}
    assert report.days_passing(Saved(day_choice=none)) == "0 of the 1 days screened pass"


def checks(executions: int, no_row_before: int, at_best: int, crossed: int, locked: int, rows: int,
           not_explained: int) -> dict[str, Any]:
    """What the checks of one stock's books found in regular hours, as ofi.day_checks saves it."""
    return {"regular_hours": {"checks": {
        "executions": executions, "executions_with_no_row_before": no_row_before, "executions_at_best": at_best,
        "rows_crossed": crossed, "rows_locked": locked, "rows": rows,
        "rows_not_explained_by_their_event": not_explained}}}


def test_the_day_check_sentence_adds_the_stocks_up_and_mentions_executions_with_no_row_before_only_if_any() -> None:
    saved = Saved(day_checks={"days": {
        # 1,000 + 500 executions, all with a row before them, 990 + 500 at the best quotes.
        # 1 + 0 crossed rows and 2 + 0 locked ones, of 50,000 + 25,000. 4 + 1 rows not explained.
        MAIN: {"stocks": {"AAA": checks(1_000, 0, 990, 1, 2, 50_000, 4), "BBB": checks(500, 0, 500, 0, 0, 25_000, 1)}},
        # 801 + 401 executions, of which 1 + 1 are the first row of their file: 1,200 can be compared.
        SECOND: {"stocks": {"AAA": checks(801, 1, 800, 0, 0, 1_200, 0), "BBB": checks(401, 1, 395, 0, 0, 1_300, 0)}},
    }})
    assert report.day_check_sentence(saved) == (
        "on 27 March 2019, 1,490 of the 1,500 executions of displayed orders that can be compared happened at "
        "the best bid or ask, 3 of 75,000 rows have the bid at or above the ask, and 5 rows show a change in the "
        "ten visible levels that their own message does not explain; "
        "on 21 June 2012, 1,195 of the 1,200 executions of displayed orders that can be compared happened at "
        "the best bid or ask (2 more are the first row of their file, with no book before them), 0 of 2,500 rows "
        "have the bid at or above the ask, and 0 rows show a change in the ten visible levels that their own "
        "message does not explain"
    )


def test_the_row_by_row_sentence_names_the_largest_and_the_smallest_change_whatever_its_sign() -> None:
    def both(by_state: float, by_row: float) -> dict[str, Any]:
        return {"windows": {"10s": {"same_window": {"r_squared": by_state},
                                    "imbalance_row_by_row": {"r_squared": by_row}}}}

    saved = Saved(regressions={"days": {
        MAIN: {"stocks": {
            "AAA": both(0.65, 0.64),  # -0.01
            "BBB": both(0.50, 0.53),  # +0.03: the largest rise, but not the largest change
            "CCC": both(0.70, 0.6999),  # -0.0001: the smallest change
            "DDD": both(0.40, 0.35),  # -0.05: the largest change, and the lowest number if signs are kept
        }},
        SECOND: {"stocks": {"EEE": both(0.90, 0.10)}},  # the other day has no rows to tell apart: not read
    }})
    assert report.row_by_row_sentence(saved) == (
        "R² moves most for DDD (0.4000 by state, 0.3500 row by row) and least for CCC (0.7000 and 0.6999)"
    )


def test_the_unchanged_price_shares_have_a_row_per_stock_and_a_column_per_day() -> None:
    def kept(share: float) -> dict[str, Any]:
        return {"in_analysis_window": {"share_of_absolute_imbalance_at_unchanged_prices": share,
                                       "sum_of_absolute_imbalance_shares": 800}}

    saved = Saved(
        regressions=lines_of("same_window", {"AAA": {}, "BBB": {}}, {"AAA": {}, "BBB": {}}),
        # 250 of 800 shares on the main day (the session of tests/test_imbalance.py): 31.2%.
        imbalance={"days": {MAIN: {"AAA": kept(250 / 800), "BBB": kept(0.875)},
                            SECOND: {"AAA": kept(0.5), "BBB": kept(1.0)}}},
    )
    assert report.unchanged_price_shares(saved).splitlines() == [
        "| Stock | 27 March 2019 | 21 June 2012 |",
        "| --- | ---: | ---: |",
        "| AAA | 31.2% | 50.0% |",
        "| BBB | 87.5% | 100.0% |",
    ]


def test_the_r_squared_summary_gives_the_average_the_lowest_and_the_highest_of_each_day() -> None:
    main = {"AAA": {"r_squared": 0.70}, "BBB": {"r_squared": 0.50}, "CCC": {"r_squared": 0.63}}
    second = {"AAA": {"r_squared": 0.25}, "BBB": {"r_squared": 0.75}}
    # (0.70 + 0.50 + 0.63) / 3 = 0.61, and (0.25 + 0.75) / 2 = 0.5.
    assert report.r_squared_summary(Saved(regressions=lines_of("same_window", main, second))) == (
        "on 27 March 2019 the average R² of the five stocks is 0.610, from 0.500 (BBB) to 0.700 (AAA); "
        "on 21 June 2012 the average R² of the five stocks is 0.500, from 0.250 (AAA) to 0.750 (BBB)"
    )


def test_the_cv_line_averages_the_stocks_of_the_main_day_only() -> None:
    main = {"AAA": {"r_squared": 0.70}, "BBB": {"r_squared": 0.50}, "CCC": {"r_squared": 0.63}}
    second = {"AAA": {"r_squared": 0.01}, "BBB": {"r_squared": 0.02}}
    saved = Saved(regressions=lines_of("same_window", main, second),
                  order_books={"file": {"total_messages": 1_234_567}})
    assert report.cv_bullet(saved) == (
        "Rebuilt 3 Nasdaq order books from a 1,234,567-message ITCH file in Python; order flow imbalance "
        "explained 10 s price moves with mean R² 0.610"
    )


def simulated_line(used: int, whole: int, slope: float, slope_interval: list[float], r_squared: float,
                   r_squared_interval: list[float], product: float, deviation: float) -> dict[str, Any]:
    """A fitted line through the pooled windows of the simulated sessions, as ofi.quantlab_run saves it."""
    return {
        "fitted": True, "windows_with_both": used, "whole_windows_in_all_sessions": whole,
        "slope_ticks_per_share": slope, "slope_interval_95": slope_interval, "r_squared": r_squared,
        "r_squared_interval_95": r_squared_interval, "slope_times_average_depth": product,
        "price_change_standard_deviation_ticks": deviation,
    }


REAL, EXTENDED = "rule_of_the_real_data", "empty_side_counted_as_no_shares"


def simulated_and_real() -> Saved:
    """Two sets of simulated sessions under each of two policies, and three stocks over ten minutes.

    The study's own set is 100 sessions of 30 seconds and the long set 20 sessions of 600 seconds. No two
    numbers that could be mistaken for each other are the same, in a set or between the sets, so that each
    cell of a table and each number of a sentence can be traced to the one it was built from.
    """
    fixed = {
        "sessions": 100, "seconds_in_all": 3000.0, "limit_orders_per_second": 3.46,
        "share_of_time_with_bid_and_ask": 0.85, "average_spread_ticks": 2.78, "average_depth_shares": 2.59,
        # As saved: in the order of the senders' names. They add up to 1.02 + 1.89 + 0.56 + 0.61 = 4.08.
        "orders_per_second_by_sender": {"informed_arrival": 0.56, "liquidity_arrival": 0.61, "market_maker": 1.89,
                                        "noise_arrival": 1.02},
        "sessions_with_the_number_of_events_the_study_recorded": 100,
        "windows": {
            # 100 sessions of 30 seconds hold 300 windows of ten seconds and 3,000 of one.
            "10s": {REAL: simulated_line(45, 300, 0.2048, [0.1884, 0.2212], 0.622, [0.571, 0.676], 0.530, 1.31),
                    EXTENDED: simulated_line(128, 300, 0.2753, [0.2622, 0.2884], 0.586, [0.549, 0.621], 0.712, 1.74)},
            "1s": {REAL: simulated_line(1_845, 3_000, 0.2423, [0.2368, 0.2478], 0.466, [0.455, 0.477], 0.627, 0.52),
                   EXTENDED: simulated_line(1_907, 3_000, 0.2453, [0.2398, 0.2508], 0.457, [0.446, 0.468], 0.635,
                                            0.54)},
            "60s": {rule: {"fitted": False, "reason": "no whole window of this length fits in a session"}
                    for rule in (REAL, EXTENDED)},
        },
    }
    inventory = {
        "sessions": 100, "seconds_in_all": 3000.0, "limit_orders_per_second": 3.62,
        "share_of_time_with_bid_and_ask": 0.92, "average_spread_ticks": 3.09, "average_depth_shares": 2.58,
        "orders_per_second_by_sender": {"informed_arrival": 0.63, "liquidity_arrival": 0.59, "market_maker": 1.97,
                                        "noise_arrival": 1.04},
        "sessions_with_the_number_of_events_the_study_recorded": 99,
        "windows": {
            "10s": {REAL: simulated_line(71, 300, 0.1912, [0.1791, 0.2033], 0.632, [0.590, 0.681], 0.493, 1.27),
                    EXTENDED: simulated_line(171, 300, 0.2511, [0.2402, 0.2620], 0.601, [0.566, 0.634], 0.648, 1.66)},
            "1s": {REAL: simulated_line(2_204, 3_000, 0.2231, [0.2181, 0.2281], 0.481, [0.470, 0.492], 0.576, 0.49),
                   EXTENDED: simulated_line(2_301, 3_000, 0.2262, [0.2212, 0.2312], 0.472, [0.461, 0.483], 0.584,
                                            0.51)},
            "60s": {rule: {"fitted": False, "reason": "no whole window of this length fits in a session"}
                    for rule in (REAL, EXTENDED)},
        },
    }
    # The long sessions: 20 of 600 seconds hold 1,200 windows of ten seconds, 12,000 of one and 200 of sixty.
    # They are not compared with the study's record, and no orders by sender are read from them.
    long_fixed = {
        "sessions": 20, "seconds_in_all": 12000.0, "limit_orders_per_second": 3.21,
        "share_of_time_with_bid_and_ask": 0.81, "average_spread_ticks": 2.93, "average_depth_shares": 2.71,
        "orders_per_second_by_sender": {"informed_arrival": 0.66, "liquidity_arrival": 0.57, "market_maker": 1.68,
                                        "noise_arrival": 0.98},
        "windows": {
            "10s": {REAL: simulated_line(702, 1_200, 0.1507, [0.1401, 0.1613], 0.544, [0.501, 0.589], 0.408, 2.13),
                    EXTENDED: simulated_line(1_105, 1_200, 0.1622, [0.1533, 0.1711], 0.517, [0.482, 0.553], 0.440,
                                             2.48)},
            "1s": {REAL: simulated_line(8_950, 12_000, 0.1811, [0.1771, 0.1851], 0.391, [0.381, 0.401], 0.491, 0.61),
                   EXTENDED: simulated_line(9_420, 12_000, 0.1833, [0.1793, 0.1873], 0.384, [0.374, 0.394], 0.497,
                                            0.64)},
            "60s": {REAL: simulated_line(44, 200, 0.1203, [0.0911, 0.1495], 0.702, [0.611, 0.779], 0.326, 5.02),
                    EXTENDED: simulated_line(163, 200, 0.1288, [0.1102, 0.1474], 0.674, [0.605, 0.737], 0.349,
                                             5.87)},
        },
    }
    long_inventory = {
        "sessions": 20, "seconds_in_all": 12000.0, "limit_orders_per_second": 3.55,
        "share_of_time_with_bid_and_ask": 0.94, "average_spread_ticks": 3.17, "average_depth_shares": 2.66,
        "orders_per_second_by_sender": {"informed_arrival": 0.72, "liquidity_arrival": 0.58, "market_maker": 1.99,
                                        "noise_arrival": 0.97},
        "windows": {
            "10s": {REAL: simulated_line(930, 1_200, 0.1418, [0.1329, 0.1507], 0.561, [0.522, 0.603], 0.377, 1.96),
                    EXTENDED: simulated_line(1_154, 1_200, 0.1533, [0.1451, 0.1615], 0.538, [0.503, 0.570], 0.412,
                                             2.21)},
            "1s": {REAL: simulated_line(10_310, 12_000, 0.1702, [0.1668, 0.1736], 0.402, [0.393, 0.411], 0.453, 0.58),
                   EXTENDED: simulated_line(10_640, 12_000, 0.1719, [0.1685, 0.1753], 0.397, [0.388, 0.406], 0.457,
                                            0.59)},
            "60s": {REAL: simulated_line(98, 200, 0.1122, [0.0921, 0.1323], 0.688, [0.629, 0.751], 0.298, 4.71),
                    EXTENDED: simulated_line(181, 200, 0.1197, [0.1040, 0.1354], 0.659, [0.598, 0.716], 0.318,
                                             5.33)},
        },
    }
    # The default run: 12 events of which 7 are orders, and a bid and an ask together after 2 of them.
    run = {"session_seconds": 5.0, "events": 12, "orders_submitted": 7, "states_with_bid_and_ask": 2, "trades": 3}
    source = {"registration_file": "docs/learning/phase_05/evaluation/registration.json"}

    def stock(windows: int, depth: float, slope: float, r_squared: float, product: float,
              r_squared_1s: float, r_squared_60s: float) -> dict[str, Any]:
        ten = {"windows": windows, "average_depth_shares": depth, "slope_ticks_per_share": slope,
               "r_squared": r_squared, "slope_times_average_depth": product}
        return {"windows": {"10s": {"same_window": ten}, "1s": {"same_window": {"r_squared": r_squared_1s}},
                            "60s": {"same_window": {"r_squared": r_squared_60s}}}}

    def kept(seconds_quoted: float) -> dict[str, Any]:
        return {"kept": {"minutes": 10, "seconds_quoted": seconds_quoted}}

    # Ten minutes are 600 seconds: 60 windows of ten seconds. The slope times the depth of each stock:
    # 0.004 x 150 = 0.6, 0.00035 x 1,234.5 = 0.432 and 0.001 x 480 = 0.48.
    return Saved(
        quantlab={
            "run": run,
            "study": {"source": source, "session_seconds": 30, "policies": {"fixed": fixed, "inventory": inventory}},
            "long_sessions": {"source": source, "session_seconds": 600,
                              "policies": {"fixed": long_fixed, "inventory": long_inventory}},
        },
        regressions={"days": {MAIN: {"stocks": {
            "AAA": stock(60, 150.0, 0.004, 0.6, 0.6, 0.3, 0.55),
            "BBB": stock(58, 1_234.5, 0.00035, 0.7, 0.432, 0.41, 0.66),
            "CCC": stock(59, 480.0, 0.001, 0.62, 0.48, 0.35, 0.58),
        }}}},
        session_profile={"days": {MAIN: {"stocks": {
            "AAA": kept(600.0), "BBB": kept(597.0), "CCC": kept(599.0),  # 597 / 600 = 99.5%
        }}}},
    )


TABLE_HEADER = [
    "|  | Time with a bid and an ask | Average depth (shares a side) | Windows used | Slope (ticks per share) "
    "| Slope × depth | R² [95% interval] | Empty side as no shares: windows "
    "| Empty side as no shares: slope × depth | Empty side as no shares: R² |",
    "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
]
REAL_ROW = ("| Nasdaq, 27 March 2019, five stocks, hours kept | 99.5% to 100.0% | 150.0 to 1,234.5 | 58 to 60 of 60 "
            "| 0.00035 to 0.00400 | 0.432 to 0.600 | 0.600 to 0.700 | the same windows | the same | the same |")


def test_the_table_of_the_simulated_exchange_has_a_row_for_each_set_and_policy_and_one_for_the_real_market() -> None:
    assert report.SETS == ("long_sessions", "study")
    assert report.quantlab_table(simulated_and_real()).splitlines() == [
        *TABLE_HEADER,
        # The long sessions first. Of the rule of the real data: windows used, slope, slope x depth and R²
        # with its interval; of the extension: windows used, slope x depth and R².
        "| QuantLab, 20 sessions of 600 s, fixed quotes | 81.0% | 2.71 | 702 of 1,200 | 0.1507 | 0.408 "
        "| 0.544 [0.501, 0.589] | 1,105 | 0.440 | 0.517 |",
        "| QuantLab, 20 sessions of 600 s, inventory-aware quotes | 94.0% | 2.66 | 930 of 1,200 | 0.1418 | 0.377 "
        "| 0.561 [0.522, 0.603] | 1,154 | 0.412 | 0.538 |",
        "| QuantLab, 100 sessions of 30 s, fixed quotes | 85.0% | 2.59 | 45 of 300 | 0.2048 | 0.530 "
        "| 0.622 [0.571, 0.676] | 128 | 0.712 | 0.586 |",
        "| QuantLab, 100 sessions of 30 s, inventory-aware quotes | 92.0% | 2.58 | 71 of 300 | 0.1912 | 0.493 "
        "| 0.632 [0.590, 0.681] | 171 | 0.648 | 0.601 |",
        REAL_ROW,
    ]


def test_the_table_of_the_simulated_exchange_keeps_the_policies_of_each_set_in_the_order_of_the_results() -> None:
    saved = simulated_and_real()
    policies = saved.files["quantlab"]["study"]["policies"]
    saved.files["quantlab"]["study"]["policies"] = {"inventory": policies["inventory"], "fixed": policies["fixed"]}
    names = [line.split(" | ")[0] for line in report.quantlab_table(saved).splitlines()[2:]]
    assert names == [
        "| QuantLab, 20 sessions of 600 s, fixed quotes", "| QuantLab, 20 sessions of 600 s, inventory-aware quotes",
        "| QuantLab, 100 sessions of 30 s, inventory-aware quotes", "| QuantLab, 100 sessions of 30 s, fixed quotes",
        "| Nasdaq, 27 March 2019, five stocks, hours kept",
    ]
    # One policy alone in the long sessions gives a table of one row less; the number of sessions of a row
    # is that of its own policy, with a comma in the thousands.
    long = saved.files["quantlab"]["long_sessions"]["policies"]
    saved.files["quantlab"]["long_sessions"]["policies"] = {"inventory": {**long["inventory"], "sessions": 1_045}}
    lines = report.quantlab_table(saved).splitlines()
    assert len(lines) == 2 + 3 + 1 and lines[:2] == TABLE_HEADER and lines[-1] == REAL_ROW
    assert lines[2].startswith("| QuantLab, 1,045 sessions of 600 s, inventory-aware quotes | 94.0% | 2.66 | 930 of ")
    assert lines[3].startswith("| QuantLab, 100 sessions of 30 s, inventory-aware quotes | 92.0% | 2.58 | 71 of ")


def test_the_real_row_of_the_table_gives_one_value_where_the_stocks_do_not_differ_in_what_is_printed() -> None:
    saved = simulated_and_real()
    stocks = saved.files["regressions"]["days"][MAIN]["stocks"]
    profile = saved.files["session_profile"]["days"][MAIN]["stocks"]
    # A bid and an ask for 599.8, 599.9 and 600 of 600 seconds: all print as 100.0%. Each stock uses 60 windows.
    for ticker, quoted in (("AAA", 599.8), ("BBB", 599.9), ("CCC", 600.0)):
        profile[ticker]["kept"]["seconds_quoted"] = quoted
        stocks[ticker]["windows"]["10s"]["same_window"]["windows"] = 60
    assert report.quantlab_table(saved).splitlines()[-1] == (
        "| Nasdaq, 27 March 2019, five stocks, hours kept | 100.0% | 150.0 to 1,234.5 | 60 of 60 "
        "| 0.00035 to 0.00400 | 0.432 to 0.600 | 0.600 to 0.700 | the same windows | the same | the same |"
    )
    # Hours kept of 330 minutes are 19,800 seconds: 1,980 windows of ten seconds, of which each stock uses
    # all but a few. The share of the time is of the seconds of each stock's own hours.
    longer = {"AAA": (19_800.0, 1_980), "BBB": (19_602.0, 1_975), "CCC": (19_800.0, 1_979)}
    for ticker, (quoted, used) in longer.items():
        profile[ticker]["kept"] = {"minutes": 330, "seconds_quoted": quoted}
        stocks[ticker]["windows"]["10s"]["same_window"]["windows"] = used
    assert report.quantlab_table(saved).splitlines()[-1].startswith(
        "| Nasdaq, 27 March 2019, five stocks, hours kept | 99.0% to 100.0% | 150.0 to 1,234.5 "
        "| 1,975 to 1,980 of 1,980 | "
    )


def test_the_table_of_the_simulated_exchange_cannot_be_built_without_a_fitted_line_in_either_set() -> None:
    unfitted = {"fitted": False, "reason": "fewer than 30 windows have both numbers", "windows_with_both": 12,
                "whole_windows_in_all_sessions": 300}
    saved = simulated_and_real()
    saved.files["quantlab"]["study"]["policies"]["inventory"]["windows"]["10s"][EXTENDED] = unfitted
    with pytest.raises(ValueError, match="no fitted line for 10 second windows under empty_side_counted_as_no_shares"):
        report.quantlab_table(saved)
    saved = simulated_and_real()
    saved.files["quantlab"]["long_sessions"]["policies"]["fixed"]["windows"]["10s"][REAL] = unfitted
    with pytest.raises(ValueError, match="no fitted line for 10 second windows under rule_of_the_real_data"):
        report.quantlab_table(saved)


def test_lowest_to_highest_is_one_value_if_all_print_the_same_and_a_range_if_not() -> None:
    assert report.spanned([0.5, 0.5, 0.5], ".1%") == "50.0%"
    assert report.spanned([7], "d") == "7"
    # Not the same numbers, but the same once printed.
    assert report.spanned([0.9996, 0.99999, 1.0], ".1%") == "100.0%"
    assert report.spanned([1_980, 1_975, 1_979], ",d") == "1,975 to 1,980"
    assert report.spanned([0.9994, 0.9996], ".1%") == "99.9% to 100.0%"
    # Lowest and highest by value, not by the text printed: 9 is below 10 though "9" sorts after "10".
    assert report.spanned([10, 9], "d") == "9 to 10"
    # The plain range, which the other columns use, repeats a value that does not differ.
    assert report.low_to_high([0.5, 0.5], ".1%") == "50.0% to 50.0%"


def test_the_policies_of_each_set_of_sessions_are_read_in_the_order_saved_the_long_sessions_unless_asked() -> None:
    saved = simulated_and_real()
    policies = report.study_policies(saved)
    assert list(policies) == ["fixed", "inventory"]
    assert policies["inventory"]["average_spread_ticks"] == 3.17  # of the long sessions
    assert report.study_policies(saved, "long_sessions") == policies
    own = report.study_policies(saved, "study")
    assert list(own) == ["fixed", "inventory"] and own["inventory"]["average_spread_ticks"] == 3.09
    assert report.POLICY_NAMES == {"fixed": "fixed quotes", "inventory": "inventory-aware quotes"}
    assert (report.REAL_RULE, report.EXTENDED_RULE) == (REAL, EXTENDED)
    with pytest.raises(KeyError, match="quantlab has nothing at short_sessions"):
        report.study_policies(saved, "short_sessions")  # a set that does not exist is not read as another


def test_a_line_of_the_study_is_found_by_its_window_length_and_its_rule() -> None:
    fixed = report.study_policies(simulated_and_real(), "study")["fixed"]
    assert report.study_line(fixed, 10, REAL)["r_squared"] == 0.622
    assert report.study_line(fixed, 10, EXTENDED)["r_squared"] == 0.586
    assert report.study_line(fixed, 1, REAL)["r_squared"] == 0.466
    assert report.study_line(fixed, 1, EXTENDED)["windows_with_both"] == 1_907
    assert report.study_line(fixed, 10, REAL) == fixed["windows"]["10s"][REAL]
    long = report.study_policies(simulated_and_real())["fixed"]
    assert report.study_line(long, 60, REAL)["r_squared"] == 0.702
    assert report.study_line(long, 60, EXTENDED)["price_change_standard_deviation_ticks"] == 5.87


def test_a_line_of_the_study_that_was_not_fitted_stops_the_run_instead_of_leaving_a_blank() -> None:
    fixed = report.study_policies(simulated_and_real(), "study")["fixed"]
    fixed["windows"]["10s"][REAL] = {"fitted": False, "reason": "fewer than 30 windows have both numbers"}
    with pytest.raises(ValueError, match=re.escape(
            "the simulated exchange has no fitted line for 10 second windows under rule_of_the_real_data")):
        report.study_line(fixed, 10, REAL)
    # A window longer than a session is saved with a reason and nothing else.
    fixed["windows"]["60s"] = {EXTENDED: {"reason": "no whole window of this length fits in a session"}}
    with pytest.raises(ValueError, match="no fitted line for 60 second windows under empty_side_counted_as_no_shares"):
        report.study_line(fixed, 60, EXTENDED)
    assert report.study_line(fixed, 1, REAL)["fitted"] is True  # the other lines are still there


def test_a_value_of_each_policy_is_given_with_the_name_of_the_policy_for_the_long_sessions_unless_asked() -> None:
    saved = simulated_and_real()
    assert report.each_policy(saved, lambda policy: policy["average_spread_ticks"], ".2f") == (
        "2.93 (fixed quotes) and 3.17 (inventory-aware quotes)"
    )
    assert report.each_policy(saved, lambda policy: policy["average_spread_ticks"], ".2f", "long_sessions") == (
        "2.93 (fixed quotes) and 3.17 (inventory-aware quotes)"
    )
    assert report.each_policy(saved, lambda policy: policy["average_spread_ticks"], ".2f", "study") == (
        "2.78 (fixed quotes) and 3.09 (inventory-aware quotes)"
    )
    assert report.each_policy(saved, lambda policy: policy["sessions"] * 12, ",d", which="study") == (
        "1,200 (fixed quotes) and 1,200 (inventory-aware quotes)"
    )
    policies = saved.files["quantlab"]["study"]["policies"]
    # In the order the results give them, whichever that is.
    saved.files["quantlab"]["study"]["policies"] = {"inventory": policies["inventory"], "fixed": policies["fixed"]}
    assert report.each_policy(saved, lambda policy: policy["share_of_time_with_bid_and_ask"], ".1%", "study") == (
        "92.0% (inventory-aware quotes) and 85.0% (fixed quotes)"
    )
    assert report.each_policy(saved, lambda policy: policy["share_of_time_with_bid_and_ask"], ".1%") == (
        "81.0% (fixed quotes) and 94.0% (inventory-aware quotes)"
    )
    saved.files["quantlab"]["study"]["policies"] = {"inventory": policies["inventory"]}
    assert report.each_policy(saved, lambda policy: policy["average_depth_shares"], ".1f", "study") == (
        "2.6 (inventory-aware quotes)"
    )


def test_the_comparison_sets_the_r_squared_and_slope_times_depth_of_both_sets_beside_the_real_ones() -> None:
    # The three real R² are 0.6, 0.7 and 0.62: their average is 1.92 / 3 = 0.64, not the 0.65 half-way
    # between the lowest and the highest. The numbers of the simulation are those of the rule of the real
    # data at 10 seconds, of the long sessions first and then of the study's own.
    assert report.quantlab_comparison(simulated_and_real()) == (
        "R² is 0.544 (fixed quotes) and 0.561 (inventory-aware quotes) in the long sessions and 0.622 (fixed "
        "quotes) and 0.632 (inventory-aware quotes) in the study's own, against 0.600 to 0.700 for the five "
        "stocks on 27 March 2019 (average 0.640). The slope times the average depth is 0.408 (fixed quotes) and "
        "0.377 (inventory-aware quotes) in the long sessions and 0.530 (fixed quotes) and 0.493 (inventory-aware "
        "quotes) in the study's own, against 0.432 to 0.600 for the five stocks"
    )


def test_the_one_sided_sentences_give_for_each_set_the_time_without_a_side_and_what_each_rule_keeps() -> None:
    # Long sessions: a bid and an ask together for 81% and 94% of the time, so a side is missing for 19%
    # and 6%. The study's own: 85% and 92%, so 15% and 8%. The windows in all are those of one policy.
    assert report.quantlab_one_sided(simulated_and_real()) == (
        "In the long sessions the book lacks a bid or an ask for 19.0% (fixed quotes) and 6.0% (inventory-aware "
        "quotes) of the time; of 1,200 ten-second windows the rule of the real data keeps 702 (fixed quotes) and "
        "930 (inventory-aware quotes) and the extension 1,105 (fixed quotes) and 1,154 (inventory-aware quotes); "
        "the standard deviation of the price change in the windows kept is 2.13 (fixed quotes) and 1.96 "
        "(inventory-aware quotes) ticks by the first rule and 2.48 (fixed quotes) and 2.21 (inventory-aware "
        "quotes) by the second. "
        "In the study's own sessions the book lacks a bid or an ask for 15.0% (fixed quotes) and 8.0% "
        "(inventory-aware quotes) of the time; of 300 ten-second windows the rule of the real data keeps 45 "
        "(fixed quotes) and 71 (inventory-aware quotes) and the extension 128 (fixed quotes) and 171 "
        "(inventory-aware quotes); the standard deviation of the price change in the windows kept is 1.31 (fixed "
        "quotes) and 1.27 (inventory-aware quotes) ticks by the first rule and 1.74 (fixed quotes) and 1.66 "
        "(inventory-aware quotes) by the second"
    )


def test_the_one_sided_sentences_need_a_fitted_line_for_the_standard_deviation() -> None:
    saved = simulated_and_real()
    saved.files["quantlab"]["study"]["policies"]["fixed"]["windows"]["10s"][REAL] = {
        "fitted": False, "reason": "fewer than 30 windows have both numbers", "windows_with_both": 12,
        "whole_windows_in_all_sessions": 300,
    }
    with pytest.raises(ValueError, match="no fitted line for 10 second windows under rule_of_the_real_data"):
        report.quantlab_one_sided(saved)


def test_the_other_window_lengths_are_those_of_the_long_sessions_beside_the_real_stocks() -> None:
    # Rule of the real data, long sessions: 0.391 and 0.402 at 1 second, 0.702 and 0.688 at 60. The real
    # stocks: 0.3, 0.41 and 0.35 at 1 second and 0.55, 0.66 and 0.58 at 60.
    assert report.quantlab_other_lengths(simulated_and_real()) == (
        "at 1 second R² is 0.391 (fixed quotes) and 0.402 (inventory-aware quotes), against 0.300 to 0.410 for "
        "the five stocks; at 60 seconds R² is 0.702 (fixed quotes) and 0.688 (inventory-aware quotes), against "
        "0.550 to 0.660 for the five stocks"
    )


def test_the_other_window_lengths_never_read_the_sessions_of_the_study_which_hold_no_window_of_a_minute() -> None:
    saved = simulated_and_real()
    expected = report.quantlab_other_lengths(saved)
    del saved.files["quantlab"]["study"]
    assert report.quantlab_other_lengths(saved) == expected
    del saved.files["quantlab"]["long_sessions"]["policies"]["fixed"]["windows"]["60s"][REAL]["fitted"]
    with pytest.raises(ValueError, match="no fitted line for 60 second windows under rule_of_the_real_data"):
        report.quantlab_other_lengths(saved)


def test_the_orders_a_second_are_those_of_the_sessions_of_the_study_by_sender_the_market_maker_first() -> None:
    assert list(report.SENDERS) == ["market_maker", "noise_arrival", "informed_arrival", "liquidity_arrival"]
    # Saved in the order of the senders' names; printed in the order of the sentence.
    assert report.quantlab_orders(simulated_and_real()) == (
        "with fixed quotes, 1.89 the market maker's re-placed quotes, 1.02 noise traders' limit orders, 0.56 "
        "informed traders' orders and 0.61 liquidity traders' market orders; with inventory-aware quotes, 1.97 "
        "the market maker's re-placed quotes, 1.04 noise traders' limit orders, 0.63 informed traders' orders "
        "and 0.59 liquidity traders' market orders"
    )


def test_a_sender_who_sent_nothing_is_left_out_and_a_sender_with_no_name_stops_the_run() -> None:
    saved = simulated_and_real()
    policies = saved.files["quantlab"]["study"]["policies"]
    del policies["fixed"]["orders_per_second_by_sender"]["informed_arrival"]
    del policies["inventory"]
    assert report.quantlab_orders(saved) == (
        "with fixed quotes, 1.89 the market maker's re-placed quotes, 1.02 noise traders' limit orders and 0.61 "
        "liquidity traders' market orders"
    )
    # A kind of order this file has no words for must not be dropped without a word.
    policies["fixed"]["orders_per_second_by_sender"]["momentum_arrival"] = 0.25
    policies["fixed"]["orders_per_second_by_sender"]["arbitrage_arrival"] = 0.5
    with pytest.raises(ValueError, match=re.escape(
            "orders from senders with no name here: ['arbitrage_arrival', 'momentum_arrival']")):
        report.quantlab_orders(saved)
    # An unknown sender in the long sessions does not matter: the sentence is about the study's sessions.
    saved = simulated_and_real()
    saved.files["quantlab"]["long_sessions"]["policies"]["fixed"]["orders_per_second_by_sender"]["other"] = 0.25
    assert report.quantlab_orders(saved).startswith("with fixed quotes, 1.89 the market maker's re-placed quotes, ")


def test_the_sessions_sentence_names_both_sets_and_adds_the_matching_runs_of_the_study_over_the_policies() -> None:
    # 100 sessions under each of two policies are 200 runs; 100 + 99 of them match the study's record. The
    # long sessions have no record to match.
    assert report.quantlab_sessions(simulated_and_real()) == (
        "the 100 sessions of 30 seconds that the study registered for its evaluation (seeds from "
        "`docs/learning/phase_05/evaluation/registration.json`), and 20 long sessions of 600 seconds with the "
        "first 20 of those seeds and nothing but the length of the session changed. Each is run under both of "
        "the study's quoting policies. 199 of the 200 runs of the study's own sessions have exactly the number "
        "of events the study recorded for them, which checks the seeds, the arrival rates and the length, though "
        "not the quoting policy"
    )


def test_the_sessions_sentence_prints_thousands_with_a_comma() -> None:
    saved = simulated_and_real()
    for policy in saved.files["quantlab"]["study"]["policies"].values():
        policy["sessions"] = policy["sessions_with_the_number_of_events_the_study_recorded"] = 1_000
    sentence = report.quantlab_sessions(saved)
    assert sentence.startswith("the 1,000 sessions of 30 seconds that the study registered")
    assert ", and 20 long sessions of 600 seconds with the first 20 of those seeds and " in sentence
    assert ". 2,000 of the 2,000 runs of the study's own sessions have exactly the number of events" in sentence


def test_the_default_run_is_one_sentence_of_its_own_counts() -> None:
    assert report.quantlab_default(simulated_and_real()) == (
        "With no settings at all, `run_simulation()` gives one session of 5 seconds and 7 orders with no market "
        "maker, in which the book has a bid and an ask together in 2 of 12 states, so no line can be fitted to it"
    )


def key_numbers() -> Saved:
    """What the key results read, for two stocks on each day."""

    def lines(same: float, slope_interval: list[float], following: float) -> dict[str, Any]:
        return {"windows": {"10s": {"same_window": {"r_squared": same, "slope_interval_95": slope_interval},
                                    "next_window": {"r_squared": following}}}}

    def laws(across: float, within: float) -> dict[str, Any]:
        return {"across_stocks": {"lam": across}, "within_stocks": {"lam": within}}

    return Saved(
        order_books={"file": {"total_messages": 1_234_567}},
        regressions={"days": {
            MAIN: {"depth_relation": laws(1.04, 0.83), "stocks": {
                "AAA": lines(0.70, [0.001, 0.002], 0.0042),
                "BBB": lines(0.50, [0.0, 0.002], 0.0007),  # the interval starts at zero: not wholly above it
            }},
            SECOND: {"depth_relation": laws(0.91, 0.67), "stocks": {
                "AAA": lines(0.25, [0.0005, 0.001], 0.0118),  # the highest next-window R² is on the second day
                "BBB": lines(0.75, [-0.001, 0.003], 0.0051),
            }},
        }},
        # The checks of tests above: 1,490 of 1,500 executions at the best quotes on the main day, and so on.
        day_checks={"days": {
            MAIN: {"stocks": {"AAA": checks(1_000, 0, 990, 1, 2, 50_000, 4),
                              "BBB": checks(500, 0, 500, 0, 0, 25_000, 1)}},
            SECOND: {"stocks": {"AAA": checks(801, 1, 800, 0, 0, 1_200, 0),
                                "BBB": checks(401, 1, 395, 0, 0, 1_300, 0)}},
        }},
    )


def test_the_key_results_are_four_bullets_with_every_number_from_the_results() -> None:
    bullets = report.key_results(key_numbers()).split("\n")
    assert len(bullets) == 4 and all(bullet.startswith("* **") for bullet in bullets)
    # Two stocks on the main day; the file's count of messages; the checks of the main day, added over them.
    assert bullets[0] == (
        "* **Books.** The order books of 2 stocks were rebuilt from a Nasdaq ITCH file of 1,234,567 messages and "
        "checked: on 27 March 2019, 1,490 of the 1,500 executions of displayed orders that can be compared "
        "happened at the best bid or ask, 3 of 75,000 rows have the bid at or above the ask, and 5 rows show a "
        "change in the ten visible levels that their own message does not explain."
    )
    # (0.70 + 0.50) / 2 = 0.6 and (0.25 + 0.75) / 2 = 0.5. Two of the four intervals lie wholly above zero.
    assert bullets[1] == (
        "* **Same window.** Price change on order flow imbalance in 10 second windows: on 27 March 2019 the "
        "average R² of the five stocks is 0.600, from 0.500 (BBB) to 0.700 (AAA); on 21 June 2012 the average R² "
        "of the five stocks is 0.500, from 0.250 (AAA) to 0.750 (BBB). The 95% interval of the slope is wholly "
        "above zero for 2 of 4 stock-days."
    )
    assert bullets[2] == (
        "* **Depth.** The slope falls as depth rises. Fitting slope = c / depth^λ, λ is 1.04 across the five "
        "stocks and 0.83 within stocks on 27 March 2019 and 0.91 across the five stocks and 0.67 within stocks "
        "on 21 June 2012."
    )
    # The highest of the four next-window R²: 0.0118, on the second day. The lowest is 0.0007.
    assert bullets[3] == (
        "* **Next window.** The imbalance of one window explains at most 0.0118 of the variance of the next "
        "window's price change, over 4 stock-days."
    )


def test_the_next_window_figure_of_the_key_results_is_the_highest_r_squared_of_all_stock_days_of_both_days() -> None:
    saved = key_numbers()

    def figure() -> str:
        return report.key_results(saved).split("\n")[3].split("at most ")[1].split(" of the variance")[0]

    assert figure() == "0.0118"
    # Move the highest to the main day, to its second stock: it is found there too.
    saved.files["regressions"]["days"][MAIN]["stocks"]["BBB"]["windows"]["10s"]["next_window"]["r_squared"] = 0.0321
    assert figure() == "0.0321"
    # Lowering every other one changes nothing: the figure is not an average.
    saved.files["regressions"]["days"][SECOND]["stocks"]["AAA"]["windows"]["10s"]["next_window"]["r_squared"] = 0.0
    assert figure() == "0.0321"


def test_the_books_bullet_of_the_key_results_gives_the_checks_of_the_main_day_only() -> None:
    first = report.key_results(key_numbers()).split("\n")[0]
    assert "27 March 2019" in first and "21 June 2012" not in first
    assert "1,195 of the 1,200" not in first  # the executions of the second day
    assert first.endswith("does not explain.")


# --- The real documents ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("document", report.DOCUMENTS)
def test_the_document_in_the_repository_is_what_its_template_and_the_saved_results_give(document: str) -> None:
    """If this fails, a result or a template changed: run `python -m ofi.report` and commit what it writes."""
    assert (config.REPO_ROOT / document).read_text() == report.render(document)


@pytest.mark.parametrize("document", report.DOCUMENTS)
def test_no_placeholder_is_left_in_a_document(document: str) -> None:
    text = report.render(document)
    assert "{{" not in text and "}}" not in text


@pytest.mark.parametrize("name", sorted(report.TABLES))
def test_every_table_can_be_built_from_the_saved_results(name: str) -> None:
    text = report.TABLES[name](report.Results())
    assert text and "nan" not in text.lower().split() and "None" not in text


def test_every_table_is_used_by_a_template_and_every_table_asked_for_exists() -> None:
    asked = set()
    for document in report.DOCUMENTS:
        text = (report.template_folder() / document).read_text()
        asked |= {match.partition(":")[2].strip() for match in report.PLACEHOLDER.findall(text)
                  if match.partition(":")[0].strip() == "table"}
    assert asked == set(report.TABLES)


def test_the_main_table_has_a_row_for_each_stock_on_each_day() -> None:
    results = report.Results()
    lines = report.main_results(results).splitlines()
    assert len(lines) == 2 + 10
    saved = results.at("regressions", "days", report.MAIN_DAY, "stocks", "AAPL", "windows", "10s", "same_window")
    first = [cell.strip() for cell in lines[2].strip("|").split("|")]
    assert first[:3] == ["27 March 2019", "AAPL", f"{saved['windows']:,}"]
    assert first[4] == f"{saved['slope_ticks_per_share'] * 1000:.3f}"  # per 1,000 shares
    assert first[7] == f"{saved['r_squared']:.3f}"


def test_the_cv_line_fits_on_one_line_and_starts_with_a_verb() -> None:
    line = report.cv_bullet(report.Results())
    assert "\n" not in line and len(line) <= 160 and line.startswith("Rebuilt ")
    readme = report.render("README.md")
    for number in re.findall(r"\d[\d,.]*\d|\d", line):  # every number in the line is printed in the README too
        assert number in readme, number
