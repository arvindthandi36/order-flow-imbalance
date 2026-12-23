"""Tests for the statistics: each against a hand calculation or an independent library."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest
import statsmodels.api as sm
from scipy import stats as scipy_stats

from ofi import stats


def noisy_line(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Points around y = 0.5 + 2x whose misses grow with |x| and resemble their neighbours."""
    generator = np.random.default_rng(seed)
    x = generator.normal(0, 1, n)
    shocks = generator.normal(0, 1, n + 2)
    related = shocks[2:] + 0.6 * shocks[1:-1] + 0.3 * shocks[:-2]
    return x, 0.5 + 2 * x + related * (0.5 + np.abs(x))


def test_the_worked_example_of_the_line() -> None:
    fit = stats.ols(np.array([1, 2, 3, 4]), np.array([2, 2, 4, 4]))
    assert fit.slope == pytest.approx(0.8)
    assert fit.intercept == pytest.approx(1.0)
    assert fit.r_squared == pytest.approx(0.8)
    assert fit.n == 4
    assert fit.residuals.tolist() == pytest.approx([0.2, -0.6, 0.6, -0.2])


def test_the_line_agrees_with_statsmodels() -> None:
    x, y = noisy_line(500, seed=1)
    fit = stats.ols(x, y)
    reference = sm.OLS(y, sm.add_constant(x)).fit()
    assert fit.intercept == pytest.approx(reference.params[0], rel=1e-10)
    assert fit.slope == pytest.approx(reference.params[1], rel=1e-10)
    assert fit.r_squared == pytest.approx(reference.rsquared, rel=1e-10)
    assert fit.r_squared == pytest.approx(np.corrcoef(x, y)[0, 1] ** 2, rel=1e-10)


def test_points_on_a_line_are_fitted_exactly() -> None:
    x = np.array([0.0, 1.0, 2.0, 5.0])
    fit = stats.ols(x, 3 - 2 * x)
    assert (fit.intercept, fit.slope, fit.r_squared) == pytest.approx((3.0, -2.0, 1.0))


def test_r_squared_is_not_defined_when_y_never_changes() -> None:
    fit = stats.ols(np.array([1.0, 2.0, 3.0]), np.array([4.0, 4.0, 4.0]))
    assert fit.slope == 0 and math.isnan(fit.r_squared)


@pytest.mark.parametrize(
    ("x", "y", "message"),
    [
        ([1.0, 1.0, 1.0], [1.0, 2.0, 3.0], "x never changes"),
        ([1.0, 2.0], [1.0, 2.0], "at least 3 points"),
        ([1.0, 2.0, 3.0], [1.0, 2.0], "one length"),
        ([1.0, 2.0, math.nan], [1.0, 2.0, 3.0], "finite"),
        ([1.0, 2.0, 3.0], [1.0, math.inf, 3.0], "finite"),
    ],
)
def test_points_that_cannot_be_fitted_are_refused(x: list[float], y: list[float], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        stats.ols(np.array(x), np.array(y))


def test_the_rule_for_the_number_of_lags() -> None:
    # 4 * (1980 / 100)^(2/9) = 4 * 1.941... = 7.76..., whole part 7.
    assert stats.newey_west_lags(1980) == 7
    assert stats.newey_west_lags(100) == 4
    assert stats.newey_west_lags(19_800) == 12
    assert stats.newey_west_lags(330) == 5


@pytest.mark.parametrize("lags", [0, 1, 7, 12])
def test_the_standard_errors_agree_with_statsmodels(lags: int) -> None:
    x, y = noisy_line(800, seed=2)
    fit = stats.ols(x, y)
    reference = sm.OLS(y, sm.add_constant(x)).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    intercept_error, slope_error = stats.hac_standard_errors(x, fit.residuals, lags)
    assert intercept_error == pytest.approx(reference.bse[0], rel=1e-9)
    assert slope_error == pytest.approx(reference.bse[1], rel=1e-9)


def test_related_misses_widen_the_standard_error() -> None:
    # Here both x and the misses drift slowly, which the textbook formula ignores.
    generator = np.random.default_rng(3)
    x = np.cumsum(generator.normal(0, 1, 2_000)) / 10
    misses = np.convolve(generator.normal(0, 1, 2_020), np.ones(21) / 21, mode="valid")
    y = 1 + x + misses
    fit = stats.ols(x, y)
    _, without = stats.hac_standard_errors(x, fit.residuals, 0)
    _, with_lags = stats.hac_standard_errors(x, fit.residuals, 20)
    assert with_lags > 2 * without


def test_a_number_of_lags_that_does_not_fit_is_refused() -> None:
    x, y = noisy_line(10, seed=4)
    fit = stats.ols(x, y)
    for lags in (-1, 10):
        with pytest.raises(ValueError, match="number of lags"):
            stats.hac_standard_errors(x, fit.residuals, lags)


def test_the_95_percent_interval() -> None:
    low, high = stats.interval_95(10.0, 2.0)
    assert (low, high) == pytest.approx((10 - 3.919927969, 10 + 3.919927969))
    assert stats.Z_95 == pytest.approx(scipy_stats.norm.ppf(0.975), rel=1e-12)


def test_r_squared_row_by_row() -> None:
    x = np.array([[1.0, 2.0, 3.0, 4.0], [1.0, 1.0, 1.0, 1.0], [0.0, 1.0, 2.0, 3.0]])
    y = np.array([[2.0, 2.0, 4.0, 4.0], [1.0, 2.0, 3.0, 4.0], [5.0, 3.0, 1.0, -1.0]])
    result = stats.r_squared_of_columns(x, y)
    assert result[0] == pytest.approx(0.8)  # the worked example
    assert math.isnan(result[1])  # x never changes
    assert result[2] == pytest.approx(1.0)  # an exact falling line


def test_the_bootstrap_range_is_rebuilt_exactly_from_its_seed_by_plain_loops() -> None:
    x, y = noisy_line(40, seed=5)
    block, draws, seed = 6, 200, 99
    # The same draws, made one by one: 7 blocks of 6 give 42 points, of which the first 40 are kept.
    generator = np.random.default_rng(seed)
    starts = generator.integers(0, 40, size=(draws, 7))
    values = []
    for row in starts:
        picked = [(start + step) % 40 for start in row for step in range(block)][:40]
        values.append(np.corrcoef(x[picked], y[picked])[0, 1] ** 2)
    expected = np.quantile(values, [0.025, 0.975])
    assert stats.block_bootstrap_r_squared(x, y, block, draws, seed) == pytest.approx(tuple(expected), rel=1e-9)


def test_the_bootstrap_range_brackets_the_sample_value_and_narrows_with_more_points() -> None:
    widths = []
    for n in (200, 3_200):
        x, y = noisy_line(n, seed=6)
        low, high = stats.block_bootstrap_r_squared(x, y, block=10, draws=400, seed=1)
        assert low < stats.ols(x, y).r_squared < high
        widths.append(high - low)
    assert widths[1] < widths[0] / 2


def test_the_bootstrap_gives_the_same_range_in_one_batch_or_many(monkeypatch: pytest.MonkeyPatch) -> None:
    x, y = noisy_line(300, seed=7)
    whole = stats.block_bootstrap_r_squared(x, y, block=10, draws=1_000, seed=3)
    monkeypatch.setattr(stats, "BATCH_NUMBERS", 300 * 7)  # seven samples at a time, 143 batches
    assert stats.block_bootstrap_r_squared(x, y, block=10, draws=1_000, seed=3) == whole
    assert stats.block_bootstrap_r_squared(x, y, block=10, draws=1_000, seed=4) != whole


def test_the_bootstrap_of_an_exact_line_is_one() -> None:
    x = np.arange(50.0) ** 1.5
    assert stats.block_bootstrap_r_squared(x, 2 * x + 1, block=5, draws=100, seed=0) == pytest.approx((1.0, 1.0))


@pytest.mark.parametrize(("block", "draws", "message"), [(0, 200, "block length"), (41, 200, "block length"),
                                                         (5, 99, "at least 100 draws")])
def test_bootstrap_settings_that_make_no_sense_are_refused(block: int, draws: int, message: str) -> None:
    x, y = noisy_line(40, seed=8)
    with pytest.raises(ValueError, match=message):
        stats.block_bootstrap_r_squared(x, y, block, draws, seed=0)


def test_out_of_sample_r_squared_by_hand() -> None:
    fit = stats.ols(np.array([1, 2, 3, 4]), np.array([2, 2, 4, 4]))  # y = 1 + 0.8 x
    # New points (5, 5) and (6, 7): the line says 5 and 5.8, misses 0 and 1.2, squared 1.44.
    # The benchmark 3 (the first stretch's mean of y) misses by 2 and 4, squared 20.
    value = stats.out_of_sample_r_squared(fit, 3.0, np.array([5.0, 6.0]), np.array([5.0, 7.0]))
    assert value == pytest.approx(1 - 1.44 / 20)


def test_out_of_sample_r_squared_is_negative_for_a_line_worse_than_the_benchmark() -> None:
    fit = stats.ols(np.array([1, 2, 3, 4]), np.array([2, 2, 4, 4]))
    # New points that fall as x rises: the line misses by 3.6 and 6.2, the benchmark by 0 and 1.
    value = stats.out_of_sample_r_squared(fit, 3.0, np.array([7.0, 9.0]), np.array([3.0, 2.0]))
    assert value == pytest.approx(1 - (3.6**2 + 6.2**2) / (0**2 + 1**2))
    assert value < 0


def test_out_of_sample_r_squared_is_not_defined_when_the_benchmark_is_exact() -> None:
    fit = stats.ols(np.array([1, 2, 3, 4]), np.array([2, 2, 4, 4]))
    assert math.isnan(stats.out_of_sample_r_squared(fit, 3.0, np.array([5.0, 6.0]), np.array([3.0, 3.0])))


def test_an_exact_power_law_is_recovered() -> None:
    depth = np.array([50.0, 200.0, 1_000.0, 5_000.0])
    law = stats.power_law(depth, 0.5 / depth)
    assert (law.lam, law.c, law.r_squared, law.n) == pytest.approx((1.0, 0.5, 1.0, 4))
    law = stats.power_law(depth, 3 / depth**0.4)
    assert (law.lam, law.c) == pytest.approx((0.4, 3.0))


def test_the_power_law_intervals_agree_with_scipy() -> None:
    generator = np.random.default_rng(9)
    depth = np.exp(generator.uniform(3, 9, 12))
    slope = 0.7 / depth**0.9 * np.exp(generator.normal(0, 0.3, 12))
    law = stats.power_law(depth, slope)
    reference = scipy_stats.linregress(np.log(depth), np.log(slope))
    width = scipy_stats.t.ppf(0.975, 10)
    assert law.lam == pytest.approx(-reference.slope)
    assert law.lam_interval == pytest.approx((-reference.slope - width * reference.stderr,
                                              -reference.slope + width * reference.stderr))
    assert law.c == pytest.approx(math.exp(reference.intercept))
    assert law.c_interval == pytest.approx((math.exp(reference.intercept - width * reference.intercept_stderr),
                                            math.exp(reference.intercept + width * reference.intercept_stderr)))
    assert law.r_squared == pytest.approx(reference.rvalue**2)


def test_a_slope_that_is_not_positive_has_no_logarithm() -> None:
    with pytest.raises(ValueError, match="must be positive"):
        stats.power_law(np.array([1.0, 2.0, 3.0]), np.array([0.5, -0.1, 0.2]))
    with pytest.raises(ValueError, match="must be positive"):
        stats.power_law(np.array([1.0, 0.0, 3.0]), np.array([0.5, 0.1, 0.2]))


def test_the_slope_row_by_row() -> None:
    x = np.array([[1.0, 2.0, 3.0, 4.0], [1.0, 1.0, 1.0, 1.0], [0.0, 1.0, 2.0, 3.0]])
    y = np.array([[2.0, 2.0, 4.0, 4.0], [1.0, 2.0, 3.0, 4.0], [5.0, 3.0, 1.0, -1.0]])
    result = stats.slope_of_columns(x, y)
    assert result[0] == pytest.approx(0.8)  # the worked example: 4 / 5
    assert math.isnan(result[1])  # x never changes
    # x - 1.5 is -1.5, -0.5, 0.5, 1.5 and y - 2 is 3, 1, -1, -3: -(4.5 + 0.5 + 0.5 + 4.5) / 5 = -2.
    assert result[2] == pytest.approx(-2.0)


def test_the_bootstrap_gives_a_range_for_r_squared_and_one_for_the_slope_from_the_same_samples() -> None:
    x, y = noisy_line(40, seed=5)
    ranges = stats.block_bootstrap(x, y, block=6, draws=200, seed=99)
    assert sorted(ranges) == ["r_squared", "slope"]
    assert ranges["r_squared"] == stats.block_bootstrap_r_squared(x, y, block=6, draws=200, seed=99)
    low, high = ranges["slope"]
    assert low < stats.ols(x, y).slope < high


def test_the_bootstrap_range_of_the_slope_is_rebuilt_exactly_from_its_seed_by_plain_loops() -> None:
    x, y = noisy_line(40, seed=5)
    block, draws, seed = 6, 200, 99
    # The same draws, made one by one: 7 blocks of 6 give 42 points, of which the first 40 are kept.
    generator = np.random.default_rng(seed)
    starts = generator.integers(0, 40, size=(draws, 7))
    slopes = []
    for row in starts:
        picked = [(start + step) % 40 for start in row for step in range(block)][:40]
        slopes.append(np.polyfit(x[picked], y[picked], 1)[0])
    expected = np.quantile(slopes, [0.025, 0.975])
    assert stats.block_bootstrap(x, y, block, draws, seed)["slope"] == pytest.approx(tuple(expected), rel=1e-9)


def test_the_bootstrap_of_an_exact_line_gives_its_slope_and_an_r_squared_of_one() -> None:
    x = np.arange(50.0) ** 1.5
    ranges = stats.block_bootstrap(x, 2 + 3 * x, block=5, draws=100, seed=0)
    assert ranges["slope"] == pytest.approx((3.0, 3.0))
    assert ranges["r_squared"] == pytest.approx((1.0, 1.0))


def test_the_bootstrap_refuses_when_y_never_changes_so_that_no_sample_has_an_r_squared() -> None:
    with pytest.raises(ValueError, match="fewer than 100 artificial samples had an R squared"):
        stats.block_bootstrap(np.arange(40.0), np.full(40, 2.5), block=5, draws=200, seed=0)


def test_the_bootstrap_refuses_when_fewer_than_a_hundred_samples_have_an_r_squared() -> None:
    # y moves in one point only. A sample of 40 single points misses that point with chance
    # (39 / 40)^40 = 0.36, and its y then never changes: about a third of the samples have no R squared.
    x = np.arange(40.0)
    y = np.zeros(40)
    y[0] = 1.0
    generator = np.random.default_rng(0)
    without = sum(0 not in generator.integers(0, 40, size=40) for _ in range(100))
    assert 0 < without < 100  # the first hundred samples: some have an R squared, and some have not
    with pytest.raises(ValueError, match="fewer than 100 artificial samples had an R squared"):
        stats.block_bootstrap(x, y, block=1, draws=100, seed=0)
    # With 400 draws more than a hundred samples hold the point, and the ranges are given.
    low, high = stats.block_bootstrap(x, y, block=1, draws=400, seed=0)["r_squared"]
    assert 0 <= low <= high <= 1


def chance_by_trying_every_ordering(x: list[float], y: list[float]) -> float:
    """The share of the orderings of y whose rank correlation with x is at least as far from 0 as the one seen."""
    seen = abs(scipy_stats.spearmanr(x, y).statistic)
    others = [abs(scipy_stats.spearmanr(x, ordering).statistic) for ordering in itertools.permutations(y)]
    return sum(other >= seen - 1e-9 for other in others) / len(others)


def test_five_points_in_perfectly_reversed_order() -> None:
    correlation, chance, method = stats.rank_correlation(np.array([1.0, 2.0, 3.0, 4.0, 5.0]),
                                                         np.array([50.0, 40.0, 30.0, 20.0, 10.0]))
    assert correlation == pytest.approx(-1.0)
    # Of the 5! = 120 orderings, only the reversed one and the matching one reach a correlation of -1 or 1.
    assert chance == pytest.approx(2 / 120, rel=1e-12)
    assert method == "exact"


def test_five_points_with_two_neighbours_swapped() -> None:
    # Ranks of x: 1, 2, 3, 4, 5. Ranks of y: 5, 4, 3, 1, 2. Differences -4, -2, 0, 3, 3.
    # Their squares: 16 + 4 + 0 + 9 + 9 = 38.
    # Rank correlation = 1 - 6 * 38 / (5 * (25 - 1)) = 1 - 228 / 120 = -0.9.
    # As far from 0: the two perfect orderings and the four with one pair of neighbours swapped, on either
    # side of 0, which is 2 * (1 + 4) = 10 of 120.
    x, y = [1.0, 2.0, 3.0, 4.0, 5.0], [5.0, 4.0, 3.0, 1.0, 2.0]
    correlation, chance, method = stats.rank_correlation(np.array(x), np.array(y))
    assert correlation == pytest.approx(-0.9)
    assert chance == pytest.approx(10 / 120, rel=1e-12)
    assert method == "exact"
    assert chance_by_trying_every_ordering(x, y) == pytest.approx(10 / 120, rel=1e-12)


@pytest.mark.parametrize(
    ("x", "y"),
    [
        ([1.0, 2.0, 3.0, 4.0], [2.0, 1.0, 4.0, 3.0]),
        ([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [3.0, 1.0, 6.0, 2.0, 5.0, 4.0]),
        ([1.0, 2.0, 2.0, 4.0, 5.0, 6.0], [3.0, 1.0, 1.0, 2.0, 7.0, 7.0]),  # equal values in both columns
        ([5.0, 5.0, 5.0, 1.0, 2.0], [1.0, 2.0, 3.0, 4.0, 5.0]),  # equal values in one column
    ],
)
def test_the_exact_chance_agrees_with_trying_every_ordering_one_by_one(x: list[float], y: list[float]) -> None:
    correlation, chance, method = stats.rank_correlation(np.array(x), np.array(y))
    assert correlation == pytest.approx(scipy_stats.spearmanr(x, y).statistic, rel=1e-12)
    assert chance == pytest.approx(chance_by_trying_every_ordering(x, y), rel=1e-12)
    assert method == "exact"


def test_two_points_always_rank_perfectly_so_the_chance_is_one() -> None:
    # Both orderings of two points give a correlation of 1 or -1: 2 of 2.
    correlation, chance, method = stats.rank_correlation(np.array([1.0, 2.0]), np.array([5.0, 3.0]))
    assert (correlation, chance, method) == (pytest.approx(-1.0), 1.0, "exact")


def test_many_points_get_the_large_sample_chance_of_scipy() -> None:
    generator = np.random.default_rng(10)
    most = stats.MOST_POINTS_FOR_EXACT_CHANCE
    x = generator.normal(0, 1, most + 1)
    y = x + generator.normal(0, 1, most + 1)
    correlation, chance, method = stats.rank_correlation(x, y)
    reference = scipy_stats.spearmanr(x, y)
    assert correlation == pytest.approx(reference.statistic, rel=1e-12)
    assert chance == reference.pvalue
    assert method == "approximate"
    # One point fewer is still few enough for every ordering to be tried.
    assert stats.rank_correlation(x[:most], y[:most])[2] == "exact"


@pytest.mark.parametrize(("x", "y"), [([3.0, 3.0, 3.0, 3.0], [1.0, 2.0, 3.0, 4.0]),
                                      ([1.0, 2.0, 3.0, 4.0], [7.0, 7.0, 7.0, 7.0])])
def test_a_column_that_never_changes_has_no_rank_correlation(x: list[float], y: list[float]) -> None:
    correlation, chance, method = stats.rank_correlation(np.array(x), np.array(y))
    assert math.isnan(correlation) and math.isnan(chance)
    assert method.startswith("undefined")


def test_an_exponent_shared_by_groups_with_their_own_constants_is_recovered() -> None:
    # Two stocks that both follow slope = c / depth^1.5, one with c = 1 and one with c = 100.
    depth = np.array([100.0, 200.0, 400.0, 1_000.0, 3_000.0, 9_000.0])
    constant = np.array([1.0, 1.0, 1.0, 100.0, 100.0, 100.0])
    slope = constant / depth**1.5
    law = stats.power_law_within_groups(depth, slope, ["one"] * 3 + ["hundred"] * 3)
    assert law.lam == pytest.approx(1.5)
    assert law.lam_interval == pytest.approx((1.5, 1.5), abs=1e-9)
    assert law.r_squared == pytest.approx(1.0)
    assert (law.n, law.groups) == (6, 2)
    # One line through all six points mixes the two constants up with the exponent: the deeper stock
    # has the larger constant, so the slopes fall far less with depth than inside either stock.
    assert abs(stats.power_law(depth, slope).lam - 1.5) > 0.1


def test_the_exponent_within_groups_agrees_with_statsmodels_given_a_dummy_for_each_group() -> None:
    generator = np.random.default_rng(11)
    group = ["a"] * 5 + ["b"] * 4 + ["c"] * 6
    depth = np.exp(generator.uniform(4, 9, 15))
    constant = np.array([{"a": 0.3, "b": 5.0, "c": 40.0}[name] for name in group])
    slope = constant / depth**0.8 * np.exp(generator.normal(0, 0.2, 15))
    law = stats.power_law_within_groups(depth, slope, group)
    # log(slope) on log(depth) and one column of ones and zeros for each group: the columns stand for log(c_g).
    dummies = np.column_stack([[float(name == each) for name in group] for each in ("a", "b", "c")])
    reference = sm.OLS(np.log(slope), np.column_stack([np.log(depth), dummies])).fit()
    low, high = reference.conf_int(0.05)[0]
    assert law.lam == pytest.approx(-reference.params[0], rel=1e-9)
    assert law.lam_interval == pytest.approx((-high, -low), rel=1e-9)
    # R squared is that of the logarithms once each group's own averages are taken off.
    labels = np.array(group)
    log_depth, log_slope = np.log(depth), np.log(slope)
    for each in ("a", "b", "c"):
        log_depth[labels == each] -= log_depth[labels == each].mean()
        log_slope[labels == each] -= log_slope[labels == each].mean()
    assert law.r_squared == pytest.approx(np.corrcoef(log_depth, log_slope)[0, 1] ** 2, rel=1e-9)
    assert (law.n, law.groups) == (15, 3)


def test_a_depth_that_is_the_same_three_times_in_every_group_is_refused() -> None:
    # Three equal numbers whose mean, in floating point, need not equal them exactly.
    depth = [0.1 * 3, 0.1 * 3, 0.1 * 3, 0.7, 0.7, 0.7]
    with pytest.raises(ValueError, match="never changes inside a group"):
        stats.power_law_within_groups(depth, [1.0, 2.0, 3.0, 2.0, 3.0, 5.0], ["a"] * 3 + ["b"] * 3)


@pytest.mark.parametrize(
    ("depth", "slope", "group", "message"),
    [
        ([100.0, 0.0, 300.0, 400.0], [0.4, 0.3, 0.2, 0.1], ["a", "a", "b", "b"], "must be positive"),
        ([100.0, 200.0, 300.0, 400.0], [0.4, -0.3, 0.2, 0.1], ["a", "a", "b", "b"], "must be positive"),
        ([100.0, 200.0, 300.0, 400.0], [0.4, 0.0, 0.2, 0.1], ["a", "a", "b", "b"], "must be positive"),
        ([100.0, 200.0, 300.0, 400.0], [0.4, 0.3, 0.2, 0.1], ["a", "a", "b"], "every point needs a group"),
        # Three points in two groups: 3 - 2 - 1 = 0 degrees of freedom.
        ([100.0, 200.0, 300.0], [0.4, 0.3, 0.2], ["a", "a", "b"], "too few points for the number of groups"),
        ([100.0, 100.0, 500.0, 500.0, 900.0, 900.0], [0.4, 0.3, 0.2, 0.1, 0.2, 0.3], ["a", "a", "b", "b", "c", "c"],
         "never changes inside a group"),
    ],
)
def test_points_in_groups_that_cannot_be_fitted_are_refused(
    depth: list[float], slope: list[float], group: list[str], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        stats.power_law_within_groups(np.array(depth), np.array(slope), group)
