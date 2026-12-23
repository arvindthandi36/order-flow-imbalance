"""Tests for the statistics: each against a hand calculation or an independent library."""

from __future__ import annotations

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
    # New points that fall as x rises: the line misses by 3.6 and 6.2, the benchmark by 2 and 4.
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
