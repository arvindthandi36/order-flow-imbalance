"""The statistics used on the windows, written out so that every step can be followed.

The line through the points
---------------------------
Each window k gives a pair: its order flow imbalance x_k and its price change
y_k. Ordinary least squares picks the intercept a and the slope b that make
the sum of squared misses, sum of (y_k - a - b x_k)^2, as small as it can be:

    b = sum of (x_k - mean x)(y_k - mean y) / sum of (x_k - mean x)^2
    a = mean y - b * mean x

R squared is the share of the ups and downs of y that the line accounts for:

    R2 = 1 - sum of squared misses / sum of (y_k - mean y)^2

With one explaining variable it is the square of the correlation of x and y.

A worked example: x = 1, 2, 3, 4 and y = 2, 2, 4, 4. The means are 2.5 and 3.
    sum of (x - 2.5)(y - 3) = 1.5 + 0.5 + 0.5 + 1.5 = 4
    sum of (x - 2.5)^2      = 2.25 + 0.25 + 0.25 + 2.25 = 5
    b = 4 / 5 = 0.8          a = 3 - 0.8 * 2.5 = 1
    the line gives 1.8, 2.6, 3.4, 4.2; the misses are 0.2, -0.6, 0.6, -0.2
    R2 = 1 - (0.04 + 0.36 + 0.36 + 0.04) / (1 + 1 + 1 + 1) = 1 - 0.8 / 4 = 0.8

How sure the slope is
---------------------
The textbook standard error assumes that the misses of different windows are
unrelated and equally large. Here neither holds: busy stretches have larger
misses, and neighbouring windows resemble each other. The standard errors
used are therefore those of Newey and West (1987), called HAC, which allow
misses to differ in size and to be related up to L windows apart:

    cov(a, b) = (X'X)^-1  S  (X'X)^-1
    S = sum over j = -L..L of w_j * sum over k of u_k u_(k-j) x_k x_(k-j)'
    w_j = 1 - |j| / (L + 1)

where x_k is the pair (1, x_k), u_k the miss of window k, and the weights w_j
fade from 1 to 0 so that the result can never be negative. L follows the usual
rule of thumb, the whole part of 4 * (n / 100)^(2/9). The 95% interval is the
estimate plus or minus 1.96 standard errors.

The rule of thumb is not a guarantee. Where misses stay related further apart
than L windows the standard error comes out too small, so ofi.regressions also
reports it with more lags. And "plus or minus 1.96" assumes the estimate is
spread evenly around the truth, which fails when a few windows carry most of
the spread of x; the bootstrap below gives a second interval for the slope
that makes no such assumption.

How sure R squared is
---------------------
R squared has no simple standard error, so its interval comes from a block
bootstrap: build many artificial days by drawing blocks of neighbouring
windows from the real day, with replacement, until each has as many windows
as the real one; compute R squared on each; report the range that holds the
middle 95% of them. Drawing whole blocks, not single windows, keeps the
resemblance between neighbouring windows that single draws would destroy.
The random numbers start from a fixed seed, so the interval is the same on
every run.

Out of sample
-------------
A line fitted on one stretch is judged on another by

    out-of-sample R2 = 1 - sum of (y_k - a - b x_k)^2 / sum of (y_k - m)^2

over the windows of the second stretch, where a and b come from the first
stretch and m is the first stretch's mean of y: the forecast of someone who
knows the first stretch but has no model. It is negative when the line does
worse than that.
"""

from __future__ import annotations

import dataclasses
import itertools
import math

import numpy as np
from scipy import stats as scipy_stats

# The bootstrap holds about this many numbers in memory at a time.
BATCH_NUMBERS: int = 4_000_000

# Half the width of a 95% interval, in standard errors, for a normally distributed estimate.
Z_95: float = 1.959963984540054


@dataclasses.dataclass(frozen=True)
class Fit:
    """A fitted line y = intercept + slope * x and how well it fits."""

    intercept: float
    slope: float
    r_squared: float
    n: int
    residuals: np.ndarray  # the misses: y - intercept - slope * x


def require_pairs(x: np.ndarray, y: np.ndarray, least: int) -> tuple[np.ndarray, np.ndarray]:
    """Both columns as floating-point numbers, after checking that they can be fitted."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x.ndim != 1 or x.shape != y.shape:
        raise ValueError(f"x and y must be two columns of one length, not {x.shape} and {y.shape}")
    if len(x) < least:
        raise ValueError(f"at least {least} points are needed, not {len(x)}")
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("x and y must be known, finite numbers")
    return x, y


def ols(x: np.ndarray, y: np.ndarray) -> Fit:
    """The least-squares line through the points (x, y)."""
    x, y = require_pairs(x, y, least=3)
    x_off, y_off = x - x.mean(), y - y.mean()
    spread_x, spread_y = float(x_off @ x_off), float(y_off @ y_off)
    if spread_x == 0:
        raise ValueError("x never changes, so no slope can be fitted")
    slope = float(x_off @ y_off) / spread_x
    intercept = float(y.mean() - slope * x.mean())
    residuals = y - intercept - slope * x
    # If y never changes there is nothing to explain, and R squared is not defined.
    r_squared = math.nan if spread_y == 0 else 1 - float(residuals @ residuals) / spread_y
    return Fit(intercept, slope, r_squared, len(x), residuals)


def newey_west_lags(n: int) -> int:
    """How many windows apart misses are allowed to be related: the whole part of 4 * (n / 100)^(2/9)."""
    return int(math.floor(4 * (n / 100) ** (2 / 9)))


def hac_standard_errors(x: np.ndarray, residuals: np.ndarray, lags: int) -> tuple[float, float]:
    """Newey-West standard errors of the intercept and of the slope."""
    x, residuals = require_pairs(x, residuals, least=3)
    if lags < 0 or lags >= len(x):
        raise ValueError(f"the number of lags must be from 0 to {len(x) - 1}, not {lags}")
    design = np.column_stack([np.ones(len(x)), x])
    scores = design * residuals[:, None]  # one row per window: u_k * (1, x_k)
    middle = scores.T @ scores
    for lag in range(1, lags + 1):
        weight = 1 - lag / (lags + 1)
        cross = scores[lag:].T @ scores[:-lag]
        middle += weight * (cross + cross.T)
    bread = np.linalg.inv(design.T @ design)
    covariance = bread @ middle @ bread
    return float(math.sqrt(covariance[0, 0])), float(math.sqrt(covariance[1, 1]))


def interval_95(estimate: float, standard_error: float) -> tuple[float, float]:
    """The estimate plus or minus 1.96 standard errors."""
    return estimate - Z_95 * standard_error, estimate + Z_95 * standard_error


def r_squared_of_columns(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """R squared of the least-squares line for each row of two tables of equal shape.

    Each row is one artificial sample. A row in which x or y never changes has NaN.
    """
    x_off = x - x.mean(axis=1, keepdims=True)
    y_off = y - y.mean(axis=1, keepdims=True)
    cross = (x_off * y_off).sum(axis=1)
    spread = (x_off**2).sum(axis=1) * (y_off**2).sum(axis=1)
    result: np.ndarray = np.where(spread > 0, cross**2 / np.where(spread > 0, spread, 1), np.nan)
    return result


def slope_of_columns(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Slope of the least-squares line for each row of two tables of equal shape. NaN where x never changes."""
    x_off = x - x.mean(axis=1, keepdims=True)
    y_off = y - y.mean(axis=1, keepdims=True)
    spread = (x_off**2).sum(axis=1)
    result: np.ndarray = np.where(spread > 0, (x_off * y_off).sum(axis=1) / np.where(spread > 0, spread, 1), np.nan)
    return result


def middle_95(values: list[np.ndarray], what: str) -> tuple[float, float]:
    """The range holding the middle 95% of the known numbers among `values`."""
    known = np.concatenate(values)
    known = known[np.isfinite(known)]
    if len(known) < 100:
        raise ValueError(f"fewer than 100 artificial samples had {what}")
    low, high = np.quantile(known, [0.025, 0.975])
    return float(low), float(high)


def block_bootstrap(
    x: np.ndarray, y: np.ndarray, block: int, draws: int, seed: int
) -> dict[str, tuple[float, float]]:
    """The ranges holding the middle 95% of R squared and of the slope over `draws` artificial samples.

    Each sample is made of blocks of `block` neighbouring points, each block
    starting at a point drawn at random and running on past the end to the
    start if it has to (the "circular" block bootstrap). Both ranges come
    from the same samples.
    """
    x, y = require_pairs(x, y, least=3)
    n = len(x)
    if not 1 <= block <= n:
        raise ValueError(f"the block length must be from 1 to {n}, not {block}")
    if draws < 100:
        raise ValueError(f"at least 100 draws are needed for a 95% range, not {draws}")
    generator = np.random.default_rng(seed)
    blocks_needed = math.ceil(n / block)
    within = np.arange(block)
    values: list[np.ndarray] = []
    slopes: list[np.ndarray] = []
    batch = max(1, min(draws, BATCH_NUMBERS // n))  # the samples are made a batch at a time
    for first in range(0, draws, batch):
        count = min(batch, draws - first)
        starts = generator.integers(0, n, size=(count, blocks_needed))
        rows = ((starts[:, :, None] + within[None, None, :]) % n).reshape(count, -1)[:, :n]
        values.append(r_squared_of_columns(x[rows], y[rows]))
        slopes.append(slope_of_columns(x[rows], y[rows]))
    return {"r_squared": middle_95(values, "an R squared"), "slope": middle_95(slopes, "a slope")}


def block_bootstrap_r_squared(
    x: np.ndarray, y: np.ndarray, block: int, draws: int, seed: int
) -> tuple[float, float]:
    """The range holding the middle 95% of R squared over `draws` artificial samples (see block_bootstrap)."""
    return block_bootstrap(x, y, block, draws, seed)["r_squared"]


# With this many points or fewer, every ordering is tried to find the chance of a rank correlation.
MOST_POINTS_FOR_EXACT_CHANCE: int = 8


def ranks(values: np.ndarray) -> np.ndarray:
    """The rank of each value, 1 for the smallest; equal values share the average of their ranks."""
    result: np.ndarray = scipy_stats.rankdata(values)
    return result


def rank_correlation(x: np.ndarray, y: np.ndarray) -> tuple[float, float, str]:
    """Spearman's rank correlation of x and y, the chance of one at least as far from 0, and how it was found.

    The rank correlation is the ordinary correlation of the ranks. If x and y
    were unrelated, every ordering of y's ranks against x's would be equally
    likely. With few points all orderings are tried, and the chance is the
    share of them whose correlation is at least as far from zero as the one
    seen ("exact"): with five points and a perfect ranking that is 2 of 120.
    The usual formula is a large-sample approximation and is badly wrong for
    so few points, so it is used only above MOST_POINTS_FOR_EXACT_CHANCE
    ("approximate").
    """
    x, y = require_pairs(x, y, least=2)
    x_ranks, y_ranks = ranks(x), ranks(y)
    if np.ptp(x_ranks) == 0 or np.ptp(y_ranks) == 0:
        return math.nan, math.nan, "undefined: one of the two never changes"
    seen = float(np.corrcoef(x_ranks, y_ranks)[0, 1])
    if len(x) > MOST_POINTS_FOR_EXACT_CHANCE:
        return seen, float(scipy_stats.spearmanr(x, y).pvalue), "approximate"
    orderings = np.array(list(itertools.permutations(y_ranks)))
    x_off = x_ranks - x_ranks.mean()
    y_off = orderings - y_ranks.mean()
    correlations = (y_off @ x_off) / math.sqrt(float(x_off @ x_off) * float(y_off[0] @ y_off[0]))
    as_far = np.abs(correlations) >= abs(seen) - 1e-12
    return seen, float(as_far.mean()), "exact"


def out_of_sample_r_squared(fit: Fit, benchmark: float, x: np.ndarray, y: np.ndarray) -> float:
    """1 - (squared misses of the fitted line) / (squared misses of the constant `benchmark`), on new points."""
    x, y = require_pairs(x, y, least=1)
    misses = y - fit.intercept - fit.slope * x
    baseline = y - benchmark
    total = float(baseline @ baseline)
    if total == 0:
        return math.nan
    return 1 - float(misses @ misses) / total


@dataclasses.dataclass(frozen=True)
class PowerLaw:
    """A fitted relation slope = c / depth^lam, found as a straight line through the logarithms."""

    lam: float
    lam_interval: tuple[float, float]
    c: float
    c_interval: tuple[float, float]
    r_squared: float
    n: int


@dataclasses.dataclass(frozen=True)
class WithinLaw:
    """The exponent of slope = c / depth^lam when every group has its own c."""

    lam: float
    lam_interval: tuple[float, float]
    r_squared: float  # of the logarithms, after each group's own averages are taken off
    n: int
    groups: int


def power_law_within_groups(depth: np.ndarray, slope: np.ndarray, group: list[str]) -> WithinLaw:
    """Fit one exponent lam to points in groups, letting every group have its own constant c.

    log(slope) = log(c_g) - lam * log(depth) for a point of group g. Taking
    each group's average off both logarithms removes c_g, and lam is then the
    slope of one line through all the points. It answers: when the SAME
    stock's book is deeper, is its slope smaller? Differences between stocks
    play no part. The interval uses Student's t with n - groups - 1 degrees
    of freedom, one lost for each group's average and one for lam.
    """
    depth, slope = require_pairs(depth, slope, least=3)
    if (depth <= 0).any() or (slope <= 0).any():
        raise ValueError("depths and slopes must be positive to take logarithms")
    if len(group) != len(depth):
        raise ValueError("every point needs a group")
    names = sorted(set(group))
    freedom = len(depth) - len(names) - 1
    if freedom < 1:
        raise ValueError("too few points for the number of groups")
    labels = np.array(group)
    # Judged on the numbers as given: after the group means are taken off, rounding can leave a constant
    # column a hair away from zero.
    if all(np.ptp(depth[labels == name]) == 0 for name in names) or all(
        np.ptp(slope[labels == name]) == 0 for name in names
    ):
        raise ValueError("depth or slope never changes inside a group")
    log_depth, log_slope = np.log(depth), np.log(slope)
    for name in names:
        inside = labels == name
        log_depth[inside] -= log_depth[inside].mean()
        log_slope[inside] -= log_slope[inside].mean()
    spread = float(log_depth @ log_depth)
    total = float(log_slope @ log_slope)
    line = float(log_depth @ log_slope) / spread
    misses = log_slope - line * log_depth
    squared = float(misses @ misses)
    error = math.sqrt(squared / freedom / spread)
    width = float(scipy_stats.t.ppf(0.975, freedom))
    return WithinLaw(
        lam=-line,
        lam_interval=(-line - width * error, -line + width * error),
        r_squared=1 - squared / total,
        n=len(depth),
        groups=len(names),
    )


def power_law(depth: np.ndarray, slope: np.ndarray) -> PowerLaw:
    """Fit slope = c / depth^lam by least squares on log(slope) = log(c) - lam * log(depth).

    With few points the textbook standard errors are used, and the 95%
    intervals take their width from Student's t distribution with n - 2
    degrees of freedom, which is wider than 1.96 when n is small.
    """
    depth, slope = require_pairs(depth, slope, least=3)
    if (depth <= 0).any() or (slope <= 0).any():
        raise ValueError("depths and slopes must be positive to take logarithms")
    log_depth, log_slope = np.log(depth), np.log(slope)
    fit = ols(log_depth, log_slope)
    n = fit.n
    variance = float(fit.residuals @ fit.residuals) / (n - 2)
    off = log_depth - log_depth.mean()
    spread = float(off @ off)
    slope_error = math.sqrt(variance / spread)
    intercept_error = math.sqrt(variance * (1 / n + log_depth.mean() ** 2 / spread))
    width = float(scipy_stats.t.ppf(0.975, n - 2))
    lam = -fit.slope
    log_c = (fit.intercept - width * intercept_error, fit.intercept + width * intercept_error)
    return PowerLaw(
        lam=lam,
        lam_interval=(lam - width * slope_error, lam + width * slope_error),
        c=math.exp(fit.intercept),
        c_interval=(math.exp(log_c[0]), math.exp(log_c[1])),
        r_squared=fit.r_squared,
        n=n,
    )
