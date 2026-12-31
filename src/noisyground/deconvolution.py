# Copyright 2026 Bioptimus
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""How many genes? Empirical Bayes estimate of the fraction pi1 of genes with D > 0.

Model: D_hat_g | D_g ~ N(D_g, s_g^2), with the true D_g drawn from an unknown
distribution G. G is estimated by nonparametric maximum likelihood on a grid of
[-2, 1], the range of D, with the EM algorithm, and pi1 = G(D > 0) (Vert, 2026,
Section 4.5). A confidence interval comes from resampling the independent units: whole
slides when ``groups`` is given (genes on one slide share spots), genes otherwise.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

DEFAULT_GRID = np.round(np.linspace(-2, 1, 301), 4)


def standard_error_from_interval(
    lower: np.ndarray, upper: np.ndarray, floor: float = 1e-4
) -> np.ndarray:
    """Reads a standard error from a 95% interval: its width / (2 x 1.96).

    Args:
      lower: Lower bounds of the intervals.
      upper: Upper bounds of the intervals.
      floor: Smallest standard error returned.

    Returns:
      The standard errors.
    """
    width = np.asarray(upper, float) - np.asarray(lower, float)
    return np.clip(width / 3.92, floor, None)


def deconvolve(
    d_hat: np.ndarray,
    standard_errors: np.ndarray,
    grid: np.ndarray | None = None,
    num_iterations: int = 300,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimates the distribution of the true D by nonparametric maximum likelihood.

    Args:
      d_hat: Estimates of D, one per unit.
      standard_errors: Their standard errors.
      grid: Support of the estimated distribution; defaults to DEFAULT_GRID.
      num_iterations: Number of EM iterations.

    Returns:
      A tuple (grid, weights): the support and the estimated probabilities.
    """
    grid = DEFAULT_GRID if grid is None else np.asarray(grid, float)
    d_hat = np.asarray(d_hat, float)
    standard_errors = np.asarray(standard_errors, float)
    log_likelihood = (
        -0.5 * ((d_hat[:, None] - grid[None, :]) / standard_errors[:, None]) ** 2
    )
    # Rescaling each row leaves the EM update unchanged and avoids underflow.
    likelihood = np.exp(log_likelihood - log_likelihood.max(1, keepdims=True))
    weights = np.full(len(grid), 1 / len(grid))
    for _ in range(num_iterations):
        marginal = likelihood @ weights
        weights = weights * (likelihood / marginal[:, None]).mean(0)
    return grid, weights


def _column_name(delta: float) -> str:
    return "pi1" if delta == 0 else f"pi1_above_{delta:g}"


def pi1(
    d_hat: np.ndarray,
    standard_errors: np.ndarray | None = None,
    *,
    lower: np.ndarray | None = None,
    upper: np.ndarray | None = None,
    groups: Sequence | None = None,
    deltas: Sequence[float] = (0.0, 0.02),
    num_resamples: int = 60,
    seed: int | np.random.Generator = 0,
    grid: np.ndarray | None = None,
    num_iterations: int = 300,
    resample_iterations: int = 150,
) -> pd.Series:
    """Estimates the fraction of tested genes (or slide-gene pairs) with D > delta.

    Args:
      d_hat: Estimates of D, as returned by ``compare`` (column D_hat).
      standard_errors: Their standard errors. If None, read from ``lower`` and
        ``upper``.
      lower: Lower bounds of the 95% intervals (column D_lower of ``compare``).
      upper: Upper bounds of the 95% intervals (column D_upper of ``compare``).
      groups: Label of the independent unit of each estimate (for example the slide of
        each pair), resampled for the interval; without it, estimates are resampled.
      deltas: Thresholds; 0 gives pi1 itself.
      num_resamples: Number of resamples for the 95% interval.
      seed: Seed, or numpy Generator, of the resampling.
      grid: Support of the deconvolved distribution; defaults to DEFAULT_GRID.
      num_iterations: Number of EM iterations of the main fit.
      resample_iterations: Number of EM iterations on each resample.

    Returns:
      A Series with num_estimates, num_groups and, for each delta, the estimate and its
      interval: pi1, pi1_lower, pi1_upper for delta = 0, and pi1_above_<delta>,
      pi1_above_<delta>_lower, pi1_above_<delta>_upper otherwise.

    Raises:
      ValueError: If neither standard errors nor intervals are given, or shapes differ.
    """
    d_hat = np.asarray(d_hat, float)
    if standard_errors is None:
        if lower is None or upper is None:
            raise ValueError("give standard_errors, or lower and upper")
        standard_errors = standard_error_from_interval(lower, upper)
    standard_errors = np.asarray(standard_errors, float)
    if d_hat.shape != standard_errors.shape or d_hat.ndim != 1:
        raise ValueError("d_hat and standard_errors must be 1-D of the same length")
    grid, weights = deconvolve(d_hat, standard_errors, grid, num_iterations)
    rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
    if groups is not None:
        labels = pd.Series(np.asarray(groups))
        unique_groups = labels.unique()
        rows_of_group = labels.groupby(labels).indices
    resampled = {delta: [] for delta in deltas}
    for _ in range(num_resamples):
        if groups is not None:
            chosen = rng.choice(unique_groups, len(unique_groups))
            rows = np.concatenate([rows_of_group[group] for group in chosen])
        else:
            rows = rng.integers(0, len(d_hat), len(d_hat))
        _, resampled_weights = deconvolve(
            d_hat[rows], standard_errors[rows], grid, resample_iterations
        )
        for delta in deltas:
            resampled[delta].append(resampled_weights[grid > delta].sum())
    estimates = {
        "num_estimates": len(d_hat),
        "num_groups": len(unique_groups) if groups is not None else np.nan,
    }
    for delta in deltas:
        name = _column_name(delta)
        values = np.asarray(resampled[delta])
        estimates[name] = weights[grid > delta].sum()
        estimates[name + "_lower"] = (
            np.quantile(values, 0.025) if len(values) else np.nan
        )
        estimates[name + "_upper"] = (
            np.quantile(values, 0.975) if len(values) else np.nan
        )
    return pd.Series(estimates)
