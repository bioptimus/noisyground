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

"""Precision of the measurement: estimators of Corr(O, T) from the counts alone.

All functions work column by column: ``counts`` is a (spots x genes) array of raw
counts (a 1-D array is treated as a single gene) and the result has one value per
gene. An estimate is set to 0 when the estimated signal variance is not positive, that
is when the observed variation of the gene is entirely explained by sampling noise.

One noise model is provided per scale on which predictions are compared:

* ``"counts"``: O | T ~ Poisson(T), and Corr(O, T)^2 = (s2 - mean) / s2.
* ``"proportion"``: O | T, N ~ Binomial(N, T / S). The proportion t = O / N is
  compared, and Corr(O / N, T / S)^2 = (s2 - mean(t (1 - t) / (N - 1))) / s2
  ("spotnorm" estimator).
* ``"log1p"``: O | T ~ Poisson(T). log(1 + O) is compared with g(T) = E[log(1 + O) | T],
  using the exact Poisson Var(log(1 + O) | T) averaged under a method-of-moments Gamma
  distribution for T (64 equal-probability quantiles).

Notation (O the observation, T the truth, N the spot total) follows Vert (2026),
"Beyond the noisy ground truth", Section 4.2.
"""

from __future__ import annotations

import functools

import numpy as np
from scipy import special
from scipy import stats

SCALES = ("proportion", "log1p", "counts")

MISSING_TOTALS_MESSAGE = (
    "the proportion scale needs `totals`, the total count of each spot over all genes"
)


def _as_matrix(counts: np.ndarray) -> tuple[np.ndarray, bool]:
    """Returns a float (spots x genes) array and whether the input was 1-D."""
    matrix = np.asarray(counts, dtype=np.float64)
    if matrix.ndim == 1:
        return matrix[:, None], True
    if matrix.ndim != 2:
        raise ValueError("expected a (spots x genes) array")
    return matrix, False


def _output(values: np.ndarray, is_single_gene: bool) -> np.ndarray | float:
    return float(values[0]) if is_single_gene else values


def _check_scale(scale: str) -> None:
    if scale not in SCALES:
        raise ValueError(f"scale must be one of {SCALES}, got {scale!r}")


def transform(
    counts: np.ndarray, totals: np.ndarray | None = None, scale: str = "proportion"
) -> np.ndarray:
    """Returns the observation on the chosen scale.

    Args:
      counts: Raw counts, (spots x genes) or (spots,).
      totals: Total count of each spot over all genes; needed for "proportion".
      scale: "proportion" (counts / totals), "log1p" (log(1 + counts)) or "counts".

    Returns:
      The transformed counts, with the shape of ``counts``.

    Raises:
      ValueError: If the scale is unknown, or totals are missing for "proportion".
    """
    _check_scale(scale)
    values = np.asarray(counts, dtype=np.float64)
    if scale == "proportion":
        if totals is None:
            raise ValueError(MISSING_TOTALS_MESSAGE)
        totals = np.asarray(totals, dtype=np.float64)
        return values / (totals[:, None] if values.ndim == 2 else totals)
    if scale == "log1p":
        return np.log1p(values)
    return values


def precision_counts(counts: np.ndarray) -> np.ndarray | float:
    """Poisson estimator sqrt((s2 - mean) / s2) of Corr(O, T) on the count scale.

    Args:
      counts: Raw counts, (spots x genes) or (spots,).

    Returns:
      One estimate per gene (a float for 1-D input); 0 where s2 <= mean.
    """
    matrix, is_single_gene = _as_matrix(counts)
    mean = matrix.mean(0)
    variance = matrix.var(0, ddof=1)
    signal = variance - mean
    has_signal = (variance > 0) & (signal > 0)
    estimate = np.zeros(matrix.shape[1])
    estimate[has_signal] = np.sqrt(signal[has_signal] / variance[has_signal])
    return _output(estimate, is_single_gene)


def precision_proportion(counts: np.ndarray, totals: np.ndarray) -> np.ndarray | float:
    """Spotnorm estimator of Corr(O / N, T / S) on the proportion scale.

    The binomial noise term is estimated without bias by the mean of
    t (1 - t) / (N - 1) over the spots with N >= 2, where t = O / N.

    Args:
      counts: Raw counts, (spots x genes) or (spots,).
      totals: Total count of each spot over all measured genes, (spots,).

    Returns:
      One estimate per gene (a float for 1-D input); 0 where no signal is detected.

    Raises:
      ValueError: If ``totals`` does not have one entry per spot.
    """
    matrix, is_single_gene = _as_matrix(counts)
    totals = np.asarray(totals, dtype=np.float64)
    if totals.shape != (matrix.shape[0],):
        raise ValueError("totals must have one entry per spot (row of counts)")
    proportion = matrix / totals[:, None]
    variance = proportion.var(0, ddof=1)
    usable = totals >= 2
    noise = (
        proportion[usable] * (1 - proportion[usable]) / (totals[usable, None] - 1)
    ).mean(0)
    signal = variance - noise
    has_signal = (variance > 0) & (signal > 0) & (usable.sum() >= 2)
    estimate = np.zeros(matrix.shape[1])
    estimate[has_signal] = np.sqrt(signal[has_signal] / variance[has_signal])
    return _output(estimate, is_single_gene)


def _exact_log1p_variance(rate: float) -> float:
    """Exact Var(log(1 + O)) for O ~ Poisson(rate), by summing the distribution."""
    if rate <= 0:
        return 0.0
    max_count = int(rate + 10.0 * np.sqrt(max(rate, 1.0)) + 20)
    support = np.arange(max_count + 1)
    probability = stats.poisson.pmf(support, rate)
    log_values = np.log1p(support)
    mean = float((probability * log_values).sum())
    return float((probability * (log_values - mean) ** 2).sum())


@functools.cache
def _log1p_variance_table() -> tuple[np.ndarray, np.ndarray]:
    """Exact variances at 800 log-spaced rates in [1e-6, 1e4], built once."""
    log_rates = np.linspace(np.log(1e-6), np.log(1e4), 800)
    variances = np.array([_exact_log1p_variance(float(r)) for r in np.exp(log_rates)])
    return log_rates, variances


def poisson_log1p_variance(rate: np.ndarray | float) -> np.ndarray:
    """Var(log(1 + O) | T = rate) for O ~ Poisson(rate), vectorized.

    Interpolated in log(rate) from 800 exact sums for 1e-6 <= rate <= 1e4 (computed on
    first use, in well under a second), with the asymptotes rate log(2)^2 below that
    range and 1 / rate above it.

    Args:
      rate: Poisson rate(s), any shape.

    Returns:
      The variances, with the shape of ``rate``.
    """
    log_rates, variances = _log1p_variance_table()
    rate = np.asarray(rate, dtype=float)
    result = np.interp(np.log(np.clip(rate, 1e-6, 1e4)), log_rates, variances)
    result = np.where(rate < 1e-6, rate * np.log(2.0) ** 2, result)
    return np.where(rate > 1e4, 1.0 / np.maximum(rate, 1.0), result)


def precision_log1p(counts: np.ndarray, num_quantiles: int = 64) -> np.ndarray | float:
    """Estimator of Corr(log(1 + O), g(T)) under Poisson noise and a Gamma truth.

    E[v(T)], with v(t) = Var(log(1 + O) | T = t), is the mean of v at the midpoints of
    ``num_quantiles`` equal-probability intervals of the Gamma distribution fitted by
    the method of moments (shape mean^2 / (s2 - mean)). When the counts are not
    overdispersed (s2 <= mean), v(mean) is used.

    Args:
      counts: Raw counts, (spots x genes) or (spots,).
      num_quantiles: Number of quantiles of the fitted Gamma distribution.

    Returns:
      One estimate per gene (a float for 1-D input); 0 where no signal is detected.
    """
    matrix, is_single_gene = _as_matrix(counts)
    quantiles = (np.arange(num_quantiles) + 0.5) / num_quantiles
    log_counts = np.log1p(matrix)
    log_variance = log_counts.var(0, ddof=1)
    mean = matrix.mean(0)
    variance = matrix.var(0, ddof=1)
    expected_noise = poisson_log1p_variance(mean)
    overdispersed = (variance > mean) & (mean > 0)
    if overdispersed.any():
        shape = mean[overdispersed] ** 2 / (
            variance[overdispersed] - mean[overdispersed]
        )
        rates = (mean[overdispersed] / shape)[:, None] * special.gammaincinv(
            shape[:, None], quantiles[None, :]
        )
        expected_noise[overdispersed] = poisson_log1p_variance(rates).mean(1)
    signal = log_variance - expected_noise
    has_signal = (log_variance > 0) & (mean > 0) & (signal > 0)
    estimate = np.zeros(matrix.shape[1])
    estimate[has_signal] = np.sqrt(signal[has_signal] / log_variance[has_signal])
    return _output(estimate, is_single_gene)


def precision(
    counts: np.ndarray, totals: np.ndarray | None = None, scale: str = "proportion"
) -> np.ndarray | float:
    """Estimated precision Corr(O, T) of the measurement on the chosen scale.

    Args:
      counts: Raw counts, (spots x genes) or (spots,).
      totals: Total count of each spot over all genes; needed for "proportion".
      scale: "proportion", "log1p" or "counts".

    Returns:
      One estimate per gene (a float for 1-D input).

    Raises:
      ValueError: If the scale is unknown, or totals are missing for "proportion".
    """
    _check_scale(scale)
    if scale == "proportion":
        if totals is None:
            raise ValueError(MISSING_TOTALS_MESSAGE)
        return precision_proportion(counts, totals)
    if scale == "log1p":
        return precision_log1p(counts)
    return precision_counts(counts)
