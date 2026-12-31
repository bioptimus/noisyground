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

"""Tests of the precision estimators against simulations with a known truth."""

import numpy as np
import pytest
from conftest import simulate
from scipy import stats

import noisyground as ng


@pytest.mark.parametrize("mean,variation", [(0.5, 1.0), (2, 0.7), (10, 0.3), (30, 1.2)])
def test_counts_recovers_poisson_precision(rng, mean, variation):
    _, counts, _, precision = simulate(1, 40000, mean, variation, 0.5, rng)
    assert abs(ng.precision_counts(counts[:, 0]) - precision[0]) < 0.02


@pytest.mark.parametrize("alpha,beta", [(2, 400), (5, 2000), (1, 100)])
def test_proportion_recovers_binomial_precision(rng, alpha, beta):
    num_spots = 40000
    totals = rng.poisson(3000, num_spots).astype(float)
    proportion = rng.beta(alpha, beta, num_spots)
    counts = rng.binomial(totals.astype(int), proportion).astype(float)
    noise = np.mean(proportion * (1 - proportion) / totals)
    expected = np.sqrt(proportion.var() / (proportion.var() + noise))
    assert abs(ng.precision_proportion(counts, totals) - expected) < 0.02


def _log1p_conditional_mean(rate):
    """E[log(1 + O) | T = rate] for O ~ Poisson(rate), by exact summation on a grid."""
    grid = np.exp(np.linspace(np.log(1e-4), np.log(rate.max() + 1), 400))
    support = np.arange(int(grid.max() + 12 * np.sqrt(grid.max()) + 30))
    probability = stats.poisson.pmf(support[None, :], grid[:, None])
    on_grid = (probability * np.log1p(support)[None, :]).sum(1)
    return np.interp(rate, grid, on_grid)


@pytest.mark.parametrize(
    "mean,variation", [(0.5, 1.0), (1.5, 0.8), (5, 0.6), (20, 0.4)]
)
def test_log1p_recovers_precision(rng, mean, variation):
    truth, counts, _, _ = simulate(1, 40000, mean, variation, 0.5, rng)
    expected = np.corrcoef(np.log1p(counts[:, 0]), _log1p_conditional_mean(truth[:, 0]))
    assert abs(ng.precision_log1p(counts[:, 0]) - expected[0, 1]) < 0.02


@pytest.mark.parametrize("rate", [1e-3, 0.05, 0.3, 1.0, 4.0, 17.0, 250.0])
def test_log1p_variance_table_matches_exact_sum(rate):
    support = np.arange(int(rate + 20 * np.sqrt(rate) + 50))
    probability = stats.poisson.pmf(support, rate)
    values = np.log1p(support)
    exact = (probability * (values - (probability * values).sum()) ** 2).sum()
    assert abs(ng.poisson_log1p_variance(rate) - exact) <= 2e-3 * exact + 1e-9


def test_no_signal_gives_low_precision(rng):
    counts = rng.poisson(3.0, (3000, 50)).astype(float)  # constant truth
    for estimator in (ng.precision_counts, ng.precision_log1p):
        estimate = estimator(counts)
        assert estimate.shape == (50,)
        assert (estimate >= 0).all() and np.median(estimate) < 0.15
    totals = np.full(3000, 2000.0)
    assert np.median(ng.precision_proportion(counts, totals)) < 0.15


def test_shapes_and_dispatch(rng):
    _, counts, _, _ = simulate(4, 500, 3, 0.8, 0.5, rng)
    totals = counts.sum(1) + 1000
    assert isinstance(ng.precision(counts[:, 0], totals, "proportion"), float)
    assert ng.precision(counts, scale="log1p").shape == (4,)
    np.testing.assert_allclose(
        ng.transform(counts, totals, "proportion"), counts / totals[:, None]
    )
    np.testing.assert_allclose(ng.transform(counts, scale="log1p"), np.log1p(counts))
    with pytest.raises(ValueError):
        ng.precision(counts, scale="proportion")
    with pytest.raises(ValueError):
        ng.precision(counts, scale="sqrt")
