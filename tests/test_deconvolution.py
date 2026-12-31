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

"""Tests of the estimate of pi1, the fraction of genes with D > 0."""

import numpy as np
import pandas as pd
import pytest
from conftest import simulate

import noisyground as ng


def _few_wins(rng, num_genes, _):
    return rng.uniform(0.0, 0.75, num_genes)


def _some_wins(rng, num_genes, _):
    return rng.uniform(0.0, 1.0, num_genes)


def _many_wins(rng, num_genes, _):
    return rng.beta(4, 1.5, num_genes)


def _near_boundary(rng, num_genes, precision):
    return np.clip(
        (rng.normal(-0.03, 0.03, num_genes) + precision**2) / precision, 0, 1
    )


SCENARIOS = [_few_wins, _some_wins, _many_wins, _near_boundary]


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_pi1_recovers_the_true_fraction(scenario):
    """Section 4.5: the estimate is close to the true fraction of genes with D > 0."""
    rng = np.random.default_rng(SCENARIOS.index(scenario))
    num_genes = 300
    mean = np.exp(rng.uniform(np.log(0.5), np.log(5), num_genes))
    variation = rng.uniform(0.3, 1.5, num_genes)
    signal = (mean * variation) ** 2
    precision = np.sqrt(signal / (signal + mean))
    rho_pt = scenario(rng, num_genes, precision)
    _, counts, prediction, _ = simulate(num_genes, 1000, mean, variation, rho_pt, rng)
    results = ng.compare(counts, prediction, scale="counts", num_resamples=150, seed=3)
    expected = (rho_pt * precision - precision**2 > 0).mean()
    estimate = ng.pi1(
        results.D_hat.values,
        lower=results.D_lower.values,
        upper=results.D_upper.values,
        num_resamples=20,
    )
    assert abs(estimate.pi1 - expected) < 0.08
    assert estimate.pi1_lower <= estimate.pi1 <= estimate.pi1_upper


def test_deconvolution_recovers_a_two_point_mixture():
    rng = np.random.default_rng(0)
    true_d = np.where(rng.uniform(size=4000) < 0.3, 0.2, -0.3)
    standard_errors = np.full(4000, 0.02)
    observed = true_d + standard_errors * rng.standard_normal(4000)
    grid, weights = ng.deconvolve(observed, standard_errors)
    assert abs(weights[grid > 0].sum() - 0.3) < 0.02
    assert abs(weights.sum() - 1) < 1e-9


def test_groups_and_generator_seed():
    rng = np.random.default_rng(1)
    d_hat = rng.normal(-0.05, 0.1, 600)
    standard_errors = np.full(600, 0.05)
    groups = np.repeat([f"slide{i}" for i in range(6)], 100)
    with_generator = ng.pi1(
        d_hat,
        standard_errors,
        groups=groups,
        num_resamples=10,
        seed=np.random.default_rng(5),
    )
    with_seed = ng.pi1(d_hat, standard_errors, groups=groups, num_resamples=10, seed=5)
    pd.testing.assert_series_equal(with_generator, with_seed)
    assert with_seed.num_groups == 6 and "pi1_above_0.02" in with_seed
    with pytest.raises(ValueError):
        ng.pi1(d_hat)
