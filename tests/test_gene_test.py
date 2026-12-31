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

"""Tests of the per-gene comparison of prediction and measurement."""

import numpy as np
import pandas as pd
import pytest
from conftest import simulate

import noisyground as ng


def test_point_estimate_follows_the_theorem(rng):
    mean, variation = np.array([2.0, 5.0, 10.0]), np.array([0.8, 0.6, 0.5])
    rho_pt = np.array([0.3, 0.8, 0.95])
    _, counts, prediction, precision = simulate(3, 60000, mean, variation, rho_pt, rng)
    rho_po, _, d_hat = ng.point_estimates(counts, prediction, scale="counts")
    np.testing.assert_allclose(rho_po, rho_pt * precision, atol=0.015)
    np.testing.assert_allclose(d_hat, rho_pt * precision - precision**2, atol=0.02)


def test_compare_columns_and_rules(rng):
    _, counts, prediction, _ = simulate(20, 800, 3, 0.8, np.linspace(0.2, 1, 20), rng)
    names = [f"gene{i}" for i in range(20)]
    results = ng.compare(
        counts, prediction, scale="counts", num_resamples=100, gene_names=names
    )
    assert list(results.index[:2]) == ["gene0", "gene1"]
    assert results.attrs["scale"] == "counts"
    for column in [
        "mean_count",
        "rho_PO",
        "rho_OT",
        "rho_PT",
        "D_hat",
        "D_lower",
        "D_upper",
        "p_value",
        "q_value",
        "reject",
        "below_diagonal",
        "significant",
    ]:
        assert column in results
    assert (results.D_lower <= results.D_upper).all()
    expected = results.reject & (results.rho_PO <= results.rho_OT)
    assert (results.significant == expected).all()
    summary = ng.summarize(results)
    assert summary["num_genes"] == 20
    assert summary["num_significant"] == int(results.significant.sum())


def test_reproducible_and_seeded(rng):
    _, counts, prediction, _ = simulate(5, 300, 3, 0.8, 0.7, rng)
    first = ng.compare(counts, prediction, scale="log1p", num_resamples=60)
    second = ng.compare(counts, prediction, scale="log1p", num_resamples=60)
    other_seed = ng.compare(counts, prediction, scale="log1p", num_resamples=60, seed=7)
    pd.testing.assert_frame_equal(first, second)
    assert not np.allclose(first.D_lower, other_seed.D_lower)
    # Resamples come in blocks: the first ones do not depend on num_resamples.
    _, short = ng.compare(
        counts, prediction, scale="log1p", num_resamples=30, return_bootstrap=True
    )
    _, long = ng.compare(
        counts, prediction, scale="log1p", num_resamples=60, return_bootstrap=True
    )
    np.testing.assert_array_equal(short, long[:30])


def test_genes_are_independent_columns(rng):
    """A gene's bootstrap does not depend on which other genes are tested with it."""
    _, counts, prediction, _ = simulate(6, 400, 2, 1.0, 0.6, rng)
    totals = counts.sum(1) + 500
    columns = ["D_hat", "D_lower", "D_upper", "p_value"]
    full = ng.compare(counts, prediction, totals, "proportion", num_resamples=50)
    part = ng.compare(
        counts[:, 2:4], prediction[:, 2:4], totals, "proportion", num_resamples=50
    )
    np.testing.assert_allclose(full.iloc[2:4][columns].values, part[columns].values)


def test_null_size_at_the_papers_operating_point(rng):
    """At Corr(O, T) = 0.7 and D = 0 (Section 5), with 1,000 spots.

    The one-sided bootstrap test at level 0.05 rejects about 6% of the time in our
    runs: it is mildly liberal exactly at the boundary, more so when the measurement is
    very precise (see README).
    """
    mean = 5.0
    variation = np.sqrt(0.49 / (0.51 * mean))
    _, counts, prediction, _ = simulate(300, 1000, mean, variation, 0.7, rng)
    results = ng.compare(counts, prediction, scale="counts", num_resamples=200, seed=1)
    assert (results.p_value <= 0.05).mean() <= 0.10


@pytest.mark.parametrize("scale", ["counts", "log1p"])
def test_power_for_a_good_predictor(rng, scale):
    # D = 0.95 c - c^2 > 0.1 on the count scale.
    _, counts, prediction, _ = simulate(100, 1000, 4.0, 0.7, 0.95, rng)
    results = ng.compare(counts, prediction, scale=scale, num_resamples=200, seed=1)
    assert results.reject.mean() > 0.9 and results.significant.mean() > 0.8


def test_input_checks(rng):
    _, counts, prediction, _ = simulate(3, 50, 3, 0.8, 0.5, rng)
    with pytest.raises(ValueError):
        ng.compare(counts, prediction[:, :2], scale="counts", num_resamples=10)
    with pytest.raises(ValueError):
        ng.compare(counts, prediction, scale="proportion", num_resamples=10)
    with pytest.raises(ValueError):
        ng.compare(-counts - 1, prediction, scale="counts", num_resamples=10)
    constant = np.ones_like(prediction)
    results = ng.compare(counts, constant, scale="counts", num_resamples=10)
    assert (results.rho_PO == 0).all()
