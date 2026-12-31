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

"""Tests of the Benjamini-Hochberg correction."""

import numpy as np
import pytest

import noisyground as ng


def test_small_example():
    p_values = np.array([0.01, 0.04, 0.03, 0.2, np.nan])
    reject, q_values = ng.benjamini_hochberg(p_values, 0.05)
    np.testing.assert_allclose(q_values[:4], [0.04, 0.16 / 3, 0.16 / 3, 0.2])
    assert reject.tolist() == [True, False, False, False, False]
    assert np.isnan(q_values[4])


def test_matches_statsmodels():
    multitest = pytest.importorskip("statsmodels.stats.multitest")
    p_values = np.random.default_rng(0).uniform(size=2000) ** 3
    reject, q_values = ng.benjamini_hochberg(p_values, 0.05)
    expected_reject, expected_q, _, _ = multitest.multipletests(
        p_values, alpha=0.05, method="fdr_bh"
    )
    np.testing.assert_allclose(q_values, expected_q, rtol=0, atol=1e-15)
    assert (reject == expected_reject).all()
