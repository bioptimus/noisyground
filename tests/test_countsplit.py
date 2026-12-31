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

"""Tests of count splitting and of the held-out check."""

import numpy as np
from conftest import simulate
from scipy import sparse

import noisyground as ng


def test_split_sums_and_halves(rng):
    counts = rng.poisson(5, (2000, 30)).astype(float)
    first, second = ng.count_split(counts, 0)
    np.testing.assert_array_equal(first + second, counts)
    assert abs(first.mean() / counts.mean() - 0.5) < 0.01
    sparse_first, sparse_second = ng.count_split(sparse.csr_matrix(counts), 0)
    np.testing.assert_array_equal((sparse_first + sparse_second).toarray(), counts)


def test_heldout_check_detects_a_better_predictor(rng):
    _, counts, prediction, _ = simulate(10, 3000, 2.0, 0.7, 1.0, rng)
    first, second = ng.count_split(counts, 1)
    assert ng.heldout_check(prediction, first, second, scale="log1p").win.all()
    _, counts, prediction, _ = simulate(10, 3000, 30.0, 1.0, 0.3, rng)
    first, second = ng.count_split(counts, 2)
    assert not ng.heldout_check(prediction, first, second, scale="log1p").win.any()
