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

"""Shared fixtures and the simulation model of Section 5 of the paper."""

import numpy as np
import pytest


def simulate(num_genes, num_spots, mean, coefficient_of_variation, rho_pt, rng):
    """Simulates the model of Vert (2026), Section 5.

    T ~ Gamma(mean, coefficient of variation), O | T ~ Poisson(T), and
    P = rho_pt * standardized(T) + sqrt(1 - rho_pt^2) Z with Z standard normal.

    Args:
      num_genes: Number of genes.
      num_spots: Number of spots.
      mean: Mean of T, scalar or one value per gene.
      coefficient_of_variation: Coefficient of variation of T, scalar or per gene.
      rho_pt: Correlation of the prediction with the truth, scalar or per gene.
      rng: A numpy Generator.

    Returns:
      A tuple (truth, counts, prediction, precision): three (spots x genes) arrays and
      the true Corr(O, T) of each gene.
    """
    mean, coefficient_of_variation, rho_pt = (
        np.broadcast_to(np.asarray(value, float), (num_genes,))
        for value in (mean, coefficient_of_variation, rho_pt)
    )
    shape = 1 / coefficient_of_variation**2
    truth = rng.gamma(shape, mean / shape, (num_spots, num_genes))
    counts = rng.poisson(truth).astype(float)
    standardized = (truth - truth.mean(0)) / truth.std(0)
    noise = rng.standard_normal((num_spots, num_genes))
    prediction = rho_pt * standardized + np.sqrt(1 - rho_pt**2) * noise
    signal = (mean * coefficient_of_variation) ** 2
    return truth, counts, prediction, np.sqrt(signal / (signal + mean))


@pytest.fixture(name="rng")
def fixture_rng():
    return np.random.default_rng(12345)
