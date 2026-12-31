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

"""The spot and gene filters of the paper, as boolean masks."""

from __future__ import annotations

import numpy as np


def spot_totals(counts) -> np.ndarray:
    """Returns the total count of each spot (row sums).

    Compute it on the full matrix of all measured genes, before selecting genes: the
    proportion scale divides each count by this total.

    Args:
      counts: A (spots x genes) dense array or scipy sparse matrix of raw counts.

    Returns:
      The (spots,) totals, as float64.
    """
    return np.asarray(counts.sum(1), dtype=np.float64).ravel()


def filter_spots(totals: np.ndarray, min_fraction: float = 0.1) -> np.ndarray:
    """Keeps spots whose total is at least ``min_fraction`` x the median total.

    Near-empty spots, outside or at the edge of the tissue, make O / N very noisy.

    Args:
      totals: Total count of each spot.
      min_fraction: Minimum total, as a fraction of the median total.

    Returns:
      A boolean mask over spots.
    """
    totals = np.asarray(totals, dtype=float)
    return totals >= min_fraction * np.median(totals)


def filter_genes(counts, min_mean: float = 0.5) -> np.ndarray:
    """Keeps genes whose mean count over the (kept) spots is at least ``min_mean``.

    Args:
      counts: A (spots x genes) dense array or scipy sparse matrix of raw counts.
      min_mean: Minimum mean count per spot.

    Returns:
      A boolean mask over genes.
    """
    return np.asarray(counts.mean(0), dtype=float).ravel() >= min_mean
