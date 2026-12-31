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

"""Count splitting (binomial thinning): a held-out check of the test, with no estimator.

Every count O is split into O1 ~ Binomial(O, 1/2) and O2 = O - O1. Under Poisson noise
the halves are independent given T. Run ``compare`` on O1 (half depth); then, for each
gene the test flags, check on O2 that

    Corr(P, h(O2)) > Corr(h(O1), h(O2)),

which holds if and only if Corr(P, g(T)) > Corr(h(O1), g(T)), with h the transform of
the scale (Vert, 2026, Section 4.6). Spot-level noise shared by the two halves, such as
capture efficiency, makes the check conservative.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from noisyground import gene_test
from noisyground import noise_models


def count_split(counts, rng=None, fraction: float = 0.5):
    """Splits counts by binomial thinning.

    Split the full matrix of all genes, so that the spot totals of each half can be
    computed.

    Args:
      counts: A dense array or scipy sparse matrix of raw counts.
      rng: A numpy Generator, or a seed for one.
      fraction: Expected fraction of each count assigned to the first half.

    Returns:
      A tuple (first_half, second_half), of the type of ``counts``, with first_half
      ~ Binomial(counts, fraction) and second_half = counts - first_half. For a
      sparse matrix the stored entries are thinned in storage order.
    """
    rng = np.random.default_rng(rng)
    if hasattr(counts, "tocsr") and hasattr(counts, "data"):
        first_half = counts.copy()
        first_half.data = rng.binomial(counts.data.astype(np.int64), fraction).astype(
            np.float64
        )
        second_half = counts.copy()
        second_half.data = counts.data - first_half.data
        return first_half, second_half
    counts = np.asarray(counts)
    first_half = rng.binomial(counts.astype(np.int64), fraction).astype(np.float64)
    return first_half, counts - first_half


def heldout_check(
    prediction: np.ndarray,
    first_half: np.ndarray,
    second_half: np.ndarray,
    first_totals: np.ndarray | None = None,
    second_totals: np.ndarray | None = None,
    scale: str = "proportion",
    gene_names: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Compares the prediction with the first half, on the second half, for every gene.

    Args:
      prediction: (spots x genes) prediction on the chosen scale.
      first_half: (spots x genes) counts of the first half.
      second_half: (spots x genes) counts of the second half.
      first_totals: Spot totals of the first half over all genes ("proportion" only).
      second_totals: Spot totals of the second half over all genes ("proportion" only).
      scale: "proportion", "log1p" or "counts".
      gene_names: Optional gene names, used as the index of the result.

    Returns:
      A DataFrame with one row per gene: corr_O1_O2, corr_P_O2 and win
      (corr_P_O2 > corr_O1_O2).
    """
    transformed_first = noise_models.transform(first_half, first_totals, scale)
    transformed_second = noise_models.transform(second_half, second_totals, scale)
    between_halves = gene_test.column_correlations(
        transformed_first, transformed_second
    )
    prediction_vs_second = gene_test.column_correlations(prediction, transformed_second)
    num_genes = between_halves.shape[0]
    index = pd.Index(gene_names if gene_names is not None else np.arange(num_genes))
    return pd.DataFrame(
        {
            "corr_O1_O2": between_halves,
            "corr_P_O2": prediction_vs_second,
            "win": prediction_vs_second > between_halves,
        },
        index=index.rename("gene"),
    )
