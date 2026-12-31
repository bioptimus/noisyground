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

"""Which genes? Combines per-slide results of the same gene across slides."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from noisyground import deconvolution
from noisyground import multitest


def combine_slides(
    results: pd.DataFrame,
    gene_column: str = "gene",
    slide_column: str = "slide",
    min_slides: int = 5,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Tests D > 0 for each gene across slides.

    For each gene tested on at least ``min_slides`` slides: inverse-variance weighted
    mean of D_hat (standard errors read from the 95% intervals), one-sided z-test of
    D > 0, and Benjamini-Hochberg over genes (Vert, 2026, Section 6.4).

    Args:
      results: Long table with one row per (slide, gene): the ``compare`` results of
        several slides concatenated, with columns ``gene_column``, ``slide_column``,
        D_hat, D_lower, D_upper and, optionally, significant and gene_symbol.
      gene_column: Name of the gene column (or index).
      slide_column: Name of the slide column.
      min_slides: Minimum number of slides on which a gene is tested.
      alpha: False discovery rate over genes.

    Returns:
      A DataFrame indexed by gene, sorted by z (largest first), with num_slides,
      slides_positive (D_hat > 0), slides_significant, D_combined, standard_error, z,
      p_value, q_value and reject.
    """
    table = results.copy()
    if gene_column not in table.columns:
        table = table.reset_index()
    standard_errors = deconvolution.standard_error_from_interval(
        table.D_lower, table.D_upper
    )
    table["weight"] = 1 / standard_errors**2
    table["weighted_d"] = table.weight * table.D_hat
    table["positive"] = table.D_hat > 0
    if "significant" not in table.columns:
        table["significant"] = False
    aggregations = {
        "num_slides": (slide_column, "size"),
        "weight": ("weight", "sum"),
        "weighted_d": ("weighted_d", "sum"),
        "slides_positive": ("positive", "sum"),
        "slides_significant": ("significant", "sum"),
    }
    if "gene_symbol" in table.columns:
        aggregations = {"gene_symbol": ("gene_symbol", "first"), **aggregations}
    genes = table.groupby(gene_column).agg(**aggregations)
    genes = genes[genes.num_slides >= min_slides].copy()
    genes["D_combined"] = genes.weighted_d / genes.weight
    genes["standard_error"] = 1 / np.sqrt(genes.weight)
    genes["z"] = genes.D_combined / genes.standard_error
    genes["p_value"] = stats.norm.sf(genes.z)
    genes["reject"], genes["q_value"] = multitest.benjamini_hochberg(
        genes.p_value.values, alpha
    )
    genes = genes[[c for c in genes.columns if c != "reject"] + ["reject"]]
    return genes.drop(columns=["weight", "weighted_d"]).sort_values(
        "z", ascending=False
    )
