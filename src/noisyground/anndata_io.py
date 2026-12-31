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

"""Optional AnnData convenience: counts, spot totals and gene names."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def counts_from_anndata(
    adata, genes: Sequence[str] | None = None, layer: str | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extracts raw counts, spot totals and gene names from an AnnData object.

    The totals are computed over all genes of ``adata``, before selecting ``genes``, as
    the proportion scale requires.

    Args:
      adata: An AnnData object holding raw counts.
      genes: Names (from ``adata.var_names``) of the genes to return; all if None.
      layer: Layer holding the raw counts; ``adata.X`` if None.

    Returns:
      A tuple (counts, totals, gene_names): (spots x genes) float counts, (spots,)
      totals and the gene names.

    Raises:
      KeyError: If a requested gene is not in ``adata.var_names``.
    """
    matrix = adata.layers[layer] if layer else adata.X
    totals = np.asarray(matrix.sum(1), dtype=np.float64).ravel()
    names = np.asarray(adata.var_names)
    if genes is not None:
        position = {name: column for column, name in enumerate(names)}
        missing = [gene for gene in genes if gene not in position]
        if missing:
            raise KeyError(f"genes not in adata.var_names: {missing[:5]}")
        columns = [position[gene] for gene in genes]
        matrix, names = matrix[:, columns], names[columns]
    counts = matrix.toarray() if hasattr(matrix, "toarray") else np.asarray(matrix)
    return counts.astype(np.float64), totals, names
