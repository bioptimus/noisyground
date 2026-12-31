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

"""Prediction against measurement, gene by gene: D = Corr(P, O) - Corr(O, T)^2.

If the prediction error and the measurement error are independent given the truth T,
Corr(P, O) = Corr(P, T) Corr(O, T), so the prediction is more accurate than the
measurement (Corr(P, T) > Corr(O, T)) if and only if D > 0 (Vert, 2026, Theorem 1).
Column names of the results follow the paper's notation: P the prediction, O the
observation, T the truth.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from noisyground import multitest
from noisyground import noise_models


def column_correlations(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Correlates each column of ``first`` with the same column of ``second``.

    Args:
      first: A (spots x genes) array.
      second: A (spots x genes) array.

    Returns:
      One correlation per column; 0 where either column is constant.
    """
    first = np.asarray(first, dtype=np.float64)
    second = np.asarray(second, dtype=np.float64)
    first = first - first.mean(0)
    second = second - second.mean(0)
    first_norm, second_norm = (first * first).sum(0), (second * second).sum(0)
    defined = (first_norm > 0) & (second_norm > 0)
    correlation = np.zeros(first.shape[1])
    correlation[defined] = (first[:, defined] * second[:, defined]).sum(0) / np.sqrt(
        first_norm[defined] * second_norm[defined]
    )
    return np.nan_to_num(correlation)


def _validate(
    counts: np.ndarray,
    prediction: np.ndarray,
    totals: np.ndarray | None,
    scale: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Checks the inputs and returns them as float arrays."""
    if scale not in noise_models.SCALES:
        raise ValueError(f"scale must be one of {noise_models.SCALES}, got {scale!r}")
    counts = np.asarray(counts, dtype=np.float64)
    prediction = np.asarray(prediction, dtype=np.float64)
    if counts.ndim == 1:
        counts, prediction = counts[:, None], prediction[:, None]
    if counts.ndim != 2 or prediction.shape != counts.shape:
        raise ValueError(
            "counts and prediction must have the same (spots x genes) shape, got "
            f"{counts.shape} and {prediction.shape}"
        )
    if np.isnan(counts).any() or np.isnan(prediction).any():
        raise ValueError("counts and prediction must not contain NaN")
    if (counts < 0).any():
        raise ValueError("counts must hold raw (non-negative) counts")
    if scale == "proportion":
        if totals is None:
            raise ValueError(noise_models.MISSING_TOTALS_MESSAGE)
        totals = np.asarray(totals, dtype=np.float64)
        if totals.shape != (counts.shape[0],):
            raise ValueError("totals must have one entry per spot (row of counts)")
        if (totals <= 0).any():
            raise ValueError(
                "every spot must have a positive total (filter empty spots)"
            )
    return counts, prediction, totals


def point_estimates(
    counts: np.ndarray,
    prediction: np.ndarray,
    totals: np.ndarray | None = None,
    scale: str = "proportion",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Computes Corr(P, O), Corr(O, T) and D for every gene, without bootstrap.

    Args:
      counts: (spots x genes) raw counts of the genes to test.
      prediction: (spots x genes) predictions on the chosen scale.
      totals: (spots,) total count of each spot over all genes; needed for
        "proportion".
      scale: "proportion", "log1p" or "counts".

    Returns:
      A tuple (rho_po, rho_ot, d_hat) of per-gene arrays.
    """
    counts, prediction, totals = _validate(counts, prediction, totals, scale)
    rho_po = column_correlations(
        noise_models.transform(counts, totals, scale), prediction
    )
    rho_ot = noise_models.precision(counts, totals, scale)
    return rho_po, rho_ot, rho_po - rho_ot**2


def compare(
    counts: np.ndarray,
    prediction: np.ndarray,
    totals: np.ndarray | None = None,
    scale: str = "proportion",
    num_resamples: int = 1000,
    alpha: float = 0.05,
    seed: int | None = 20261111,
    block_size: int = 25,
    gene_names: Sequence[str] | None = None,
    return_bootstrap: bool = False,
) -> pd.DataFrame | tuple[pd.DataFrame, np.ndarray]:
    """Tests, gene by gene, whether the prediction beats the measurement.

    Args:
      counts: (spots x genes) raw counts of the genes to test.
      prediction: (spots x genes) predictions on the chosen scale.
      totals: (spots,) total count of each spot over all measured genes; needed for
        "proportion".
      scale: "proportion" (prediction against counts / totals), "log1p" (against
        log(1 + counts)) or "counts" (against counts).
      num_resamples: Number of pairs-bootstrap resamples of spots.
      alpha: False discovery rate of the Benjamini-Hochberg correction over genes.
      seed: Resamples are drawn in blocks of ``block_size``, block b from
        ``numpy.random.default_rng([seed, b])``; with the defaults this reproduces the
        paper's intervals exactly. None draws fresh entropy.
      block_size: Number of resamples per block.
      gene_names: Optional gene names, used as the index of the result.
      return_bootstrap: Whether to also return the bootstrap values of D.

    Returns:
      A DataFrame with one row per gene: mean_count, rho_PO, rho_OT, rho_PT
      (rho_PO / rho_OT clipped to [-1, 1]; NaN where rho_OT = 0), D_hat, D_lower and
      D_upper (95% percentile interval), p_value (fraction of resamples with D <= 0),
      q_value, reject (q_value <= alpha), below_diagonal (rho_PO <= rho_OT, which
      the theorem requires) and significant (reject and below_diagonal). With
      ``return_bootstrap``, a tuple of that DataFrame and the (num_resamples x genes)
      bootstrap values of D.

    Raises:
      ValueError: If the inputs are inconsistent.
    """
    counts, prediction, totals = _validate(counts, prediction, totals, scale)
    num_spots, num_genes = counts.shape
    if num_spots < 3:
        raise ValueError("need at least 3 spots")
    rho_po, rho_ot, d_hat = point_estimates(counts, prediction, totals, scale)
    bootstrap = np.empty((num_resamples, num_genes))
    num_blocks = (num_resamples + block_size - 1) // block_size
    root_seed = (
        seed if seed is not None else int(np.random.SeedSequence().entropy % 2**63)
    )
    for block in range(num_blocks):
        rng = np.random.default_rng([root_seed, block])
        for offset in range(min(block_size, num_resamples - block * block_size)):
            index = rng.integers(0, num_spots, num_spots)
            resampled_counts = counts[index]
            resampled_totals = totals[index] if totals is not None else None
            resampled_rho_po = column_correlations(
                noise_models.transform(resampled_counts, resampled_totals, scale),
                prediction[index],
            )
            resampled_rho_ot = noise_models.precision(
                resampled_counts, resampled_totals, scale
            )
            bootstrap[block * block_size + offset] = (
                resampled_rho_po - resampled_rho_ot**2
            )
    p_values = (bootstrap <= 0).mean(0)
    reject, q_values = multitest.benjamini_hochberg(p_values, alpha)
    below_diagonal = rho_po <= rho_ot
    with np.errstate(divide="ignore", invalid="ignore"):
        rho_pt = np.where(rho_ot > 0, np.clip(rho_po / rho_ot, -1, 1), np.nan)
    index = pd.Index(gene_names if gene_names is not None else np.arange(num_genes))
    results = pd.DataFrame(
        {
            "mean_count": counts.mean(0),
            "rho_PO": rho_po,
            "rho_OT": rho_ot,
            "rho_PT": rho_pt,
            "D_hat": d_hat,
            "D_lower": np.quantile(bootstrap, 0.025, 0),
            "D_upper": np.quantile(bootstrap, 0.975, 0),
            "p_value": p_values,
            "q_value": q_values,
            "reject": reject,
            "below_diagonal": below_diagonal,
            "significant": reject & below_diagonal,
        },
        index=index.rename("gene"),
    )
    results.attrs.update(
        scale=scale,
        num_spots=int(num_spots),
        num_resamples=int(num_resamples),
        alpha=alpha,
        seed=root_seed,
    )
    return (results, bootstrap) if return_bootstrap else results


def _percent(mask: pd.Series) -> float:
    return float(100 * mask.mean()) if len(mask) else float("nan")


def summarize(results: pd.DataFrame) -> dict:
    """Summarizes a ``compare`` result in one line.

    Args:
      results: The DataFrame returned by ``compare``.

    Returns:
      A dict with the numbers of tested, rejected and significant genes, rejected genes
      above the diagonal, the percentage of genes with D_hat > 0, and the medians of
      rho_OT, rho_PO and D_hat.
    """
    return {
        "num_genes": int(len(results)),
        "num_spots": results.attrs.get("num_spots"),
        "scale": results.attrs.get("scale"),
        "num_reject": int(results.reject.sum()),
        "num_significant": int(results.significant.sum()),
        "percent_significant": _percent(results.significant),
        "num_reject_above_diagonal": int(
            (results.reject & ~results.below_diagonal).sum()
        ),
        "percent_above_parabola": _percent(results.D_hat > 0),
        "median_rho_OT": float(results.rho_OT.median()),
        "median_rho_PO": float(results.rho_PO.median()),
        "median_D": float(results.D_hat.median()),
    }
