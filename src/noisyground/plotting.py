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

"""The regime plot of a ``compare`` result, and a forest plot of pi1 estimates.

matplotlib is an optional dependency, imported only when a plot is drawn.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

GREY = "#c4c4c4"
FOCAL = "#0f7b6c"
EXCLUDED = "#555555"
AXIS_LABELS = {
    "proportion": (
        r"$\widehat{\mathrm{Corr}}(\tilde O,\tilde T)$",
        r"$\widehat{\mathrm{Corr}}(P,\tilde O)$",
    ),
    "log1p": (
        r"$\widehat{\mathrm{Corr}}(Y,g(T))$, $Y=\log(1+O)$",
        r"$\widehat{\mathrm{Corr}}(P,Y)$",
    ),
    "counts": (r"$\widehat{\mathrm{Corr}}(O,T)$", r"$\widehat{\mathrm{Corr}}(P,O)$"),
}


def _pyplot():
    """Imports matplotlib.pyplot, with a helpful message if it is missing."""
    try:
        import matplotlib.pyplot as plt  # pylint: disable=import-outside-toplevel
    except ImportError as error:  # pragma: no cover
        raise ImportError(
            "plotting needs matplotlib: pip install 'noisyground[plot]'"
        ) from error
    return plt


def regime_plot(
    results: pd.DataFrame,
    ax=None,
    scale: str | None = None,
    title: str | None = None,
    legend: bool = True,
    background_size: float = 3,
    significant_size: float = 5,
    ylim: tuple[float, float] | None = None,
):
    """Draws the measurement precision (x) against Corr(P, O) (y), one point per gene.

    Above the parabola y = x^2 the prediction is more accurate than the measurement; the
    diagonal y = x is perfect prediction, and no gene can lie above it in the
    population. Significant genes (rejected, on or below the diagonal) are colored;
    rejected genes above the diagonal are drawn as open diamonds and excluded.

    Args:
      results: The DataFrame returned by ``compare`` (or any table with columns rho_OT,
        rho_PO, reject and below_diagonal).
      ax: Matplotlib axes to draw on; a new figure if None.
      scale: Scale of the axis labels; defaults to the one recorded by ``compare``.
      title: Optional title.
      legend: Whether to draw the legend.
      background_size: Marker size of the genes not rejected.
      significant_size: Marker size of the rejected genes.
      ylim: Vertical range; by default from -0.3 (lower if a gene lies below) to 1.02.

    Returns:
      The matplotlib axes.
    """
    plt = _pyplot()
    if ax is None:
        _, ax = plt.subplots(figsize=(3.5, 3.2))
    scale = scale or results.attrs.get("scale", "proportion")
    x_label, y_label = AXIS_LABELS.get(scale, AXIS_LABELS["counts"])
    significant = results[results.reject & results.below_diagonal]
    excluded = results[results.reject & ~results.below_diagonal]
    not_rejected = results[~results.reject]
    line = np.linspace(0, 1, 300)
    ax.plot(line, line, color="#888888", lw=0.9)
    ax.plot(line, line**2, color="black", lw=1.0, ls="--")
    ax.scatter(
        not_rejected.rho_OT,
        not_rejected.rho_PO,
        s=background_size,
        color=GREY,
        alpha=0.5,
        lw=0,
        rasterized=True,
    )
    ax.scatter(
        significant.rho_OT,
        significant.rho_PO,
        s=significant_size,
        color=FOCAL,
        alpha=0.8,
        lw=0,
        rasterized=True,
    )
    if len(excluded):
        ax.scatter(
            excluded.rho_OT,
            excluded.rho_PO,
            s=significant_size + 6,
            facecolor="none",
            edgecolor=EXCLUDED,
            lw=0.6,
            marker="D",
        )
    ax.set_xlim(-0.02, 1.02)
    if ylim is None:
        lowest = float(results.rho_PO.min()) - 0.02 if len(results) else -0.3
        ylim = (min(-0.3, lowest), 1.02)
    ax.set_ylim(*ylim)
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    if title:
        ax.set_title(title, loc="left")
    if legend:
        from matplotlib import lines  # pylint: disable=import-outside-toplevel

        percent = 100 * len(significant) / max(len(results), 1)
        handles = [
            lines.Line2D(
                [],
                [],
                ls="",
                marker="o",
                ms=4,
                color=FOCAL,
                label=f"prediction better ({len(significant):,}, {percent:.1f}%)",
            ),
            lines.Line2D(
                [],
                [],
                ls="",
                marker="o",
                ms=4,
                color=GREY,
                label=f"not rejected ({len(not_rejected):,})",
            ),
            lines.Line2D([], [], color="#888888", lw=0.9, label=r"$y=x$"),
            lines.Line2D([], [], color="black", lw=1.0, ls="--", label=r"$y=x^2$"),
        ]
        if len(excluded):
            handles.append(
                lines.Line2D(
                    [],
                    [],
                    ls="",
                    marker="D",
                    ms=4,
                    mfc="none",
                    mec=EXCLUDED,
                    label=f"above $y=x$, excluded ({len(excluded)})",
                )
            )
        ax.legend(
            handles=handles,
            loc="upper left",
            fontsize=7,
            frameon=False,
            handletextpad=0.2,
            borderaxespad=0.2,
        )
    return ax


def forest_plot(
    estimates: pd.DataFrame,
    ax=None,
    label_column: str = "setting",
    value_column: str = "pi1",
    lower_column: str = "pi1_lower",
    upper_column: str = "pi1_upper",
    extra_columns: Sequence[str] | None = None,
    percent: bool = True,
    color: str = FOCAL,
):
    """Draws a horizontal forest plot: one row per entry, point and 95% interval.

    Args:
      estimates: One row per setting, for example ``pi1`` results with a label column.
      ax: Matplotlib axes to draw on; a new figure if None.
      label_column: Column holding the row labels.
      value_column: Column of the point estimates.
      lower_column: Column of the lower bounds.
      upper_column: Column of the upper bounds.
      extra_columns: Further columns drawn as open markers (e.g. "pi1_above_0.02").
      percent: Whether to show fractions as percentages.
      color: Color of the markers.

    Returns:
      The matplotlib axes.
    """
    plt = _pyplot()
    table = estimates.reset_index(drop=True)
    if ax is None:
        _, ax = plt.subplots(figsize=(3.5, 0.35 * len(table) + 0.8))
    scale_factor = 100 if percent else 1
    rows = np.arange(len(table))[::-1]
    value, lower, upper = (
        table[column].to_numpy(float)
        for column in (value_column, lower_column, upper_column)
    )
    ax.errorbar(
        scale_factor * value,
        rows,
        xerr=np.vstack(
            [scale_factor * (value - lower), scale_factor * (upper - value)]
        ),
        fmt="o",
        ms=4,
        color=color,
        lw=1.4,
        capsize=0,
    )
    for column in extra_columns or ():
        ax.scatter(
            scale_factor * table[column].to_numpy(float),
            rows,
            s=16,
            facecolor="none",
            edgecolor=color,
            lw=0.8,
            zorder=3,
        )
    ax.set_yticks(rows)
    labels = table[label_column] if label_column in table else table.index.astype(str)
    ax.set_yticklabels(labels)
    ax.set_xlabel("estimated fraction with D > 0" + (" (%)" if percent else ""))
    ax.set_xlim(left=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    return ax
