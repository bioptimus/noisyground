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

"""Benjamini-Hochberg false discovery rate control (as statsmodels' "fdr_bh")."""

from __future__ import annotations

import numpy as np


def benjamini_hochberg(
    p_values: np.ndarray, alpha: float = 0.05
) -> tuple[np.ndarray, np.ndarray]:
    """Adjusts p-values by the Benjamini-Hochberg procedure.

    Args:
      p_values: One-dimensional p-values. NaN values are left out of the correction.
      alpha: False discovery rate level.

    Returns:
      A tuple (reject, q_values): the rejections q <= alpha and the adjusted p-values.
      NaN p-values get q = NaN and are not rejected.
    """
    p_values = np.asarray(p_values, dtype=float)
    q_values = np.full(p_values.shape, np.nan)
    is_defined = ~np.isnan(p_values)
    num_tests = int(is_defined.sum())
    if num_tests:
        defined = p_values[is_defined]
        order = np.argsort(defined, kind="mergesort")
        adjusted = defined[order] * num_tests / np.arange(1, num_tests + 1)
        adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
        in_input_order = np.empty(num_tests)
        in_input_order[order] = np.minimum(adjusted, 1.0)
        q_values[is_defined] = in_input_order
    reject = np.zeros(p_values.shape, dtype=bool)
    reject[is_defined] = q_values[is_defined] <= alpha
    return reject, q_values
