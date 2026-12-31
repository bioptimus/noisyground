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

"""Tests of the gene-level combination across slides."""

import numpy as np
import pandas as pd

import noisyground as ng


def test_combine_slides():
    rows = []
    for slide in range(8):
        rows.append(dict(gene="win", slide=slide, D_hat=0.05, D_lower=0.0, D_upper=0.1))
        rows.append(
            dict(gene="lose", slide=slide, D_hat=-0.1, D_lower=-0.15, D_upper=-0.05)
        )
        if slide < 3:
            rows.append(
                dict(gene="rare", slide=slide, D_hat=0.3, D_lower=0.2, D_upper=0.4)
            )
    genes = ng.combine_slides(pd.DataFrame(rows))
    assert list(genes.index) == ["win", "lose"]
    assert genes.loc["win", "reject"] and not genes.loc["lose", "reject"]
    np.testing.assert_allclose(genes.loc["win", "D_combined"], 0.05)
    np.testing.assert_allclose(
        genes.loc["win", "standard_error"], 0.1 / 3.92 / np.sqrt(8)
    )
    assert genes.loc["win", "num_slides"] == 8
    assert genes.loc["win", "slides_positive"] == 8
