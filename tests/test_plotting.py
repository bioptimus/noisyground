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

"""Smoke test of the two plots."""

import numpy as np
import pandas as pd
import pytest
from conftest import simulate

import noisyground as ng


def test_plots_draw(rng, tmp_path):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    from matplotlib import pyplot  # pylint: disable=import-outside-toplevel

    rho_pt = np.linspace(0.1, 1, 40)
    _, counts, prediction, _ = simulate(40, 400, 3, 0.8, rho_pt, rng)
    results = ng.compare(counts, prediction, scale="counts", num_resamples=50)
    regime_axes = ng.regime_plot(results, title="test")
    estimate = ng.pi1(
        results.D_hat.values,
        lower=results.D_lower.values,
        upper=results.D_upper.values,
        num_resamples=5,
    )
    estimates = pd.DataFrame([dict(setting="test", **estimate)])
    forest_axes = ng.forest_plot(estimates, extra_columns=["pi1_above_0.02"])
    regime_axes.figure.savefig(tmp_path / "regime.png")
    forest_axes.figure.savefig(tmp_path / "forest.png")
    pyplot.close("all")
