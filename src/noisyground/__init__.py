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

"""noisyground: is a predictor more accurate than the measurement it is compared with?

When a prediction P and a noisy measurement O of the same truth T have errors that are
independent given T, Corr(P, O) = Corr(P, T) Corr(O, T). The prediction is then more
accurate than the measurement (Corr(P, T) > Corr(O, T)) exactly when

    D = Corr(P, O) - Corr(O, T)^2 > 0,

and Corr(O, T), the precision of the measurement, can be estimated from the counts
alone under a noise model. See Vert, "Beyond the noisy ground truth" (bioRxiv, 2026).
"""

from noisyground.combine import combine_slides
from noisyground.countsplit import count_split
from noisyground.countsplit import heldout_check
from noisyground.deconvolution import DEFAULT_GRID
from noisyground.deconvolution import deconvolve
from noisyground.deconvolution import pi1
from noisyground.deconvolution import standard_error_from_interval
from noisyground.filters import filter_genes
from noisyground.filters import filter_spots
from noisyground.filters import spot_totals
from noisyground.gene_test import column_correlations
from noisyground.gene_test import compare
from noisyground.gene_test import point_estimates
from noisyground.gene_test import summarize
from noisyground.multitest import benjamini_hochberg
from noisyground.noise_models import SCALES
from noisyground.noise_models import poisson_log1p_variance
from noisyground.noise_models import precision
from noisyground.noise_models import precision_counts
from noisyground.noise_models import precision_log1p
from noisyground.noise_models import precision_proportion
from noisyground.noise_models import transform
from noisyground.plotting import forest_plot
from noisyground.plotting import regime_plot

__version__ = "0.1.0"

__all__ = [
    "DEFAULT_GRID",
    "SCALES",
    "benjamini_hochberg",
    "column_correlations",
    "combine_slides",
    "compare",
    "count_split",
    "deconvolve",
    "filter_genes",
    "filter_spots",
    "forest_plot",
    "heldout_check",
    "pi1",
    "point_estimates",
    "poisson_log1p_variance",
    "precision",
    "precision_counts",
    "precision_log1p",
    "precision_proportion",
    "regime_plot",
    "spot_totals",
    "standard_error_from_interval",
    "summarize",
    "transform",
]
