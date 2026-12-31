# noisyground

Spatial transcriptomics counts are noisy. A model that predicts expression from an H&E image, or any other
predictor, is usually scored by its correlation with these noisy counts, which caps the score well below 1
even for a perfect predictor and says nothing about whether the prediction is closer to the truth than the
measurement itself. `noisyground` answers that second question from the data you already have: counts,
the prediction, and nothing else. It estimates the fraction of genes for which the prediction beats the
experimental data, and names the genes on which it is significantly better.

> This is research code accompanying a paper. It is not an officially supported Bioptimus product, and it is
> not part of Bioptimus's commercial offering (models, `bioptimus-sdk`).

If the errors of the prediction `P` and of the measurement `O` are independent given the true expression `T`,

```
Corr(P, O) = Corr(P, T) · Corr(O, T)
```

so the prediction is more accurate than the measurement, `Corr(P, T) > Corr(O, T)`, exactly when

```
D = Corr(P, O) − Corr(O, T)²  >  0.
```

`Corr(P, O)` is observed. `Corr(O, T)`, the *precision of the measurement*, can be estimated from the counts
alone under a noise model. The package provides these estimators, a bootstrap test of `D > 0` for every gene,
an estimate of the fraction of genes on which the prediction wins, a gene-level combination across slides,
a held-out check by count splitting, and the regime plot.

It is model-agnostic: any prediction matrix works, whatever produced it.

## Install

```bash
pip install noisyground            # the estimators and tests
pip install "noisyground[plot]"    # or: the same, plus matplotlib for the plots
```

Run one of the two. To work on the code itself, install it from a clone of this repository with
`pip install -e ".[dev]"`, which adds pytest, black, isort and pylint.

Python ≥ 3.9; depends on numpy, scipy and pandas only.

## Ten-line example

```python
import noisyground as ng

# all_counts: (spots x all genes) raw counts; prediction: (spots x tested genes),
# predicting counts / totals; columns: indices of the tested genes
totals = ng.spot_totals(all_counts)            # spot totals over ALL measured genes
keep = ng.filter_spots(totals)                 # drop near-empty spots (< 0.1 x median)
counts = all_counts[keep][:, columns]          # raw counts of the genes to test
results = ng.compare(counts, prediction[keep], totals[keep], scale="proportion",
                     gene_names=names)

print(ng.summarize(results))                   # how many genes are significantly better
estimate = ng.pi1(results.D_hat, lower=results.D_lower, upper=results.D_upper)
ng.regime_plot(results)                        # on what fraction of genes it wins: estimate.pi1
```

A worked example on a public Visium slide, with a predictor that needs no model, is in
[`examples/tutorial.ipynb`](https://github.com/bioptimus/noisyground/blob/main/examples/tutorial.ipynb) (runs in about two minutes).

## The three scales

The two correlations must be computed **on the same scale**, and the prediction must target that scale
(fit a separate predictor per scale if needed).

| `scale=` | prediction compared with | precision estimator `Corr(O, T)` | noise model |
|---|---|---|---|
| `"proportion"` | `O / N` (per-spot proportion) | spotnorm: `√((s² − mean(t(1−t)/(N−1))) / s²)`, `t = O/N` | `O ~ Binomial(N, T/S)` |
| `"log1p"` | `log(1 + O)` | exact Poisson `Var(log(1+O) \| T)` averaged under a moment-fitted Gamma for `T` | `O ~ Poisson(T)` |
| `"counts"` | `O` | `√((s² − mean) / s²)` | `O ~ Poisson(T)` |

We recommend the proportion scale to judge gene-specific predictions: on the log-count scale the truth
includes each spot's overall capture (depth), which a predictor can partly predict from the image without
saying anything specific about the gene.

## What `compare` returns

One row per gene:

| column | meaning |
|---|---|
| `rho_PO` | Pearson correlation of the prediction with the observation on the chosen scale |
| `rho_OT` | estimated precision of the measurement, `Corr(O, T)` (0 when no signal is detectable) |
| `rho_PT` | implied accuracy of the prediction, `rho_PO / rho_OT`, clipped to [−1, 1] |
| `D_hat`, `D_lower`, `D_upper` | `D` and its 95% pairs-bootstrap percentile interval (resampling spots) |
| `p_value` | one-sided bootstrap p-value, the fraction of resamples with `D* ≤ 0` |
| `q_value`, `reject` | Benjamini–Hochberg over the genes tested, at `alpha` |
| `below_diagonal` | `rho_PO ≤ rho_OT`, which the theorem requires of every gene |
| `significant` | `reject` and `below_diagonal`: the prediction is significantly more accurate |

A gene far above the diagonal `y = x` signals a violated assumption (for instance, leakage between the
predictor and the noise of the measurement) or a biased precision estimate; it is never counted as a win.

## How many genes, and which ones

* **Which genes, on one slide:** `res.significant` (FDR-controlled). This list is short when gains are small:
  a gene with a small positive `D` is rarely detected with a few thousand spots.
* **How many genes:** `ng.pi1(...)` estimates the fraction `π₁` of tested genes with `D > 0` by empirical Bayes
  deconvolution of `D_hat` (nonparametric maximum likelihood on a grid of [−2, 1], fitted by EM), and also the
  fraction with `D > 0.02` (`pi1_above_0.02`). With several slides, pass `groups=` (the slide of each row) so that the interval
  resamples slides, which are the independent units. Neither the count of significant genes nor the fraction
  of positive `D_hat` estimates `π₁`.
* **Which genes, across slides:** `ng.combine_slides(table)` takes the concatenated per-slide results (columns
  `gene`, `slide`, `D_hat`, `D_lower`, `D_upper`) and tests each gene seen on at least 5 slides
  (inverse-variance weighted `D`, one-sided z-test, BH over genes).

## A held-out check: count splitting

```python
first, second = ng.count_split(all_counts, rng=0)      # O1 ~ Binomial(O, 1/2), O2 = O − O1
first_totals, second_totals = ng.spot_totals(first), ng.spot_totals(second)
half = ng.compare(first[:, columns], prediction, first_totals, "proportion")  # half depth
check = ng.heldout_check(prediction, first[:, columns], second[:, columns],
                         first_totals, second_totals, "proportion")
check.win[half.significant].mean()                     # flagged genes confirmed on the other half
```

`Corr(P, h(O2)) > Corr(h(O1), h(O2))` holds exactly when the prediction beats the half-depth measurement, and
uses no plug-in estimator. Spot-level noise shared by the two halves makes it conservative.

## Assumptions, and when not to use it

* **Independent errors given the truth.** The prediction must not have seen the noise of the counts it is
  compared with: train it on other slides, other patients, or other spots (spatial blocks), never on the same
  spots' counts. Neighboring Visium spots share tissue, so random within-slide folds leak.
* **The noise model.** Precision is estimated under Poisson (or binomial) sampling noise. Technical noise beyond
  it is counted as signal, which overstates the precision of the measurement and makes the test conservative.
* **Low precision.** On the proportion scale, precision estimates below about 0.15 are unreliable; the paper
  restricts `π₁` to pairs above that value.
* **Filter near-empty spots** (`filter_spots`), and test genes with a mean count of at least ~0.5 (`filter_genes`).
* **Size of the test at the boundary.** At `D = 0` exactly, the one-sided bootstrap test at level 0.05 rejects
  about 6% of the time in our simulations at precision 0.7 and 1,000 spots, and up to about 10% when the
  measurement is very precise (precision ≈ 0.8); it is accurate away from the boundary. Take this into account
  when reading single borderline genes; `π₁` does not depend on the test.
* **Sample size.** To detect `D = 0.1` takes a few hundred spots, `D = 0.05` about two thousand (paper, Section 4.7).

## Reproducibility

`compare` draws its bootstrap resamples in blocks of 25, block `b` from `numpy.random.default_rng([seed, b])`
(default `seed=20261111`); a gene's resamples do not depend on the other genes tested. With the defaults it
reproduces the intervals and p-values of the paper to the last digit. Tests: `pytest` (about 5 s).

## Citation

```bibtex
@article{vert2026beyond,
  author  = {Vert, Jean-Philippe},
  title   = {Beyond the noisy ground truth: when do in silico predictions outperform spatial transcriptomics observations?},
  journal = {bioRxiv},
  year    = {2026},
  doi     = {10.64898/2026.12.11.773232},
}
```

The code that reproduces the paper, built on this package, is in a separate repository
(`beyond-noisy-ground-truth`).

## License

Apache License 2.0; see [LICENSE](https://github.com/bioptimus/noisyground/blob/main/LICENSE). This is not an officially supported Bioptimus product.
