# CI Test Selection Guide

All CI tests share a common interface (`create_ci_test(name, data)`, or the class directly). Each test has one
name; where it runs is set by `device=` (`None`, `"cpu"`, `"cuda"`, `"auto"`, see [Device selection](#device-selection))
and its array library by `backend=` (`"auto"`: NumPy on the CPU, torch on a GPU; `"numpy"`; `"torch"`; CLI
`--ci-backend`). The backend can change a randomised test's p-value for a given seed (NumPy and torch draw
different random streams). The array-API tests (`parcorr`, `gcmi`, `kci`, `splitkci`, `rcot`, `dfcit`, `linsig`,
`cmiknn`, `cmiknn-mixed`) run on CUDA or CPU; `parcorr` and `gcmi` also run on Apple MPS when asked, and
`cmiknn` does not support MPS. `parcorr-hac`, `gcm`, `wgcm`, `pcm`, `raft`, `rift` and the causal-learn adapters
(`fisherz`, `chisq`, `gsquared`) are CPU-only. Run `causal-ts ci-test-info` for a terminal summary.

:::{note}
**Former names.** `parcorr-gpu`, `cmiknn-gpu` and `cmiknn-mixed-gpu` are now `parcorr`, `cmiknn` and
`cmiknn-mixed`; the old names still work as aliases (`list_ci_tests(aliases=True)` lists them), with a
`FutureWarning` (once per name and process). The classes lost their `GPU` suffix too (`ParCorrGPU` is now `ParCorr`, `KCIGPU` is `KCI`,
`RCOTGPU` is `RCoT`, `LinSigCIGPU` is `LinSig`, ...), and their modules the `_gpu` one
(`causalts.ci_tests.parcorr_gpu` is now `causalts.ci_tests.parcorr`); the old class names and module paths still
work, with a `FutureWarning`. The copies of tigramite's tests (`PartialCorr`, `CMIKNN` and their base `CondIndTest`) were removed: use
`ci_test="tigramite:parcorr"` / `"tigramite:cmiknn"` or tigramite's own classes, or `ParCorr` / `CMIknn`, whose
p-values agree on CPU up to rounding (`ParCorr` within about 1e-6 of `PartialCorr`, so only a p-value right at
`alpha` can change a decision). `CMIknn` takes `knn=` as an alias of `k=` and `workers=` (numba threads), so
`create_ci_test("cmiknn", data, knn=0.1, workers=1)` works as before.

The PCMCI wrappers (`run_pcmci`, `--algorithm pcmci`, ...) take the same names and run the causal-ts test
through an adapter. tigramite's own tests are `"tigramite:<name>"`, e.g. `"tigramite:parcorr"` or
`"tigramite:cmiknn"` (the default, with no `ci_test`, is the causal-ts `"parcorr"`); names only tigramite has (`"gpdc"`, `"robust_parcorr"`, ...) work without the
prefix.
:::

A useful first distinction is **what a test can detect**: `parcorr`/`parcorr-hac` (linear), `raft`, `rift` and `pcm`
test conditional-**mean** dependence only; `gcm` and `wgcm` test a residual moment; `rcot`, `kci`, `splitkci`, `dfcit`
and `cmiknn` test full conditional independence, so they also see a parent that changes only the variance of its child.

## Quick Pick

`inspect_df(df)` / `causal-ts inspect data.csv` measures linearity, discrete columns and variance-only dependence and
applies the first four cards automatically (see [Choosing a configuration](getting_started/index.md#choosing-a-configuration)).

::::{grid} 3
:gutter: 2

:::{grid-item-card} {fas}`bolt;1em;sd-text-warning` Linear data
:shadow: sm
:class-card: ct-quickpick

**`parcorr`**

Analytic p-value, near-instant at any T.

{bdg-success}`recommended`
:::

:::{grid-item-card} {fas}`wave-square;1em;sd-text-primary` Nonlinear mean effects
:shadow: sm
:class-card: ct-quickpick

**`raft`**

Random-feature F-test with a bootstrap null; a few ms per test. Conditional-mean dependence only.

{bdg-primary}`fast nonlinear`
:::

:::{grid-item-card} {fas}`chart-area;1em;sd-text-primary` Dependence through the variance
:shadow: sm
:class-card: ct-quickpick

**`rcot`**

Full conditional independence via random Fourier features: also detects parents that change only the noise scale. `kci` is slower and more robust.

{bdg-primary}`full CI`
:::

:::{grid-item-card} {fas}`table-cells;1em;sd-text-primary` Mixed discrete-continuous
:shadow: sm
:class-card: ct-quickpick

**`cmiknn-mixed`**

k-NN conditional mutual information with discrete columns kept discrete. CDNOTS also wraps any other test in `StratifiedCIT` when it detects discrete columns.

{bdg-secondary}`discrete-aware`
:::

:::{grid-item-card} {fas}`diagram-project;1em;sd-text-primary` Interacting conditioning variables
:shadow: sm
:class-card: ct-quickpick

**`rift`**

`raft` with an interaction- and wiggle-aware adjustment for Z; about 2× the cost of `raft`.

{bdg-secondary}`adaptive`
:::

:::{grid-item-card} {fas}`timeline;1em;sd-text-primary` Stochastic processes
:shadow: sm
:class-card: ct-quickpick

**`linsig`**

Signature-based CI on path space. Built for SDEs, diffusions, and increment/volatility-coupled processes.

{bdg-secondary}`path-space`
:::

::::

## All Tests Overview

| Test | Type | Speed | Best for |
|------|------|:-----:|----------|
| `parcorr` | Linear | {fas}`bolt;sd-text-warning` instant | Linear data, any T |
| `parcorr-hac` | Linear, HAC variance (CPU) | {fas}`bolt;sd-text-warning` instant | Linear data with autocorrelated or heteroskedastic residuals |
| `gcmi` | Monotone nonlinear | {fas}`forward;sd-text-success` fast | Mild nonlinearity, skewed data |
| `raft` | Random-feature F-test, additive | {fas}`forward;sd-text-success` fast | Additive nonlinear mean effects; cheap nonlinear counterpart of `parcorr` |
| `rift` | Random-feature F-test, interaction-adjusted | {fas}`forward;sd-text-success` fast | As `raft`, but also adjusts for interactions among, and wiggly effects of, conditioning variables |
| `rcot` | RFF, full CI | {fas}`forward;sd-text-success` fast | Nonlinear dependence including through the variance |
| `splitkci` | Kernel | {fas}`gauge;sd-text-primary` moderate | Nonlinear, large T |
| `linsig` | Signature (linear) | {fas}`gauge;sd-text-primary` moderate | SDEs / stochastic processes, fast |
| `dfcit` | Distribution-free | {fas}`gauge;sd-text-primary` moderate | High recall on nonlinear continuous data |
| `kci` | Kernel | {fas}`snail;sd-text-danger` slow | General nonlinear; uses all samples (no split bias) |
| `cmiknn` | k-NN | {fas}`snail;sd-text-danger` slow | Nonparametric baseline |
| `cmiknn-mixed` | k-NN, discrete-aware | {fas}`snail;sd-text-danger` slow | Mixed discrete-continuous columns |
| `gcm` | Residual score | {fas}`forward;sd-text-success` fast | Nonlinear via a regression you choose; analytic p-value |
| `wgcm` | Residual score | {fas}`gauge;sd-text-primary` moderate | Conditional covariance that changes sign across Z |
| `pcm` | Residual score | {fas}`gauge;sd-text-primary` moderate | Conditional-**mean** effects; no weight bank needed |
| `fisherz` | Linear (causal-learn) | {fas}`bolt;sd-text-warning` instant | Gaussian data; causal-learn's Fisher-z test |
| `chisq` / `gsquared` | Categorical (causal-learn) | {fas}`forward;sd-text-success` fast | All columns discrete |

## Test Details

:::{note}
The [CI Test Comparison notebook](examples/ci_test_comparison) benchmarks most of these tests across datasets, sample sizes and CDNOTS vs CDNOTS+. Its results are not stored, so run it to see them (a GPU is recommended).
:::

### `parcorr`
Linear partial correlation with analytic p-value (`ParCorr`).

**Strengths:**
- Near-instant: analytic p-value, no permutations or kernel evaluations
- Cost grows only mildly with T and the conditioning-set size

**Limitations:**
- Assumes linear relationships — misses nonlinear edges
- `check_linearity(df)` (`from causalts.utils import check_linearity`; or `causalts.inspect_df`) checks the assumption; no significant pair is absence of evidence, not proof of linearity

### `parcorr-hac`
Partial correlation with a HAC (autocorrelation-robust) variance: the residual product
`eX * eY` is tested for zero mean with a Bartlett long-run variance (Andrews AR(1)
bandwidth) and an `F(1, n - rank([1, Z]) - 1)` reference. Returns the same partial
correlation as `parcorr`.

**When to use:** linear dependence where the residuals are autocorrelated or
heteroskedastic, so `parcorr`'s t-test, which assumes independent rows, is
over-confident. On i.i.d. data its p-values are close to `parcorr`'s.

**Options:** `meat="restricted"` (default; variance of `eX * eY`) or `"unrestricted"`
(variance after removing the fitted `eX ~ eY` slope, X being the lower column index, which keeps power for strong
dependence); `bandwidth=` fixes the Bartlett bandwidth; tests with fewer than
`min_resid_df` (default 30) residual degrees of freedom fall back to the classic
partial-correlation t-test (warning once); with no residual degrees of freedom left
the p-value is NaN (the edge is kept).

**Limitations:**
- Linear dependence only, like `parcorr`
- CPU only and unbatched: slower than `parcorr` on large graphs
- Rows must be in time order; rows dropped for missing values, and rows split into strata by `StratifiedCIT` (which CDNOTS applies automatically when it finds discrete columns), are treated as consecutive. When residual autocorrelation is the concern, pass `discrete_cols=[]` or use a discrete-aware test

### `gcmi`
Gaussian Copula + Partial Correlation: rank-normalises variables then runs partial correlation.

**Strengths:**
- Fast analytic p-value (slower than `parcorr` due to rank-normalisation overhead)
- Handles mild nonlinearity and skewed marginals via rank normalisation

**Limitations:**
- Not a true MI estimator — only detects **monotone nonlinear** dependencies
- Misses non-monotone relationships (e.g. U-shaped, oscillatory)

### `kci`
Kernel CI test with RBF kernel and HBE p-value, using all T points.

**Strengths:**
- Uses all T points (no train/test split) — avoids split bias
- No assumption about functional form

**Limitations:**
- O(T³) — becomes prohibitively slow at large T
- Bandwidth selection via median heuristic can fail at very small T

### `splitkci`
Bias-controlled kernel CI: splits data into train/test halves, uses gamma p-value.

**Strengths:**
- Faster than `kci` at large T (its kernel matrices are built on half the rows)
- Bias-controlled: train/test split prevents distributional leakage

**Limitations:**
- Each test only sees n/2 samples — power drops at small T
- Noisy under near-collinear conditioning because the split amplifies instability

### `dfcit`
Distribution-free CI using empirical CDFs and permutation p-values with early stopping.

**Strengths:**
- Strong recall on nonlinear data, especially at small T where kernel tests lose power

**Limitations:**
- Assumes continuous columns: with discrete columns, CDNOTS wraps it in `StratifiedCIT` (or use `cmiknn-mixed`)
- Permutation-based — slower than analytic tests
- False positive rate can rise under near-collinear conditioning at large T
- Nadaraya-Watson smoothing over Z: calibrated for small conditioning sets (iid
  Gaussian, T=200: FPR 0.06 at |Z| = 1-2, 0.09 at |Z| = 3), but it over-rejects as
  |Z| grows at small T (0.28 at |Z| = 5; 0.67 when X and Y both depend on all five).
  A wide numeric `bandwidth` over-smooths and fails to remove Z (`bandwidth=1.0`: 0.94 at
  |Z| = 3 when X and Y depend on Z); `leave_one_out=False` restores the self-included
  estimator, which is worse still
- A numeric `bandwidth` far below Z's scale leaves rows with no kernel neighbour;
  they fall back to the marginal CDF and ignore Z, so confounded pairs get rejected.
  `DFCIT` warns once when more than 10% of a test's rows do. The warning does not
  cover rows left with one or two effective neighbours, so it stays silent for the
  automatic rule at large |Z|, where the test still over-rejects

### `rcot`
Randomized Conditional Correlation via Random Fourier Features.

**Strengths:**
- Fast: the number of Fourier features is bounded, so runtime grows only linearly with T
- Full conditional independence: also detects dependence through the conditional variance
- Sizes its X/Y Fourier features to the sample, `min(25, floor(sqrt(T)))`, so short series do not pay for features they cannot estimate
- Deterministic by default (`seed=42`); `n_avg>1` averages independent RFF draws via harmonic mean (Wilson 2019) at T ≤ 300

**Limitations:**
- RFF approximation quality depends on bandwidth; can be inconsistent on strongly nonlinear data
- Performance degrades at very large conditioning sets

### `cmiknn`
k-NN conditional mutual information (Frenzel-Pompe estimator, nearest-neighbour shuffle null; `CMIknn`).
Nonparametric, no bandwidth selection. On CPU with the NumPy backend the neighbour counts run in a numba kernel
on `workers` threads (default `-1`: the numba thread budget, which honours `NUMBA_NUM_THREADS` and
`OMP_NUM_THREADS`; `1` or `None`: serial; `n`: up to `n` threads). The thread count does not change the
p-value; use `workers=1` inside process pools. `workers` is ignored on CUDA. `knn=` is an alias of `k=`.

**Strengths:**
- Fully nonparametric: no kernel bandwidth to tune
- Sensitive to a wide range of dependency structures

**Limitations:**
- O(T²) k-NN search — very slow at large T
- k-NN estimator can be biased in high-dimensional conditioning sets

### `linsig`
Linear-signature-kernel CI for path-valued data: a closed-form linear signature
kernel (Goursat PDE recursion) + the classic KCI conditioning framework (Zhang et
al. 2011) + a gamma/HBE null. Fast and dependency-free; its kernel is always linear,
independent of whether the optional `sigkernel` library is installed.

**Strengths:**
- Principled test for stochastic processes (SDEs, diffusions) — operates on path space
- Captures temporal structure that pointwise tests ignore
- No extra dependencies; deterministic kernel choice

**Limitations:**
- Not designed for standard tabular time-series observations — underperforms vs kernel tests on VAR data
- Liberal: its paths (overlapping `time_delay_dim`-row windows, or CDNOTS's row paths,
  which also slide one row at a time) overlap, but the gamma/HBE null treats them as
  independent. Measured without lag structure on distinct iid Gaussian columns (T=200):
  14% rejections at alpha 0.05 with no conditioning set, 10% with one variable. A
  lagged self-test with no lag structure registered (the tigramite adapter does not
  register one; CDNOTS does) bypasses the same-variable fallback: on white noise
  (T=400) `X(t-2)` vs `X(t)` rejected in 20 of 20 tests with `time_delay_dim=3`.
  `time_delay_dim=1` gave 7% and 3% on those iid rows, but it reduces LinSig to a plain
  RBF kernel test whose null still assumes independent rows, so it does not fix
  autocorrelated series
- Computational cost scales with path length
- Cannot adjust for a conditioning variable with constant increments, such as a linear
  trend or CDNOTS's time-index node C: the linear signature kernel does not see it, so a
  test conditioned only on it is the unconditional test and C-adjacency
  (nonstationarity) is not detected

### `gcm`
Generalised covariance measure (Shah & Peters 2020). Regresses X and Y on Z and
tests whether the residual product has non-zero mean.

**Strengths:**
- Very fast; one-dimensional score and an analytic p-value
- Nonlinearity is handled by the nuisance regression, which you choose and can inspect; the default
  (`regressors=("spline_select",)`, shared by `wgcm` and `pcm`) is an additive cubic-spline ridge that
  falls back to linear ridge when that fits better
- Long-run (HAC) variance by default, so serial correlation in the residual product is accounted for

**Limitations:**
- Validity rests on the regressions being accurate — this is an assumption, not a technicality
- Tests a residual moment, not full CI: an edge that changes only the conditional variance of Y is invisible
- Blind to conditional covariance that changes sign across Z — use `wgcm` for that

---

### `wgcm`
Weighted GCM (Scheidegger, Hörrmann & Bühlmann 2022). Multiplies the residual
product by a fixed bank of weights `w(Z)` before averaging, and takes the
calibrated maximum.

**Strengths:**
- Recovers alternatives where GCM cancels to zero because the conditional covariance flips sign
- The weight search is paid for by the multiplier bootstrap rather than ignored

**Limitations:**
- Still a residual-moment test; a wider bank never makes it omnibus
- A larger bank widens the joint null and costs power, which matters most at small T

---

### `pcm`
Projected covariance measure (Lundborg, Kim, Shah & Samworth 2024). Learns
`E[Y|X,Z]` on held-out blocks and tests the projected residual.

**Strengths:**
- Learns the direction of the alternative instead of guessing it, so no weight bank is needed
- Minimax-optimal for the conditional-mean problem (Lundborg et al. 2024)

**Limitations:**
- Tests conditional-**mean** independence only — reported as `inferential_target = "conditional_mean"`. It will not see variance-only or tail-only edges, by construction
- Graph-level consistency needs the extra assumption that edges act through the mean
- Not symmetric in X and Y: `ci(X, Y, Z)` projects `E[Y|X,Z]` and `ci(Y, X, Z)` projects `E[X|Y,Z]`, so the two
  orientations can give different p-values. Each orientation is cached separately, and `order_independent=True`
  does not change this (see *Order independence* under [Result Caching](#result-caching))

---

### `raft` and `rift`
Random-feature F-tests: one method with two ways of adjusting for Z. Each tested
variable is expanded on its own into its standardized value plus up to 8 random
Fourier features (up to 4 sine/cosine pairs at random frequencies; an RBF-kernel
approximation; `raft` uses fewer for the tested variables at small T, see below). `X ⫫ Y | Z` is tested by whether X's
features improve a least-squares fit of Y after adjusting for Z, and vice versa
(partial F statistic, one p-value per direction, or per retained response component
when X or Y is a vector; with the bootstrap null both combine them by the Cauchy combination, falling back
to Bonferroni over every direction when one is left untested). The p-value comes from
a dependent wild bootstrap of that statistic under the null (`variance="dwb"`,
default); `raft` also offers the F distribution (`variance="f"`).

- **`raft`** (Random-feature Additive F-Test, `adjust="additive"`): Z enters
  additively. By default (`z_ridge=True`) that is each conditioning variable's
  linear term, unpenalized, plus a ridge-penalized dictionary of random sine/cosine
  features per variable, the penalty chosen by generalized cross-validation for each
  response; with `z_ridge=False`, one random-feature block per conditioning variable
  fitted by least squares.
- **`rift`** (Random-feature Interaction-adjusted F-Test, `adjust="interaction"`):
  `raft`'s adjustment with more terms in its ridge-penalized dictionary: sines and
  cosines of each conditioning variable at frequencies 1, 2, ..., 8 on the
  standardized scale and, with two or more conditioning variables, cubic B-splines
  and their pairwise tensor products (with `z_ridge=False`, as before, these sit on
  top of `raft`'s unpenalized random-feature blocks). The penalty is chosen by generalized cross-validation
  for each response, so strong directions are kept almost unshrunk and weak ones
  shrink towards zero: the adjustment does not spend a degree of freedom per column,
  and with smooth data the extra terms contribute almost nothing. The bootstrap
  pushes its draws through the same ridge smoother.

`raft`'s defaults also make it robust to non-Gaussian noise and keep its power at
small T. It tests the Huber-clipped residual of each response given Z
(`robust="huber"`), so heavy tails and volatility bursts do not dominate the
statistic; it expands each tested variable into one sine/cosine pair per about 100
rows (between one and four; `n_rff_tested="auto"`) while the conditioning variables
keep all `n_rff` features; and it combines the directions actually tested by the
Cauchy combination (`combine="cauchy"`). In pre-release runs on freshly generated
graphs (CDNOTS, d=10, sparse, linear and spline mechanisms, T=50-800) these raised
`raft`'s F1 from 0.50-0.54 to 0.64-0.65 under heteroscedastic and ARCH noise and
from 0.62 to 0.73 under Student-t noise, about level with `rcot` overall (F1
within 0.01, SHD within 0.1) at about 1/60 of its run time; the remaining gap is
heteroscedastic and ARCH noise at T=200 (F1 about 0.05 lower). Type-I on known-CI
triples stayed at most 0.09 at alpha=0.05 (mean 0.05) in those runs. A larger
confirmation on separate graphs (d=5-30, T=50-800, alpha 0.05 and 0.01)
reproduced the gains (F1 +0.11 under heteroscedastic, ARCH and Student-t noise, +0.03
under Gaussian noise, SHD lower) with precision higher in every non-Gaussian
setting, but its known-CI grid found Type-I at alpha=0.05 above 0.10 in 12 of 288
settings (the earlier `raft`: 4), all at T=400 with spline mechanisms and Student-t or ARCH noise
(worst 0.21, against 0.14 for the earlier `raft`; mean 0.050 against 0.034): clipping
heavy-tailed noise makes `raft`'s additive misfit of a spline mechanism easier to
detect as T grows. The earlier `raft` is
`robust=False, n_rff_tested=8, combine="bonferroni"`. The Huber residual has one
cost: with skewed noise whose scale depends on the conditioning variables
non-additively (e.g. on `z1 * z2`), clipping shifts the residual's conditional mean
by an amount that is not additive in Z, and the test turns mildly liberal (rejection
at alpha=0.05 up to about 0.12 at T=300 and 0.17 at T=1000 in those runs, against
0.06 with `robust=False`; `rcot` rejected 0.89-1.00 in the same settings). A
related failure appears when one conditioning variable drives a skewed noise's
scale extremely: with scale exp(z^2 / 2), which gives the noise infinite variance,
the additive adjustment cannot track the resulting steep shift, and clipping makes
it worse: rejection reached 0.41 at T=300 and 0.65 at T=1000 (`robust=False` 0.18
and 0.26, `rcot` at most 0.07). Use `robust=False` when skewed noise whose scale
depends on Z non-additively is likely, and prefer `rcot` when the scale depends on
Z extremely strongly. Do not rank-transform the
data first: with two or more conditioning variables the normal-score map makes an
additive conditional mean non-additive, and the test then rejects true
conditional independence (up to about half the time at T=1000 in those runs).

Three further defaults followed (the settings above, without them, are
`z_ridge=False, hc2=False, linear_channel=False`, with the same results and cache
keys as before). A fixed feature basis for Z underfits smooth effects of Z once T
is large, and the misfit reads as dependence: this caused the T=400 failures above.
`z_ridge=True` replaces it by the penalized dictionary, which grows with the data
and costs few degrees of freedom at small T. `hc2=True` rescales the bootstrap
residuals by their leverage under that adjustment. `linear_channel=512` also tests
each direction with only the tested variables' linear terms, at up to 512 usable
rows, and Cauchy-combines the two p-values: a nearly linear dependence is then
tested on one degree of freedom per variable, which recovers power at small T. The
settings, including the 512-row cutoff, were chosen on graphs and known-CI
generators separate from the confirmation. In the confirmation (CDNOTS, d=5-30,
T=50-800, four noise regimes) F1 rose from 0.62 to 0.68 at alpha=0.05 and from
0.55 to 0.61 at alpha=0.01, and SHD fell from 23.2 to 22.3 and from 25.4 to 23.1; the gain is concentrated at T <= 400
(T=50: 0.10 to 0.21; at T=300 0.80, against 0.79 for `rcot`), and overall
`raft` now edges `rcot` at alpha=0.05 (0.679 against 0.670; `rcot` stays ahead at
alpha=0.01, 0.62 against 0.61, from T >= 600). Mean Type-I on known-CI triples stayed
about the same (about 0.049 against 0.050) but no setting exceeded 0.10 (the T=400
spline settings with heavy-tailed or ARCH noise from 0.13 to about 0.06); under strong autocorrelation
(phi=0.9) all tests stay liberal, `raft` about 0.19-0.21 as before. The costs:
precision up to 0.04 lower at T=300-400 at alpha=0.05 (negligible at alpha=0.01),
and about 1.3-1.5 times the run time per graph.

`rift` now shares all of `raft`'s defaults (Huber residual, tested-side feature
count, Cauchy combination, `z_ridge`, `hc2`, `linear_channel=512`); its earlier
defaults are `robust=False, n_rff_tested=8, combine="bonferroni", z_ridge=False,
hc2=False, linear_channel=False`, with the same results and cache keys as before.
On tuning graphs (CDNOTS, d=10, linear and spline mechanisms, sparse and dense, with
and without interaction terms, T=100-800; no separate confirmation yet) this raised
`rift`'s F1 from 0.60 to 0.73 at alpha=0.05 and from 0.51 to 0.65 at alpha=0.01,
SHD from 18.5 to 14.6, level with the new `raft`, at about twice `raft`'s run time
per graph. On interaction-null triples its calibration stayed where it was:
rejection at alpha=0.05 with shared smooth interactions 0.07-0.08 at T=100-400
(earlier 0.06-0.10; `raft` 0.96-1.00), shared rough interactions 0.17-0.20 (earlier
0.16-0.21), with power at T=100 up from 0.58 to 0.67. In those discovery benchmarks
the new `rift` was no better than the new `raft`, even on graphs with interaction
terms: its value is calibration when X and Y share interactions of conditioning
variables.

**Strengths:**
- Cheap: a single cold `raft` call costs about 2-10 ms from T=250 to T=1000 with
  3-6 conditioning variables (1-5 ms with `z_ridge=False`); within a discovery run
  most of the conditioning-set work is cached and reused. `rift` costs about
  6-28 ms per cold call there (4.7-21 ms with its earlier defaults, measured on
  the same machine; the earlier 3-15 ms figure came from another), and is
  several times cheaper than `kci` at T=1000. Cost grows
  about linearly in T
- Both hold their level under heteroscedastic, heavy-tailed and serially correlated
  errors on known-CI triples with additive mechanisms (rejection at alpha=0.05: at
  most about 0.06 across 108 null settings in pre-release runs, at alpha=0.001 at
  most 0.004; the bootstrap multipliers and features are fixed per seed, so a
  single run's per-setting rates move by about 0.02 with `rff_seed`)
- `rift` also holds its level when X and Y depend on a wiggly function of a
  conditioning variable, which defeats fixed-basis tests: for X = sin(4Z) + e,
  Y = tanh(2 sin(4Z)) + e (T=500, i.i.d.) rejection at alpha=0.05 was about 0.05
  (0.07-0.09 with its earlier defaults),
  against about 0.95 for `rcot` and for `raft` with `z_ridge=False` (`raft`'s
  default about 0.37), 0.41 for `kci` and 0.16 for `gcm`, with
  no loss of power at T=50-200 in pre-release runs
- `rift` holds its level far better when X and Y depend on smooth interactions of
  conditioning variables (figures in this item are for its earlier defaults; see
  above for the current ones), where `raft` (and other additive-nuisance tests) reject true
  conditional independence almost always: on autocorrelated triples with pure
  smooth interaction terms (gated and tanh products) its mean rejection at
  alpha=0.05 was about 0.04 at T=100 and 0.07 at T=400, against 0.46 and 0.77 for
  `raft`, with the same power as `raft` at T=400

**Limitations:**
- `raft`'s model of Z is **additive and smooth**. When X and Y both depend on an
  interaction of conditioning variables (e.g. on `z1 * z2`), it rejects true
  conditional independence almost always, and on non-additive systems its false
  positives grow with T. Wiggly marginal effects are only partly absorbed: for a
  shared `sin(4z)` rejection was about 0.37 at T=500 (0.98 with `z_ridge=False`),
  for `sin(6.5z)` essentially always. Use `rift` there
- `rift` absorbs smooth interactions well, but rough interactions (products of
  wiggly functions shared by X and Y) remain partly unexplained: on autocorrelated
  triples with shared spline products its mean rejection at alpha=0.05 was about
  0.09 at T=100 and 0.12 at T=400 (worst settings 0.21-0.25; `raft` 0.38-0.59), and
  in the hardest stress settings 0.19-0.23 (about 0.03 at alpha=0.001). The
  frequency terms cause part of this: with `freqs=()` the hardest settings drop to
  about 0.12, but the sin(4Z) case above returns to about 0.95. For shared effects
  sin(fz) with f from 2.5 to 7.5 its rejection at alpha=0.05 was 0.05-0.07 up to
  f=6.5 and 0.14 at f=7.5 (T=500; earlier defaults 0.03-0.11); effects beyond
  frequency 8 are only partly absorbed. With many conditioning
  variables the pairwise dictionary is compressed by a random sketch
- With its earlier defaults, `rift`'s extra adjustment cost recall on strongly
  coupled systems (not yet re-measured with the current ones): on Lorenz-96
  (d=20, T=500, PCMCI+, 3 seeds) its F1 was 0.80 (recall 0.68, SHD 26.7) against
  0.89 for `raft` (recall 0.81, SHD 15.3); on spline and Lorenz-96-map systems the
  two were within 0.01 F1
- Both test conditional-**mean** dependence (`inferential_target =
  "conditional_mean"`); variance-only edges, and interactions of X with Z that have
  no main effect, are outside their target
- `raft`'s `variance="f"` is about twice as fast but badly liberal when the error
  scale depends on Z
- The test needs about 10 residual degrees of freedom beyond the adjustment for Z.
  With `z_ridge` (default) each conditioning variable adds one unpenalized column
  and the penalized dictionary costs only its effective degrees of freedom, so it
  saturates late (from about |Z| = 37 at T=100, beyond 57 at T=200); with
  `z_ridge=False` each adds `n_rff + 1` columns (9 by default) and it saturates
  from about |Z| = 10 at T=100 and |Z| = 21 at T=200. The exact cutoff depends on
  the data. When every regression direction is
  skipped it returns p = 1, which a constraint-based search reads as independence;
  when only some are, the p-value comes from the remaining ones. Each case raises a
  `RuntimeWarning` once per test object; such tests are counted in `n_saturated`
  and not cached. Lower `n_rff` for such runs (with `z_ridge=False`)
- The bootstrap keeps a T x `n_boot` multiplier matrix (about 1.6 kB per row at the
  default `n_boot=199`, so about 16 MB at T=10,000, and about twice that while
  it is built; each test adds temporaries of the same size); lower `n_boot` for very
  long series

### `chisq` and `gsquared`

causal-learn's chi-squared and G-squared tests for categorical data. The p-value
comes from causal-learn. The statistic, used as the link strength, is the plug-in
conditional mutual information in nats,
`Î(X;Y|Z) = (1/n) Σ_z Σ_{x,y: n_xyz > 0} n_xyz log(n_xyz n_z / (n_xz n_yz))`,
for both tests: for `gsquared` it equals `G² / (2n)`, and `chisq` returns the same
value rather than `χ² / (2n)`, which only approximates it near independence. The
two tests therefore differ in their p-value, never in their strength. `gcmi` also
reports nats, but estimates a Gaussian-copula CMI, so equal units do not mean equal
estimates or rankings.

Within each conditioning stratum, X and Y categories that do not occur are dropped.
A stratum left with fewer than two X or Y categories (a single-row stratum, say)
contributes 0 to the statistic and to the degrees of freedom; if every stratum
does, the result is `(1.0, 0.0)`. `n` counts every row, including those in such
strata.

No small-sample correction is applied. Under conditional independence, with a
fixed, finite category support and adequately populated tables, the first-order
upward bias is `df / (2n)`, where `df = Σ_z (r_z − 1)(c_z − 1)`. That is an
asymptotic approximation, not a finite-sample identity, and does not hold for
sparse strata, so strengths are not unbiased across conditioning sets of
different sizes.

## Key Tradeoffs

::::{grid} 2
:gutter: 2

:::{grid-item-card} {fas}`expand;1em;sd-text-warning` &nbsp; Large variable sets
:shadow: sm

Large d: kernel tests (`kci`, `splitkci`) slow down as conditioning sets grow.

**Use:** `parcorr`, `gcmi` or `raft` — they stay fast as conditioning sets grow.
:::

:::{grid-item-card} {fas}`feather;1em;sd-text-primary` &nbsp; Weak edges
:shadow: sm

Nonlinear tests may need substantially more data than linear tests to detect low-coefficient edges.

**Use:** `parcorr` at any T if `check_linearity` shows no nonlinearity.
:::

::::

## Backends and devices

The torch-based tests take two independent choices: `backend` picks the array library
(NumPy or torch), and `device` picks where torch runs (CPU or CUDA). PyTorch is
optional (`pip install "causalts[torch]"`); without it the tests run on NumPy.

### Backends

The torch-based tests (`ParCorr`, `GCMI`, `KCI`, `SplitKCI`, `RCoT`,
`DFCIT`, `LinSig`, `CMIknn`, `CMIknnMixed`) take
`backend="auto" | "torch" | "numpy"`. One implementation runs on either library:
`"auto"` uses NumPy on the CPU and torch on a GPU `device` (so a missing or broken torch is
reported there). On a machine with CUDA, a test that may still move there (`device="auto"`, or
`device=None` for a class with a row threshold: KCI, SplitKCI, CMIknn, CMIknnMixed, DFCIT)
starts on torch on the CPU so it can move, at any `T` since the rows are known only at the
first call; if it never moves it stays on torch. A seeded randomised test can therefore give
different p-values on a CPU-only and a CUDA machine; pass `backend` explicitly to match them. `ci.backend_name`
reports which one ran. The NumPy backend is CPU-only (`device` must be `None` or
`"cpu"`). Both backends eigendecompose float32 matrices in float32. Deterministic
statistics match torch to float rounding, except conditional KCI and LinSig,
which invert ill-conditioned float32 matrices: KCI agrees to about 1.5%
(median about 0.2%), LinSig to 0.03%, so a p-value near alpha can flip between
backends. GCMI breaks rank ties with a tiny jitter that both backends draw from
NumPy's generator, so for the same seed it agrees on tied data (discrete or rounded
columns) too, except in float32 (MPS) or above about 1e6, where the jitter is rounded
away. Tests that draw random numbers (permutations, bootstraps, random
Fourier features, sample splits) use NumPy's generator on the NumPy backend, so their
p-values differ from torch's for the same seed while keeping the same calibration. Cached results (`cache_dir`) are kept
apart per backend.

On the CPU, NumPy is about as fast as torch or faster for most tests. Measured on
Apple silicon (M4 Pro) at T = 250-2000 with 0 or 3 conditioning variables, on one
thread: from T = 1000, LinSig is 3-7x faster on NumPy, conditional KCI 2-2.6x and
conditional SplitKCI 1.3-1.4x; at every T, RCoT is 1.2-1.7x faster and DFCIT
1.3-2.5x; ParCorr, GCMI and unconditional KCI and SplitKCI are within about 20%.
CMIknn, and CMIknnMixed on continuous data, take the same time on both, since torch on
the CPU runs the same numba kernel; with a discrete conditioning variable CMIknnMixed
computes its distances row by row with numba on NumPy but as full distance matrices
on torch, and is 1.4-3x faster on NumPy. With all cores, torch's
elementwise work runs in parallel and NumPy's does not, so unconditional SplitKCI is
1.3-1.8x faster on torch from T = 1000 and conditional DFCIT about 1.15x; the other
tests stay within about 10% or faster on NumPy. The
example notebook `ci_backends.ipynb` shows how to choose, pin and record the backend,
and compares the two on your machine.
The NumPy backend's numba loops (CMIknn, DFCIT, KCI, SplitKCI) run in parallel, one
call at a time per process, on at most the threads allowed by `NUMBA_NUM_THREADS`,
`OMP_NUM_THREADS`, threadpoolctl limits and `torch.get_num_threads()`. Set
`CAUSALTS_NUMBA_PARALLEL=0` to run them serially. On a CUDA GPU torch is far faster.

On CUDA, float32 symmetric eigensolves of order 220-512 (KCI, SplitKCI, LinSig)
are padded to order 513 so cuSOLVER takes its faster, more accurate
path. Set `CAUSALTS_EIGH_PAD=0`, or call
`causalts.ci_tests.set_eigh_padding(False)`, to use torch's plain `eigh`
(`set_eigh_padding(None)` returns to the environment variable).

### Device selection

On the torch backend, `device` picks CPU or CUDA. CUDA is not always faster: at
small T, kernel launch overhead can make the CPU quicker than the GPU. The
default (`None`) therefore uses CUDA, when available, only from the number of
rows where it was faster in CDNOTS benchmarks on an NVIDIA L4 (8 CPU threads):

| Test | `device=None` on a CUDA machine |
|---|---|
| `dfcit` | CUDA |
| `kci`, `splitkci` | CUDA from T = 500 |
| `cmiknn`, `cmiknn-mixed` | CUDA from T = 750 |
| `parcorr`, `gcmi`, `linsig`, `rcot` | CPU |

The test starts on CPU and its first call moves it to CUDA once the data has
enough rows, so a test built on a placeholder and given its data later (as
discovery does) still decides on the real T. `ci.device_probe` records the
choice, e.g. `{"chose": "cuda", "reason": "T>=500", "T": 998}`. Without CUDA
every test runs on CPU (never on Apple MPS). The crossover depends on the GPU,
the CPU and the conditioning sets, so for another machine pass `device`
explicitly or use `device="auto"`.

`device="auto"` measures instead. The test starts on CPU. On its first call
(or first `batch_test`), it times a few CI calls on fresh CPU and CUDA copies of
itself, on its own data and with its own `backend`, at conditioning-set sizes 0,
3 and 6 where the data has enough columns, discarding one warmup call per device
and size. It moves to CUDA when CUDA's median time is lower. The choice is made once per instance. `ci.device` is the
device in use, and `ci.device_probe` holds the timings and the reason. The probe
stops starting new calls after about 5 seconds, but it always runs at least one
call per device, so for a slow test (e.g. CMIknn at a few thousand rows) it costs
about one CPU call plus one CUDA call. If the budget runs out before any timed
call, the choice uses those first calls. If CUDA fails calls that CPU runs (e.g.
out of memory), the test stays on CPU. Without CUDA, or on the NumPy backend
(`backend="numpy"`, or `backend="auto"` without a usable torch), `device="auto"` is simply CPU,
with no probe (`ci.device_probe["reason"]` is `"no_cuda"`, `"numpy_backend"`, or `"torch_import_error"` when an installed torch fails to import, which also warns once).
Below 200 rows it runs on CPU without probing, and probes later if it is given
more rows (e.g. after `StratifiedCIT` has tested a small stratum). Copies of a
test made before its first call, such as `MIPooledCIT`'s copy per imputation,
share one probe and one device. The CPU timings use the current torch thread
settings.

```python
from causalts.ci_tests import KCI

ci_test = KCI(df.values, device="auto")
ci_test(0, 1, [2])
ci_test.device, ci_test.device_probe["chose"]
```

**Process pools.** Workers that each probe while sharing one GPU measure
contention, not speed. Probe once in the parent, under the workers' thread
settings, and give the workers the result as an explicit device:

```python
from causalts.ci_tests import probe_device

device = probe_device("kci", df.values)  # "cpu" or "cuda"
```

Build each worker's test with that `device` and an explicit `backend` (e.g.
`create_ci_test("kci", data, device=device, backend="torch")`), so no worker
chooses again. For `cmiknn` on CPU also pass `workers=1`, or each process's
numba kernel uses all cores. `device_record(ci)` gives a test's registry name,
backend and device for a result record.

The probe initialises CUDA in the parent, and CUDA cannot be re-initialised in
a forked child, so start the workers with `spawn` or `forkserver`, e.g.
`ProcessPoolExecutor(mp_context=multiprocessing.get_context("spawn"))`, not with
`fork` (the Linux default before Python 3.14).

**Reproducibility.** An explicit `device` behaves as before. Under
`"auto"`, every randomised test draws its random numbers (permutations, bootstrap
weights, random features) on CPU, so a seed gives the same draws whichever device
is chosen. P-values can still differ slightly between devices because floating-point
results differ. For example, `cmiknn` computes distances in float32 on CUDA
and float64 on CPU, and `parcorr` with `method="ols"` solves in float32 on a GPU
and float64 on CPU. To record which device produced a result, store
`causalts.ci_tests.device_record(ci_test)` with it.

## Result Caching

All CI tests support persistent result caching via `cache_dir`. This can dramatically speed up repeated runs on the same data (e.g. re-running with a different `alpha`, or resuming after a crash).

```python
from causalts.ci_tests import SplitKCI

ci_test = SplitKCI(df.values, device="cpu", cache_dir="/tmp/myrun_splitkci")

# Subsequent runs with the same data reuse cached p-values
ci_test2 = SplitKCI(df.values, device="cpu", cache_dir="/tmp/myrun_splitkci")
```

The cache key is derived from the data hash and test parameters. Caches are safe to share across runs on the same dataset. Delete the directory to invalidate.

### Order independence (`order_independent=True`)

The in-memory p-value cache is always on, and it treats `(X, Y, Z)` and `(Y, X, Z)`
(and any order within Z) as one test. For a test whose computation is not symmetric
in X and Y, the orientation queried first therefore decides the value for both; for
example the conditional `kci` and `linsig` statistics differ between the two
orientations. `cmiknn` (and `cmiknn-mixed`) also draw their permutation null
from one generator per instance, so a p-value depends on the tests run before it on
that instance. This is the default, kept so that p-values match earlier releases.

Pass `order_independent=True` to `KCI`, `LinSig`, `GCMI`, `CMIknn` or
`CMIknnMixed` to get one answer per test: each query is computed in one canonical
order, and `CMIknn` draws each test's randomness from `seed` and the test itself.
Other tests ignore the flag. It is part of the cache key, so entries computed with and
without it are kept apart.

`pcm` is the exception to the shared cache: its statistic projects `E[Y|X,Z]`, so it caches
`(X, Y, Z)` and `(Y, X, Z)` separately and each orientation keeps its own p-value, which can
differ. It ignores `order_independent`, so with or without the flag a `pcm` p-value depends on
which variable is passed as `X`.

```python
from causalts.ci_tests import KCI

ci_test = KCI(df.values, approx="hbe", order_independent=True)
```

## Custom CI Tests

The guide [Add your own CI test or algorithm](extending.md) covers a complete custom test (missing values, cache key, seeds), using it from the command line, and benchmarking it against the built-in tests. In short:

You can register your own CI test and use it with every discovery algorithm in Python. Subclass `CIT_Base`, implement `__call__`, and decorate with `@register_ci_test`:

```python
import numpy as np
from causalts.ci_tests import register_ci_test
from causalts.ci_tests.cit_test import CIT_Base


@register_ci_test("my_test")
class MyCITest(CIT_Base):
    """Minimal example of a custom CI test."""

    def __init__(self, data=None, **kwargs):
        kwargs.pop("device", None)  # absorb device if not needed
        super().__init__(data=data, method="my_test", **kwargs)

    def __call__(self, X, Y, condition_set=None):
        """Test X _|_ Y | condition_set.

        Parameters
        ----------
        X, Y : int
            Column indices of the two variables.
        condition_set : list of int or None
            Column indices of conditioning variables.

        Returns
        -------
        p_value : float
        test_statistic : float
        """
        if condition_set is None:
            condition_set = []

        x = self.data[:, X]
        y = self.data[:, Y]
        z = self.data[:, condition_set] if condition_set else None

        # --- your test logic here ---
        p_value, statistic = 0.5, 0.0
        return p_value, statistic
```

Once registered, the test is available by name in the same Python process (`create_ci_test`, `discover_df(ci_test="my_test")`). The `causal-ts` CLI runs in its own process with a fixed list of test names, so it does not see tests registered in your code.

```python
from causalts.ci_tests import create_ci_test, list_ci_tests
from causalts import run_cdnots

print(list_ci_tests())        # [..., "my_test", ...]
ci = create_ci_test("my_test", data)
p, stat = ci(0, 1, [2, 3])    # use directly

# Or pass to any algorithm
res = run_cdnots(df=df, indep_test=ci, num_lags=3)
```

See `causalts/ci_tests/causallearn_tests.py` for real-world examples wrapping causal-learn CI tests.
