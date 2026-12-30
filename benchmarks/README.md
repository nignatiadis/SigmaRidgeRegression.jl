# Group ridge simulations on Midway3

Run from `benchmarks/` on the `benchmarks/midway3` branch with Julia 1.10
on your path. Run setup on a login node even if you ran the earlier
pilot. It now installs EM-banded.

```sh
module load R/4.5.1 python/3.11.9 uv
export UV_LINK_MODE=copy
./setup.sh
.venv/bin/python -m unittest test_designs
sbatch --array=0 --time=01:00:00 midway3.sbatch --smoke
```

Setup creates or updates the Python 3.12 environment in `.venv/`, installs
the Julia dependencies and checks for multiridge 1.11 and adelie 1.0.10.
It installs missing R packages in `.Rlibrary/`. The batch script loads
the R and Python modules. It runs the fits on a single CPU.

The smoke test fits one draw of each of the six experiments. It divides
the dimensions by five except for the paired designs. Check the log in
`logs/sigmaridge_<job>_0.out` and the six `task-*.csv` files under
`results/check/`. Each file has ten rows including Bayes. The joint ML
entry for the zero-row check should read `unbounded`.

For a resource check, run one of the largest settings (3,200 rows, 32
groups) and check the time and peak memory. This is the first draw of
the full experiment. Subsequent jobs reuse it.

```sh
job=$(sbatch --parsable --array=0 midway3.sbatch zeros 29)
sacct -j "$job" --format=JobID,State,Elapsed,MaxRSS,ExitCode
```

Once the check finishes, submit the full run.

```sh
sbatch midway3.sbatch
```

There are **400 replications of each of 72 settings**. The array has 800
tasks without a concurrency cap. Task 2r runs the independent designs for
replication r and task 2r+1 runs the AR designs. The paired settings are
split evenly between them. Each task runs 36 settings and requests 16 GiB
and 36 hours on `caslake` under `pi-ignat`.

Each setting writes a results file and a path file in
`results/paper/<experiment>/`. The file number is the replication times
the number of settings in that experiment plus the zero-based setting
index in [designs.py](designs.py). Rerun an interrupted task with e.g.
`sbatch --array=17 midway3.sbatch`. It skips completed settings. Wait for
the first job to finish before resubmitting the same task.

## Experiments

| Directory | Settings | Training sample |
|---|---:|---|
| `main` | 30 | n = 400, 800 or 1,600, p = 800, two designs, five groupings |
| `zeros` | 30 | Same sample with n additional copies of (0, 0) |
| `paired` | 6 | n = 240, p = 180, six signal allocations |
| `wide` | 2 | n = 240, p = 480, two covariance structures |
| `random` | 2 | 1,600 rows, each zero with probability 1/2, K = 32 |
| `small` | 2 | 800 original and 800 additional rows at one fifth scale, K = 32 |

### Main simulation

The features are independent standard Gaussians or follow a stationary
Gaussian AR(1) process with correlation 0.8. We draw 800 features in 32
consecutive groups of 25. Group strengths increase linearly from 0 to 10.
Within each group the coefficients are independent centered Gaussians
with standard deviation equal to the group strength divided by 5. We
merge adjacent groups to obtain K = 2, 4, 8, 16 and 32. We reuse the
data and folds across K. The Bayes oracle uses the original 32 groups.

All fits use the raw design with zero intercept. We compute conditional
test MSE, including noise variance 25, from the coefficient error and
population covariance.

### Additional observations

In `zeros` we put each zero row in the same validation fold as its
corresponding original row. In `random` the number of regular rows is
binomial with parameters 1,600 and 1/2. We keep the coefficients from
the n = 800 draw, truncating or extending that sample as needed. In
`small` we draw 800 additional observations and divide both the features
and the response by five. The oracle knows the row scales.

The test distribution puts equal weight on the two types of observations.
Every fitted predictor vanishes at the origin, so the MSE for `zeros` and
`random` is half the MSE on regular observations. The corresponding factor
for `small` is (1 + 1/25)/2 = 0.52. For a matched comparison with `zeros`,
divide the MSE from `main` by two. The stored `zeros` MSE already includes
this factor. In the CSVs, `n` counts all training rows and `zeros` counts
the zero rows.

### Paired measurements

The first group consists of 60 independent pairs of standard Gaussian
measurements with correlation 0.95 within each pair. The second group
consists of 60 independent standard Gaussian features. Noise variance
is 1. The expected signal variances of the two groups are 4 and 0.25.

We vary the share of the first group's signal due to within-pair
differences over 2.5%, 25%, 50%, 75%, 90% and 100%. The remaining signal
in that group is due to the sums. At 2.5% the coefficients are independent
with equal variance within each group. We reuse the design, standardized
coefficient draws, noise and folds across shares. The Bayes oracle uses
the true coefficient covariance.

In `wide` the share is 90%. The second group has 360 features, either
independent or in independent blocks of ten with correlation 0.95.

## Methods

- Single Ridge uses leave-one-out CV. Both σ-Ridge fits use the same pilot
  and 100-point σ grid. One selects by accelerated leave-one-out CV, the
  other by plug-in Gaussian marginal likelihood.
- [EM-banded](https://github.com/safugl/embanded/tree/b4e0fb734136c0f3ecd77604320a15e33b276643)
  uses the authors' NumPy implementation with the default prior and 200
  iterations. We disable intercept removal.
- Himalaya uses linear group kernels, 100 directions and 37 global penalties
  for random search, and the default hypergradient settings.
- Multi Ridge (CV) uses `optLambdasWrap` at all sample sizes. The joint CV
  search, both Himalaya solvers and adelie group lasso share five folds.
  Group lasso uses the default early stopping rule and selects the penalty
  minimizing CV error.
- Multi Ridge (ML) estimates the group penalties and noise variance by
  Gaussian marginal likelihood. Both Multi Ridge fits start from the same
  ten-fold `fastCV2` estimates.

### Multi Ridge (ML)

For each group g, let X_g be its design matrix and a_g its ridge penalty
on the R scale (a_g = nλ_g in the paper). We use the Gaussian marginal
likelihood of y with mean zero and covariance

$$
\sigma^2 \left(I_n + \sum_{g=1}^K X_g X_g^\top/a_g\right).
$$

Both implementations use `method="ML"`, with initial penalties from
`fastCV2` and initial noise variance 1. ML and REML coincide in this
simulation since we omit the intercept and penalize every coefficient.

| Dimensions | CSV method | Implementation and optimization |
|---|---|---|
| p > n | `multiridge_mgcv` | `multiridge::optLambdas_mgcvWrap` uses simulated annealing (`maxit=10`), then Nelder–Mead (`maxit=25`). |
| p ≤ n | `mgcv` | `mgcv::gam` fits one ridge penalty per group via `paraPen`, using mgcv's default outer Newton optimizer. |

The wrapper inverts the weighted sum of group kernels inside the parentheses,
before adding the identity. This sum is singular for p < n and can be
ill-conditioned at p = n. Fitting the coefficients directly avoids this
inversion. The implementation stays fixed as K varies within a panel.
In the main simulation the optimizer changes between n = 400 and n = 800.

For joint ML with appended zeros, the likelihood is unbounded when the
regular design has full row rank. Holding the group variances fixed,
each zero row contributes a factor proportional to 1/σ. The density on
the regular rows has a positive finite limit as σ tends to zero. We
record `unbounded` and omit this fit when the regular sample
size is at most p. The other methods still run.

### Timing and convergence

Times cover fitting and coefficient extraction after a small warm-up.
Each method is charged for its initialization, including shared work.
The parameter column gives λ for single ridge and group lasso, σ for
σ-Ridge and the noise variance ν for EM-banded. For the multiridge
wrappers, `convergence` gives the second-stage code from `optim`. A value
of 1 indicates that the search reached its limit. The direct mgcv fit
records `outer.info$conv`.

We check the joint ML likelihood and coefficients at the fitted
penalties and noise variance using a Cholesky factorization of the
marginal covariance of y. These checks are outside the timed fit.
A numerical error in joint ML produces a row marked `failed` with
details in the log. Himalaya can warn about division by zero when
checking relative updates at zero dual coefficients. We check that the
coefficients are finite and recover the fitted predictions.

## Results

After the full run, check completeness and summarize all 28,800 files.

```sh
.venv/bin/python summarize.py > results/paper-summary.csv
```

For a partial summary, pass the directories explicitly, e.g.
`.venv/bin/python summarize.py results/check/*/`. The summary gives mean
MSE, its Monte Carlo standard error, median, 90th percentile and average
fit time. Positive MSE differences favor σ-Ridge (CV). We retain finite
fits at the iteration limit and count them in `code_1`. We exclude draws
with numerical failures from all means. An unbounded likelihood excludes
only the joint ML entry. In `random`, its mean thus conditions on having
more regular observations than features. The difference from σ-Ridge
uses the same draws as the corresponding method.

Each `path-*.csv` gives σ, leave-one-out CV, twice the negative log
marginal likelihood up to an additive constant, GCV and conditional
test MSE for all 100 candidates. GCV is a diagnostic on the same path.
The GCV calculation and test risk evaluation are excluded from fit times.
