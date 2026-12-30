# Group ridge simulations on Midway3

Run the following from `benchmarks/`. The Julia environment uses the
package in the parent directory. All data are simulated.

Make Julia 1.10, R, a C++17 compiler and uv available in the submission
shell. Use the same modules for setup and the batch jobs. Run setup once
on a node with internet access and again if the dependencies change.

```sh
./setup.sh
sbatch --array=4,14,29 midway3.sbatch --smoke
```

Setup creates a Python 3.12 environment, installs the Julia dependencies
and checks for multiridge 1.11 and adelie 1.0.10. It installs missing R
packages in `.Rlibrary/`. Jobs use the submission directory.

## Pilot (10 draws per setting)

The three smoke tests use p = 160, K = 32 and n = 80, 160 and 320.
Check `logs/sigmaridge_<job>_<task>.out` and the three CSVs under
`results/smoke/`. Each CSV should have ten rows of results. Look for
missing MSEs and check the convergence column.

For a first run at the original dimensions, the following selects the
three sample sizes with independent features and K = 32.

```sh
sbatch --array=4,14,24 midway3.sbatch --output results/check
```

The pilot uses 10 independent draws per setting. All five groupings of a
given draw reuse the same data. To submit the 300 pilot tasks, run

```sh
sbatch midway3.sbatch
```

The [batch script](midway3.sbatch) requests one CPU, 16,000 MB and 12 hours
per task on `caslake` under `pi-ignat`. Slurm schedules all 300 tasks
without an array throttle. Each task writes `results/pilot/task-NNN.csv`.
To rerun a missing task, use e.g. `sbatch --array=17 midway3.sbatch`.
Existing CSVs are protected.

## Additional replications

With `--n`, the array index is the replication number. Each job runs both
designs and all five groupings for that sample size, writing one CSV per
setting. For example, to extend the pilot to 400 draws at n = 400, run

```sh
sbatch --array=10-399 midway3.sbatch --n 400
```

This adds replications 10 through 399 in `results/extension/`. The pilot
already covers 0 through 9.
For a fresh run use `--array=0-399` and a new output directory. For a single
missing CSV, use its task number without `--n` and the same output directory.

## Main simulation

The task index is 30 times the zero-based replication number plus the
setting index. Within each replication, n runs through 400, 800 and 1600.
For each n we use independent features, then AR(1) with correlation 0.8.
K varies fastest, over 2, 4, 8, 16 and 32. Thus task 2 has independent
features, n = 400 and K = 8, and task 7 has the corresponding AR(1) design.

We draw 800 features in 32 consecutive groups of 25. Group strengths
increase linearly from 0 to 10. Within each group the coefficients are
independent centered Gaussians with standard deviation equal to the
group strength divided by 5. We merge adjacent groups and use the same
data and folds across K. The Bayes oracle uses the original 32 groups.
We compute conditional test MSE, including noise variance 25, from the
coefficient error and population covariance. All fits use the unscaled
design with zero intercept.

## Paired measurements

To compare CV and marginal likelihood on the same σ-Ridge path under
misspecification, run

```sh
sbatch --array=0-249 midway3.sbatch --paired
```

Each replication uses n = 240 observations. The first group consists of
60 independent pairs of standard Gaussian measurements with correlation
0.95 within each pair. The second group consists of 60 independent
standard Gaussian features. Noise variance is 1. The expected signal
variances of the two groups are 4 and 0.25.

We vary the share of the first group's signal due to within-pair
differences over 2.5%, 25%, 50%, 75%, 90% and 100%. The remaining signal
in that group is due to the sums. At 2.5% the coefficients are independent
with equal variance within each group. We reuse the design, standardized
coefficient draws, noise and folds across shares. The Bayes oracle uses the
true coefficient covariance. Results go to `results/paired/`.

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
When comparing MSE or runtime across sample sizes, the optimizer changes
between n = 400 and n = 800.

### Timing and convergence

Elapsed times cover fitting and coefficient extraction after a small warm-up.
Each method is charged for its initialization, including shared work.
The parameter column gives λ for single ridge and group lasso, σ for
σ-Ridge and the noise variance ν for EM-banded. For both multiridge
wrappers, `convergence` gives the second-stage
code from `optim`. A value of 1 indicates that the search reached its limit.
The direct mgcv fit records `outer.info$conv`. Retain finite fits that pass
the checks and report how often the optimizer reached its limit.

For both ML implementations we check the likelihood and coefficients at
the fitted penalties and noise variance using a Cholesky factorization of
the marginal covariance of y. These checks are outside the timed fit.
An error produces a row marked `failed` with missing MSE and details in the
log. Report failures and compare methods on common draws.

## Summaries

```sh
.venv/bin/python summarize.py results/pilot results/extension > results/main.csv
.venv/bin/python summarize.py results/paired > results/paired.csv
```

Pass only directories from the runs you want to combine. Duplicate
replications within a setting are rejected. `draws` counts completed CSVs,
`failed` counts missing MSEs for each method and `code_1` counts optimizer
limit reports. Means use the `used` draws with all methods present.
Positive differences favor σ-Ridge (CV). The paired Monte Carlo standard
error is the sample standard deviation of the within-draw MSE differences
divided by the square root of `used`.
