"""Run a single setting or a replication of either simulation."""
import argparse
import csv
import subprocess
from functools import partial
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import himalaya
import numpy as np
from embanded.embanded_numpy import EMBanded
from himalaya.backend import set_backend
from himalaya.kernel_ridge import MultipleKernelRidgeCV
from scipy.linalg import eigh

# Use the divide-and-conquer eigensolver for the group kernels.
set_backend("numpy").eigh = partial(eigh, driver="evd")
SAMPLE_SIZES = (400, 800, 1600)
SETTINGS = list(product(SAMPLE_SIZES, ("iid", "ar"), (2, 4, 8, 16, 32)))
SHARES = (.025, .25, .5, .75, .9, 1.)
SEED = 20261229


def draw(n, p, design, rep):
    # Recreate the same training sample for all five groupings.
    rng = np.random.default_rng([SEED, rep])
    X = rng.normal(size=(n, p))
    if design == "ar":
        for j in range(1, p):
            X[:, j] = .8 * X[:, j-1] + .6 * X[:, j]
    sd = np.repeat(np.linspace(0, 10, 32), p // 32) / np.sqrt(p // 32)
    beta = rng.normal(size=p) * sd
    y = X @ beta + 5 * rng.normal(size=n)
    return X, y, beta, sd


def oracle(X, y, sd, noise_var):
    Z = X * sd
    return sd * (Z.T @ np.linalg.solve(Z @ Z.T + noise_var * np.eye(len(y)), y))


def em_banded(X, y, sizes):
    start = perf_counter()
    model = EMBanded()
    model.set_remove_intercept(False)
    model.fit(np.split(X, np.cumsum(sizes)[:-1], axis=1), y[:, None])
    beta = model.W.ravel()
    return beta, perf_counter() - start, model.summary["nu"][-1]


def banded(X, y, sizes, folds, seed, solver):
    n = len(y)
    cv = [(np.flatnonzero(folds != i), np.flatnonzero(folds == i)) for i in range(1, 6)]
    params = dict(progress_bar=False)
    if solver == "random_search":
        params["alphas"] = n * 10.**np.arange(-6, 3.01, .25)
    model = MultipleKernelRidgeCV(kernels="precomputed", solver=solver, solver_params=params,
                                  cv=cv, fit_intercept=False, random_state=seed)
    start = perf_counter()
    groups = np.split(X, np.cumsum(sizes)[:-1], axis=1)
    kernels = np.stack([g @ g.T for g in groups])
    model.fit(kernels, y)
    weights = np.repeat(np.exp(model.deltas_.ravel()), sizes)
    beta = weights * (X.T @ model.dual_coef_.ravel())
    elapsed = perf_counter() - start
    np.testing.assert_allclose(X @ beta, model.predict(kernels).ravel(), atol=1e-6, rtol=1e-6)
    return beta, elapsed


def run(task, smoke, out):
    rep, index = divmod(task, len(SETTINGS))
    n, design, k = SETTINGS[index]
    p = 800
    if smoke:
        n, p = n // 5, p // 5
    X, y, beta, sd = draw(n, p, design, rep)
    covariance = .8**np.abs(np.subtract.outer(np.arange(p), np.arange(p))) if design == "ar" else None
    evaluate(task, rep, design, out, X, y, beta, [p // k] * k, covariance, 25, oracle(X, y, sd, 25))


def paired(rep, out):
    n, m, rho = 240, 60, .95
    rng = np.random.default_rng([12463071, rep])
    # Simulate in the basis of differences, sums and independent features.
    variances = np.repeat([1 - rho, 1 + rho, 1.], m)
    Z = rng.normal(size=(n, 3*m)) * np.sqrt(variances)
    w = rng.normal(size=3*m)
    noise = rng.normal(size=n)

    # Fit all methods in the original coordinates of the measurements.
    U = np.eye(3*m)
    U[:2*m, :2*m] = np.kron([[-1, 1], [1, 1]], np.eye(m)) / np.sqrt(2)
    X = Z @ U
    covariance = U.T @ (variances[:, None] * U)
    for i, share in enumerate(SHARES):
        signal = np.repeat([4*share, 4*(1-share), .25], m)
        sd = np.sqrt(signal / (m * variances))
        theta = w * sd
        y = Z @ theta + noise
        bayes = U.T @ oracle(Z, y, sd, 1)
        evaluate(rep * len(SHARES) + i, rep, f"paired_{share}", out,
                 X, y, U.T @ theta, [2*m, m], covariance, 1, bayes)


def evaluate(task, rep, design, out, X, y, beta, sizes, covariance, noise_var, bayes):
    n, p = X.shape
    k = len(sizes)
    assert sum(sizes) == p and min(sizes) > 0
    seed = 2026 + rep
    folds = 1 + np.random.default_rng(seed + 100).permutation(np.arange(n) % 5)
    print(f"task={task} rep={rep} n={n} p={p} design={design} k={k}", flush=True)
    print(f"NumPy {np.__version__}, Himalaya {himalaya.__version__}", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    target = out / f"task-{task:03}.csv"
    if target.exists():
        raise FileExistsError(target)
    rows = []

    def record(method, b, seconds="", parameter="", code=""):
        if b is None:
            mse = ""
        else:
            if b.shape != (p,) or not np.isfinite(b).all():
                raise ValueError(f"Invalid coefficients for {method}")
            err = b - beta
            mse = noise_var + (err @ err if covariance is None else err @ covariance @ err)
        rows.append((task, rep, n, p, design, k, method, mse, seconds, parameter, code))
        print(method, mse, seconds, code, flush=True)

    record("bayes", bayes)
    with TemporaryDirectory() as scratch:
        path = Path(scratch)
        np.r_[X.T.ravel(), y].tofile(path / "train.bin")
        np.savetxt(path / "folds.txt", folds, fmt="%d")
        ml_method = "mgcv" if p <= n else "multiridge_mgcv"
        workers = {
            "julia": ["julia", "--startup-file=no", "--threads=1", "--project=.", "sigma.jl"],
            "r": ["Rscript", "--vanilla", "competitors.R", str(seed)],
        }
        for name, command in workers.items():
            subprocess.run(command + [scratch, str(n), *map(str, sizes)], check=True)
            with (path / f"{name}.csv").open() as f:
                for method, seconds, parameter, code in csv.reader(f):
                    coef = path / f"{method}.bin"
                    b = np.fromfile(coef) if coef.exists() else None
                    if b is None and (method != ml_method or code != "failed"):
                        raise FileNotFoundError(coef)
                    record(method, b, seconds, parameter, code)
    em_banded(X[:40, :32], y[:40], [16, 16])
    record("em_banded", *em_banded(X, y, sizes))
    for solver in ("random_search", "hyper_gradient"):
        banded(X[:40, :32], y[:40], [16, 16], np.tile(np.arange(1, 6), 8), seed, solver)
        b, elapsed = banded(X, y, sizes, folds, seed, solver)
        record("himalaya_" + solver, b, elapsed)

    methods = {row[6] for row in rows}
    if len(methods) != 10 or ml_method not in methods:
        raise ValueError("Missing method")
    with target.open("x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["task", "rep", "n", "p", "design", "k", "method", "mse",
                         "fit_seconds", "parameter", "convergence"])
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", type=int, help="task ID, or replication number with --n or --paired")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true", help="divide n and p by five")
    mode.add_argument("--n", type=int, choices=SAMPLE_SIZES,
                      help="run both designs and all five groupings at this sample size")
    mode.add_argument("--paired", action="store_true", help="run all six paired-measurement settings")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.task < 0:
        parser.error("task index must be nonnegative")
    if args.paired:
        paired(args.task, args.output or Path("results/paired"))
    elif args.n is not None:
        for i, (n, design, k) in enumerate(SETTINGS):
            if n == args.n:
                run(args.task * len(SETTINGS) + i, False, args.output or Path("results/extension"))
    else:
        directory = "smoke" if args.smoke else "pilot"
        run(args.task, args.smoke, args.output or Path("results") / directory)
