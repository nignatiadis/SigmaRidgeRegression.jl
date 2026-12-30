"""Fit the settings for one Midway array task, or select individual settings."""
import argparse
import csv
import subprocess
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import himalaya
import numpy as np
from embanded.embanded_numpy import EMBanded
from himalaya.backend import set_backend
from himalaya.kernel_ridge import MultipleKernelRidgeCV
from scipy.linalg import eigh

from designs import SETTINGS, simulate

# Use the divide-and-conquer eigensolver for the group kernels.
set_backend("numpy").eigh = partial(eigh, driver="evd")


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
        params["n_alphas_batch"] = 5
    model = MultipleKernelRidgeCV(kernels="precomputed", solver=solver, solver_params=params,
                                  cv=cv, fit_intercept=False, random_state=seed)
    start = perf_counter()
    groups = np.split(X, np.cumsum(sizes)[:-1], axis=1)
    kernels = np.empty((len(groups), n, n))
    for kernel, g in zip(kernels, groups):
        np.matmul(g, g.T, out=kernel)
    model.fit(kernels, y)
    weights = np.repeat(np.exp(model.deltas_.ravel()), sizes)
    beta = weights * (X.T @ model.dual_coef_.ravel())
    elapsed = perf_counter() - start
    np.testing.assert_allclose(X @ beta, model.predict(kernels).ravel(), atol=1e-6, rtol=1e-6)
    return beta, elapsed


def fold_ids(experiment, n, seed):
    rng = np.random.default_rng(seed + 100)
    if experiment == "zeros":
        # Keep each original row and its zero copy in the same fold.
        return np.tile(1 + rng.permutation(np.arange(n // 2) % 5), 2)
    return 1 + rng.permutation(np.arange(n) % 5)


def run(rep, experiment, index, out, smoke=False):
    task = rep * len(SETTINGS[experiment]) + index
    out.mkdir(parents=True, exist_ok=True)
    target = out / f"task-{task:03}.csv"
    path_file = out / f"path-{task:03}.csv"
    if target.exists() and path_file.exists():
        print("Already fitted", target, flush=True)
        return
    sample = simulate(experiment, index, rep, smoke)
    X, y, sizes = sample.X, sample.y, sample.sizes
    n, p = X.shape
    k = len(sizes)
    seed = 2026 + rep
    folds = fold_ids(experiment, n, seed)
    print(f"{experiment} task={task} rep={rep} n={n} p={p} design={sample.design} k={k}", flush=True)
    rows = []

    def record(method, b, seconds="", parameter="", code=""):
        if b is None:
            mse = ""
        else:
            if b.shape != (p,) or not np.isfinite(b).all():
                raise ValueError(f"Invalid coefficients for {method}")
            mse = sample.risk(b)
        rows.append((task, rep, n, p, sample.design, k, method, mse, seconds, parameter, code,
                     experiment, sample.zeros, sample.test_scale))
        print(method, mse, seconds, code, flush=True)

    record("bayes", sample.bayes)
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
            subprocess.run(command + [scratch, str(n), str(sample.zeros), *map(str, sizes)], check=True)
            with (path / f"{name}.csv").open() as f:
                for method, seconds, parameter, code in csv.reader(f):
                    coef = path / f"{method}.bin"
                    b = np.fromfile(coef) if coef.exists() else None
                    if b is None and (method != ml_method or code not in ("failed", "unbounded")):
                        raise FileNotFoundError(coef)
                    record(method, b, seconds, parameter, code)
        grid = np.fromfile(path / "path.bin").reshape(100, p + 4)
        scores = np.column_stack((grid[:, :4], sample.risk(grid[:, 4:])))
    em_banded(X[:40, :32], y[:40], [16, 16])
    record("em_banded", *em_banded(X, y, sizes))
    for solver in ("random_search", "hyper_gradient"):
        banded(X[:40, :32], y[:40], [16, 16], np.tile(np.arange(1, 6), 8), seed, solver)
        b, elapsed = banded(X, y, sizes, folds, seed, solver)
        record("himalaya_" + solver, b, elapsed)

    methods = {row[6] for row in rows}
    if len(methods) != 10 or ml_method not in methods:
        raise ValueError("Missing method")
    np.savetxt(path_file, scores, delimiter=",", header="sigma,cv,ml,gcv,mse", comments="", fmt="%.17g")
    temporary = target.with_suffix(".tmp")
    with temporary.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["task", "rep", "n", "p", "design", "k", "method", "mse",
                         "fit_seconds", "parameter", "convergence", "experiment", "zeros", "test_scale"])
        writer.writerows(rows)
    temporary.replace(target)


def batch(task):
    # Two tasks per replication. Split the paired designs evenly between them.
    rep, side = divmod(task, 2)
    design = ("iid", "ar")[side]
    for experiment, settings in SETTINGS.items():
        for i, setting in enumerate(settings):
            if experiment in ("paired", "wide"):
                include = i % 2 == side
            else:
                include = setting[1] == design
            if include:
                yield rep, experiment, i


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", type=int, help="array index, or replication number with an experiment")
    parser.add_argument("experiment", nargs="?", choices=SETTINGS)
    parser.add_argument("indices", type=int, nargs="*", help="zero-based settings, default all")
    parser.add_argument("--smoke", action="store_true", help="divide n and p by five except for paired data")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.task < 0:
        parser.error("task must be nonnegative")
    if args.experiment:
        indices = range(len(SETTINGS[args.experiment]))
        if any(i not in indices for i in args.indices):
            parser.error("invalid setting index")
        jobs = [(args.task, args.experiment, i) for i in args.indices or indices]
    elif args.smoke:
        checks = {"main": 12, "zeros": 12, "paired": 4, "wide": 1, "random": 0, "small": 1}
        jobs = [(args.task, name, i) for name, i in checks.items()]
    else:
        jobs = batch(args.task)
    root = args.output or Path("results", "check" if args.smoke else "paper")
    print(f"NumPy {np.__version__}, Himalaya {himalaya.__version__}", flush=True)
    for rep, experiment, index in jobs:
        run(rep, experiment, index, root / experiment, args.smoke)
