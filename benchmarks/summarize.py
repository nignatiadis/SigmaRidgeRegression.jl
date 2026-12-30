"""Summarize completed draws. With no arguments, check the full Midway run."""
import argparse
import csv
import sys
from collections import defaultdict
from math import isfinite, sqrt
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from designs import SETTINGS, batch
from results import read_groups


def read_draws(directories):
    settings = defaultdict(dict)
    for directory in directories:
        files = sorted(directory.glob("task-*.csv"))
        if not files:
            raise ValueError(f"No task CSVs in {directory}")
        for path in files:
            for rows in read_groups(path).values():
                add_draw(settings, rows, path)
    return settings


def add_draw(settings, rows, path):
    fits = {row["method"]: row for row in rows}
    keys = {(r.get("experiment", "pilot"), int(r["n"]), int(r["p"]),
             r["design"], int(r["k"]), int(r["rep"])) for r in rows}
    if len(keys) != 1 or len(fits) != len(rows):
        raise ValueError(f"Inconsistent task in {path}")
    experiment, n, p, design, k, rep = keys.pop()
    ml = "mgcv" if p <= n else "multiridge_mgcv"
    methods = {"bayes", "single", "sigma_cv", "sigma_ml", "multiridge_cv", ml,
               "group_lasso", "himalaya_random_search", "himalaya_hyper_gradient"}
    if experiment != "pilot":
        methods.add("em_banded")
    if fits.keys() != methods:
        raise ValueError(f"Unexpected methods in {path}")
    for method, row in fits.items():
        if method == ml and row["convergence"] in ("failed", "unbounded") and not row["mse"]:
            continue
        if not row["mse"] or not isfinite(float(row["mse"])):
            raise ValueError(f"Invalid MSE for {method} in {path}")
    draws = settings[experiment, n, p, design, k]
    if rep in draws:
        raise ValueError(f"Duplicate replication {rep} in {path}")
    draws[rep] = fits


def check_complete(settings, root):
    for name, cases in SETTINGS.items():
        groups = [draws for key, draws in settings.items() if key[0] == name]
        if len(groups) != len(cases) or any(d.keys() != set(range(400)) for d in groups):
            raise ValueError(f"Expected {len(cases)} settings with replications 0–399 in {name}")
    for number in range(800):
        expected = {(name, rep * len(SETTINGS[name]) + i) for rep, name, i in batch(number)}
        for prefix, count in (("task", 10), ("path", 100)):
            path = root / f"{prefix}-{number:03}.csv"
            groups = read_groups(path)
            if groups.keys() != expected or any(len(rows) != count for rows in groups.values()):
                raise ValueError(f"Incomplete or unexpected settings in {path}")


def summarize(settings, out):
    writer = csv.writer(out)
    writer.writerow(["experiment", "n", "p", "design", "k", "method", "draws", "used",
                     "failed", "unbounded", "code_1", "mse", "mcse", "median", "p90",
                     "mse_minus_sigma_cv", "paired_se", "fit_seconds"])
    for key, draws in sorted(settings.items()):
        # Unrestricted ML has no maximizer on some draws. Keep those draws
        # for the other methods. Exclude numerical failures from all means.
        common = [d for d in draws.values() if all(r["convergence"] != "failed" for r in d.values())]
        for method in next(iter(draws.values())):
            codes = [d[method]["convergence"] for d in draws.values()]
            used = [d for d in common if d[method]["mse"]]
            mse = [float(d[method]["mse"]) for d in used]
            diff = [m - float(d["sigma_cv"]["mse"]) for m, d in zip(mse, used)]
            seconds = [float(d[method]["fit_seconds"]) for d in used if d[method]["fit_seconds"]]
            median, p90 = np.quantile(mse, [.5, .9]) if mse else ("", "")
            writer.writerow([*key, method, len(draws), len(used), codes.count("failed"),
                             codes.count("unbounded"), codes.count("1"), mean(mse) if mse else "",
                             stdev(mse) / sqrt(len(mse)) if len(mse) > 1 else "", median, p90,
                             mean(diff) if diff else "", stdev(diff) / sqrt(len(diff)) if len(diff) > 1 else "",
                             mean(seconds) if seconds else ""])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", type=Path, nargs="*", help="task directories for a partial summary")
    directories = parser.parse_args().directories
    root = Path("results/paper")
    settings = read_draws(directories or [root])
    if not directories:
        check_complete(settings, root)
    summarize(settings, sys.stdout)
