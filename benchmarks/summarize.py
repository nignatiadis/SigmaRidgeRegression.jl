"""Summarize completed replications, pairing each fit with σ-Ridge (CV)."""
import argparse
import csv
import sys
from collections import defaultdict
from math import sqrt
from pathlib import Path
from statistics import mean, stdev


def read_draws(directories):
    settings = defaultdict(dict)
    for directory in directories:
        files = sorted(directory.glob("task-*.csv"))
        if not files:
            raise ValueError(f"No task CSVs in {directory}")
        for path in files:
            with path.open() as f:
                rows = list(csv.DictReader(f))
            fits = {row["method"]: row for row in rows}
            keys = {(int(r["n"]), int(r["p"]), r["design"], int(r["k"]), int(r["rep"]))
                    for r in rows}
            expected = 10 if "em_banded" in fits else 9
            if len(keys) != 1 or len(rows) != expected or len(fits) != expected or "sigma_cv" not in fits:
                raise ValueError(f"Incomplete or inconsistent task in {path}")
            n, p, design, k, rep = keys.pop()
            draws = settings[n, p, design, k]
            if rep in draws:
                raise ValueError(f"Duplicate replication {rep} in {path}")
            draws[rep] = fits
    return settings


def summarize(settings, out):
    writer = csv.writer(out)
    writer.writerow(["n", "p", "design", "k", "method", "draws", "used", "failed",
                     "code_1", "mse", "mse_minus_sigma_cv", "paired_se", "fit_seconds"])
    for key, draws in sorted(settings.items()):
        methods = next(iter(draws.values())).keys()
        if any(d.keys() != methods for d in draws.values()):
            raise ValueError(f"Inconsistent methods for {key}")
        common = [d for d in draws.values() if all(r["mse"] for r in d.values())]
        for method in methods:
            failed = sum(not d[method]["mse"] for d in draws.values())
            limits = sum(d[method]["convergence"] == "1" for d in draws.values())
            mse = [float(d[method]["mse"]) for d in common]
            diff = [m - float(d["sigma_cv"]["mse"]) for m, d in zip(mse, common)]
            seconds = [float(d[method]["fit_seconds"]) for d in common if d[method]["fit_seconds"]]
            writer.writerow([*key, method, len(draws), len(common), failed, limits,
                             mean(mse) if mse else "", mean(diff) if diff else "",
                             stdev(diff) / sqrt(len(diff)) if len(diff) > 1 else "",
                             mean(seconds) if seconds else ""])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", type=Path, nargs="+")
    summarize(read_draws(parser.parse_args().directories), sys.stdout)
