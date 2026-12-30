"""Simulation designs and conditional test risks for the group ridge comparison."""
from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.linalg import helmert

MAIN = list(product((400, 800, 1600), ("iid", "ar"), (2, 4, 8, 16, 32)))
CONTROLS = [(800, design, 32) for design in ("iid", "ar")]
SETTINGS = {
    "main": MAIN,
    "zeros": MAIN,
    "paired": (.025, .25, .5, .75, .9, 1.),
    "wide": (1, 10),
    "random": CONTROLS,
    "small": CONTROLS,
}


def array_task(rep, experiment, index):
    # Split the paired settings evenly. For the other experiments keep each
    # covariance design together, including all five groupings of each draw.
    if experiment in ("paired", "wide"):
        return 2*rep + index % 2
    return 2*rep + int(SETTINGS[experiment][index][1] == "ar")


def batch(task):
    rep = task // 2
    for name, settings in SETTINGS.items():
        for i in range(len(settings)):
            if array_task(rep, name, i) == task:
                yield rep, name, i


@dataclass
class Sample:
    design: str
    X: np.ndarray
    y: np.ndarray
    beta: np.ndarray
    sizes: list
    covariance: np.ndarray | None
    noise_var: float
    bayes: np.ndarray
    zeros: int = 0
    test_scale: float = 1.

    def risk(self, b):
        """Conditional MSE for one coefficient vector or a matrix of row vectors."""
        err = b - self.beta
        weighted = err if self.covariance is None else err @ self.covariance
        return self.test_scale * (self.noise_var + (err * weighted).sum(axis=-1))


def features(rng, n, p, design):
    X = rng.normal(size=(n, p))
    if design == "ar":
        for j in range(1, p):
            X[:, j] = .8 * X[:, j-1] + .6 * X[:, j]
    return X


def draw(n, p, design, rep):
    # Recreate the same training sample for all five groupings.
    rng = np.random.default_rng([20261229, rep])
    X = features(rng, n, p, design)
    sd = np.repeat(np.linspace(0, 10, 32), p // 32) / np.sqrt(p // 32)
    beta = rng.normal(size=p) * sd
    y = X @ beta + 5 * rng.normal(size=n)
    return X, y, beta, sd


def oracle(X, y, sd, noise_var):
    Z = X * sd
    return sd * (Z.T @ np.linalg.solve(Z @ Z.T + noise_var * np.eye(len(y)), y))


def simulate(experiment, index, rep, smoke=False):
    setting = SETTINGS[experiment][index]
    if experiment == "paired":
        return paired(rep, setting)
    if experiment == "wide":
        return paired(rep, .9, block=setting)

    n, design, k = setting
    p = 800
    if smoke:
        n, p = n // 5, p // 5
    X, y, beta, sd = draw(n, p, design, rep)
    covariance = .8**np.abs(np.subtract.outer(np.arange(p), np.arange(p))) if design == "ar" else None
    zeros, scale = 0, 1.
    if experiment == "zeros":
        zeros, scale = n, .5
    elif experiment == "random":
        count = np.random.default_rng([20261231, rep, 0]).binomial(2*n, .5)
        zeros, scale = 2*n - count, .5
        if count > n:
            rng = np.random.default_rng([20261231, rep, 1])
            Z = features(rng, count-n, p, design)
            X = np.vstack((X, Z))
            y = np.r_[y, Z @ beta + 5 * rng.normal(size=count-n)]
        else:
            X, y = X[:count], y[:count]
    elif experiment == "small":
        rng = np.random.default_rng([20261230, rep])
        Z = features(rng, n, p, design)
        X = np.vstack((X, Z))
        y = np.r_[y, Z @ beta + 5 * rng.normal(size=n)]
        scale = (1 + .2**2) / 2

    # The oracle knows the row scales. Only the regular observations and
    # the rescaled small observations carry information about beta.
    bayes = oracle(X, y, sd, 25)
    if zeros:
        X = np.pad(X, ((0, zeros), (0, 0)))
        y = np.pad(y, (0, zeros))
    if experiment == "small":
        X[n:] *= .2
        y[n:] *= .2
    return Sample(design, X, y, beta, [p // k] * k, covariance, 25, bayes, zeros, scale)


def paired(rep, share, block=None):
    n, m, rho = 240, 60, .95
    p2, seed = (60, 12463071) if block is None else (360, 23502179)
    p = 2*m + p2
    rng = np.random.default_rng([seed, rep])
    # Work in the basis of differences and sums, then rotate back to the
    # original measurements. The second group has spherical coefficients.
    counts = [m, m, p2]
    variances = np.repeat([1 - rho, 1 + rho, 1.], counts)
    signal = np.repeat([4*share, 4*(1-share), .25], counts)
    sd = np.sqrt(signal / (np.repeat(counts, counts) * variances))
    U = np.eye(p)
    U[:2*m, :2*m] = np.kron([[-1, 1], [1, 1]], np.eye(m)) / np.sqrt(2)
    if block == 10:
        # Within each block the first Helmert row gives the sum.
        r = p2 // block
        variances[2*m:] = 1 - rho
        variances[-r:] = 1 + (block-1)*rho
        U[2*m:, 2*m:] = 0
        for j in range(r):
            start = 2*m + j*(block-1)
            rows = [p-r+j, *range(start, start+block-1)]
            U[rows, 2*m+j*block:2*m+(j+1)*block] = helmert(block, full=True)

    Z = rng.normal(size=(n, p)) * np.sqrt(variances)
    theta = rng.normal(size=p) * sd
    y = Z @ theta + rng.normal(size=n)
    covariance = U.T @ (variances[:, None] * U)
    design = f"paired_{share}" if block is None else f"block_{block}"
    return Sample(design, Z @ U, y, U.T @ theta, [2*m, p2], covariance, 1,
                  U.T @ oracle(Z, y, sd, 1))
