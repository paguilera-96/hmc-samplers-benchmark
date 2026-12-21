"""Benchmark targets with analytic log densities and gradients.

Reference moments are exact for Gaussian-50, Banana-2 and Funnel-10, and come
from long NUTS runs for Logistic-31 and 8Schools-NCP (see reference.py).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Target:
    name: str
    dim: int
    logp_grad: Callable[[np.ndarray], tuple[float, np.ndarray]]
    ref_mean: np.ndarray | None = None
    ref_sd: np.ndarray | None = None
    meta: dict = field(default_factory=dict)


def gaussian50(seed: int = 50) -> Target:
    """N(0, Q diag(lambda) Q^T), variances log-spaced in [1, 100], random rotation Q."""
    rng = np.random.default_rng(seed)
    d = 50
    lam = np.logspace(0, 2, d)
    q, r = np.linalg.qr(rng.normal(size=(d, d)))
    q *= np.sign(np.diag(r))
    cov = q @ np.diag(lam) @ q.T
    prec = q @ np.diag(1 / lam) @ q.T

    def f(x):
        g = -prec @ x
        return 0.5 * float(x @ g), g
    return Target("Gaussian-50", d, f, np.zeros(d), np.sqrt(np.diag(cov)))


def banana2() -> Target:
    """x1 ~ N(0, 1), x2 | x1 ~ N(1.5 (x1^2 - 1), 0.5)  (variance 0.5)."""
    def f(x):
        x1, x2 = x
        r = x2 - 1.5 * (x1 ** 2 - 1)
        lp = -0.5 * x1 ** 2 - r ** 2
        return lp, np.array([-x1 + 2 * r * 3 * x1, -2 * r])
    return Target("Banana-2", 2, f, np.zeros(2), np.array([1.0, np.sqrt(0.5 + 2.25 * 2)]))


def funnel10() -> Target:
    """Neal's funnel: v ~ N(0, 3^2), x_i | v ~ N(0, e^v), d = 10."""
    d = 10

    def f(z):
        v, x = z[0], z[1:]
        ev = np.exp(-v)
        lp = -v ** 2 / 18 - 0.5 * (d - 1) * v - 0.5 * ev * float(x @ x)
        g = np.empty(d)
        g[0] = -v / 9 - 0.5 * (d - 1) + 0.5 * ev * float(x @ x)
        g[1:] = -ev * x
        return lp, g
    sd = np.full(d, np.exp(9 / 4))
    sd[0] = 3.0
    return Target("Funnel-10", d, f, np.zeros(d), sd)


def logistic31() -> Target:
    """Bayesian logistic regression, Wisconsin breast cancer, 30 standardised features + intercept, N(0, 1) priors."""
    from sklearn.datasets import load_breast_cancer
    data = load_breast_cancer()
    X = (data.data - data.data.mean(0)) / data.data.std(0)
    X = np.column_stack([np.ones(len(X)), X])
    y = data.target.astype(float)

    def f(w):
        eta = X @ w
        lp = float(y @ eta - np.logaddexp(0, eta).sum() - 0.5 * w @ w)
        g = X.T @ (y - 1 / (1 + np.exp(-eta))) - w
        return lp, g
    return Target("Logistic-31", 31, f, meta={"n": len(y)})


SCHOOLS_Y = np.array([28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0])
SCHOOLS_S = np.array([15.0, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0])


def eight_schools_ncp() -> Target:
    """Non-centred eight schools: (mu, log tau, eta_1..8); mu ~ N(0, 5^2), tau ~ Half-Cauchy(0, 5)."""
    y, s = SCHOOLS_Y, SCHOOLS_S

    def f(z):
        mu, lt, eta = z[0], z[1], z[2:]
        tau = np.exp(lt)
        theta = mu + tau * eta
        r = (y - theta) / s ** 2
        lp = (-mu ** 2 / 50 - np.log1p((tau / 5) ** 2) + lt - 0.5 * float(eta @ eta)
              - 0.5 * float(((y - theta) / s) @ ((y - theta) / s)))
        g = np.empty(10)
        g[0] = -mu / 25 + r.sum()
        g[1] = -2 * (tau / 5) ** 2 / (1 + (tau / 5) ** 2) + 1 + tau * float(r @ eta)
        g[2:] = -eta + tau * r
        return lp, g
    return Target("8Schools-NCP", 10, f)


def all_targets() -> list[Target]:
    return [gaussian50(), banana2(), logistic31(), eight_schools_ncp(), funnel10()]
