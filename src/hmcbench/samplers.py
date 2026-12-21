"""Seven samplers sharing one target interface and one gradient counter (thesis, section 11.1.2).

RWM, MALA, static HMC, randomised HMC, generalised HMC, multinomial NUTS with
Stan-style windowed adaptation, and unadjusted microcanonical Langevin (MCLMC).
Costs are gradient evaluations during sampling only (density evaluations for RWM).
"""

from __future__ import annotations

import math

import numpy as np

from .targets import Target


class Counter:
    def __init__(self, target: Target):
        self.t, self.n = target, 0

    def __call__(self, x):
        self.n += 1
        return self.t.logp_grad(x)


class DualAveraging:
    def __init__(self, eps0: float, delta: float, gamma=0.05, t0=10.0, kappa=0.75):
        self.mu, self.delta, self.gamma, self.t0, self.kappa = math.log(10 * eps0), delta, gamma, t0, kappa
        self.hbar, self.logx, self.logxbar, self.m = 0.0, math.log(eps0), 0.0, 0

    def update(self, accept: float) -> float:
        self.m += 1
        m = self.m
        self.hbar = (1 - 1 / (m + self.t0)) * self.hbar + (self.delta - min(1.0, accept)) / (m + self.t0)
        self.logx = self.mu - math.sqrt(m) / self.gamma * self.hbar
        eta = m ** -self.kappa
        self.logxbar = eta * self.logx + (1 - eta) * self.logxbar
        return math.exp(self.logx)

    @property
    def final(self) -> float:
        return math.exp(self.logxbar)


def leapfrog(f, x, p, g, eps, minv):
    p = p + 0.5 * eps * g
    x = x + eps * minv * p
    lp, g = f(x)
    p = p + 0.5 * eps * g
    return x, p, g, lp


def find_eps(f, x, minv, rng):
    lp, g = f(x)
    p = rng.normal(size=x.size) / np.sqrt(minv)
    eps = 1.0
    h0 = -lp + 0.5 * p @ (minv * p)
    _, p1, _, lp1 = leapfrog(f, x, p, g, eps, minv)
    a = 1 if (h0 - (-lp1 + 0.5 * p1 @ (minv * p1))) > math.log(0.5) else -1
    for _ in range(50):
        _, p1, _, lp1 = leapfrog(f, x, p, g, eps, minv)
        h1 = -lp1 + 0.5 * p1 @ (minv * p1)
        if not np.isfinite(h1) or a * (h0 - h1) <= -a * math.log(2):
            break
        eps *= 2.0 ** a
    return eps


# ---------------------------------------------------------------------------------------------
def rwm(target, x0, rng, warmup=3000, n=10000, thin=5):
    f = Counter(target)
    x, (lp, _) = x0.copy(), f(x0)
    logs, out = math.log(2.38 / math.sqrt(target.dim)), []
    for it in range(warmup + n):
        if it == warmup:
            f.n = 0
        y = x + math.exp(logs) * rng.normal(size=x.size)
        lpy, _ = f(y)
        a = math.exp(min(0.0, lpy - lp)) if np.isfinite(lpy) else 0.0
        if rng.random() < a:
            x, lp = y, lpy
        if it < warmup:
            logs += (a - 0.234) / (it + 1) ** 0.6
        elif (it - warmup) % thin == thin - 1:
            out.append(x.copy())
    return np.array(out), f.n


def mala(target, x0, rng, warmup=1200, n=4000, thin=2):
    f = Counter(target)
    x = x0.copy()
    lp, g = f(x)
    eps = 0.1
    da = DualAveraging(eps, 0.574)
    out = []
    for it in range(warmup + n):
        if it == warmup:
            f.n, eps = 0, da.final
        mean_x = x + 0.5 * eps ** 2 * g
        y = mean_x + eps * rng.normal(size=x.size)
        lpy, gy = f(y)
        mean_y = y + 0.5 * eps ** 2 * gy
        la = lpy - lp - ((x - mean_y) @ (x - mean_y) - (y - mean_x) @ (y - mean_x)) / (2 * eps ** 2)
        a = math.exp(min(0.0, la)) if np.isfinite(la) else 0.0
        if rng.random() < a:
            x, lp, g = y, lpy, gy
        if it < warmup:
            eps = da.update(a)
        elif (it - warmup) % thin == thin - 1:
            out.append(x.copy())
    return np.array(out), f.n


def _hmc(target, x0, rng, steps, warmup=600, n=2000, delta=0.8, jitter=0.2):
    f = Counter(target)
    x = x0.copy()
    lp, g = f(x)
    minv = np.ones(x.size)
    eps = find_eps(f, x, minv, rng)
    da = DualAveraging(eps, delta)
    out = []
    for it in range(warmup + n):
        if it == warmup:
            f.n, eps = 0, da.final
        e = eps * rng.uniform(1 - jitter, 1 + jitter)
        p = rng.normal(size=x.size)
        h0 = -lp + 0.5 * p @ p
        xn, pn, gn, lpn = x, p, g, lp
        for _ in range(steps(rng)):
            xn, pn, gn, lpn = leapfrog(f, xn, pn, gn, e, minv)
            if not np.isfinite(lpn):
                break
        h1 = -lpn + 0.5 * pn @ pn
        a = math.exp(min(0.0, h0 - h1)) if np.isfinite(h1) else 0.0
        if rng.random() < a:
            x, lp, g = xn, lpn, gn
        if it < warmup:
            eps = da.update(a)
        else:
            out.append(x.copy())
    return np.array(out), f.n


def hmc(target, x0, rng):
    return _hmc(target, x0, rng, lambda r: 10)


def rhmc(target, x0, rng):
    return _hmc(target, x0, rng, lambda r: int(r.geometric(1 / 10)))


def ghmc(target, x0, rng, warmup=3000, n=20000, thin=10, alpha=0.95, delta=0.9):
    f = Counter(target)
    x = x0.copy()
    lp, g = f(x)
    minv = np.ones(x.size)
    eps = find_eps(f, x, minv, rng)
    da = DualAveraging(eps, delta)
    p = rng.normal(size=x.size)
    out = []
    for it in range(warmup + n):
        if it == warmup:
            f.n, eps = 0, da.final
        p = alpha * p + math.sqrt(1 - alpha ** 2) * rng.normal(size=x.size)
        h0 = -lp + 0.5 * p @ p
        xn, pn, gn, lpn = leapfrog(f, x, p, g, eps, minv)
        h1 = -lpn + 0.5 * pn @ pn
        a = math.exp(min(0.0, h0 - h1)) if np.isfinite(h1) else 0.0
        if rng.random() < a:
            x, p, lp, g = xn, pn, lpn, gn
        else:
            p = -p                                          # momentum flip on rejection
        if it < warmup:
            eps = da.update(a)
        elif (it - warmup) % thin == thin - 1:
            out.append(x.copy())
    return np.array(out), f.n


# --- NUTS --------------------------------------------------------------------------------------
class _Tree:
    __slots__ = ("xl", "pl", "gl", "xr", "pr", "gr", "x", "lp", "g", "logw", "rho", "n", "acc", "valid", "div",
                 "psl", "psr")


def _uturn(rho, psl, psr):
    return not (psl @ rho > 0 and psr @ rho > 0)


def _build(f, x, p, g, lp, v, j, eps, minv, h0, rng):
    if j == 0:
        x1, p1, g1, lp1 = leapfrog(f, x, p, g, v * eps, minv)
        h = -lp1 + 0.5 * p1 @ (minv * p1)
        t = _Tree()
        t.xl = t.xr = t.x = x1
        t.pl = t.pr = p1
        t.gl = t.gr = t.g = g1
        t.lp, t.rho = lp1, p1.copy()
        t.psl = t.psr = minv * p1
        ok = np.isfinite(h)
        t.logw = -h if ok else -np.inf
        t.div = (not ok) or (h - h0 > 1000)
        t.valid = not t.div
        t.n, t.acc = 1, (min(1.0, math.exp(h0 - h)) if ok else 0.0)
        return t
    a = _build(f, x, p, g, lp, v, j - 1, eps, minv, h0, rng)
    if not a.valid:
        return a
    if v > 0:
        b = _build(f, a.xr, a.pr, a.gr, a.lp, v, j - 1, eps, minv, h0, rng)
    else:
        b = _build(f, a.xl, a.pl, a.gl, a.lp, v, j - 1, eps, minv, h0, rng)
    t = _Tree()
    t.n, t.acc, t.div = a.n + b.n, a.acc + b.acc, a.div or b.div
    if not b.valid:
        t.valid = False
        return t
    if v > 0:
        t.xl, t.pl, t.gl, t.psl, t.xr, t.pr, t.gr, t.psr = a.xl, a.pl, a.gl, a.psl, b.xr, b.pr, b.gr, b.psr
    else:
        t.xl, t.pl, t.gl, t.psl, t.xr, t.pr, t.gr, t.psr = b.xl, b.pl, b.gl, b.psl, a.xr, a.pr, a.gr, a.psr
    t.logw = np.logaddexp(a.logw, b.logw)
    if rng.random() < math.exp(b.logw - t.logw):                # uniform multinomial within the subtree
        t.x, t.lp, t.g = b.x, b.lp, b.g
    else:
        t.x, t.lp, t.g = a.x, a.lp, a.g
    t.rho = a.rho + b.rho
    left, right = (a, b) if v > 0 else (b, a)
    t.valid = not (_uturn(t.rho, t.psl, t.psr)
                   or _uturn(left.rho + right.pl, left.psl, right.psl)      # Stan's extra sub-tree checks
                   or _uturn(left.pr + right.rho, left.psr, right.psr))
    return t


def nuts_step(f, x, lp, g, eps, minv, rng, max_depth=10):
    p = rng.normal(size=x.size) / np.sqrt(minv)
    h0 = -lp + 0.5 * p @ (minv * p)
    xl = xr = x
    pl = pr = p
    gl = gr = g
    psl = psr = minv * p
    rho, logw = p.copy(), -h0
    xs, lps, gs = x, lp, g
    n_acc, acc, div = 0, 0.0, False
    for depth in range(max_depth):
        v = 1 if rng.random() < 0.5 else -1
        if v > 0:
            t = _build(f, xr, pr, gr, lp, 1, depth, eps, minv, h0, rng)
        else:
            t = _build(f, xl, pl, gl, lp, -1, depth, eps, minv, h0, rng)
        n_acc += t.n
        acc += t.acc
        div = div or t.div
        if not t.valid:
            break
        if rng.random() < math.exp(min(0.0, t.logw - logw)):     # biased progressive sampling
            xs, lps, gs = t.x, t.lp, t.g
        if v > 0:
            l_rho, l_psl, l_psr, l_pr = rho, psl, psr, pr
            r_rho, r_psl, r_psr, r_pl = t.rho, t.psl, t.psr, t.pl
        else:
            l_rho, l_psl, l_psr, l_pr = t.rho, t.psl, t.psr, t.pr
            r_rho, r_psl, r_psr, r_pl = rho, psl, psr, pl
        new_rho = l_rho + r_rho
        stop = (_uturn(new_rho, l_psl, r_psr) or _uturn(l_rho + r_pl, l_psl, r_psl)
                or _uturn(l_pr + r_rho, l_psr, r_psr))
        if v > 0:
            xr, pr, gr, psr = t.xr, t.pr, t.gr, t.psr
        else:
            xl, pl, gl, psl = t.xl, t.pl, t.gl, t.psl
        rho = new_rho
        logw = np.logaddexp(logw, t.logw)
        if stop:
            break
    return xs, lps, gs, acc / max(n_acc, 1), div


def nuts(target, x0, rng, warmup=600, n=2000, delta=0.8, max_depth=10, return_metric=False):
    f = Counter(target)
    x = x0.copy()
    lp, g = f(x)
    minv = np.ones(x.size)
    eps = find_eps(f, x, minv, rng)
    da = DualAveraging(eps, delta)
    # Stan-style windows for 600 warm-up iterations: 75 fast, slow windows 25/50/100/300, 50 fast.
    ends, start, w = [], 75, 25
    while start + w <= warmup - 50:
        nxt = start + w
        if nxt + 2 * w > warmup - 50:
            nxt = warmup - 50
        ends.append(nxt)
        start, w = nxt, 2 * w
    buf, out, divs = [], [], 0
    for it in range(warmup + n):
        if it == warmup:
            f.n, eps = 0, da.final
        x, lp, g, a, div = nuts_step(f, x, lp, g, eps, minv, rng, max_depth)
        if it < warmup:
            eps = da.update(a)
            if 75 <= it < warmup - 50:
                buf.append(x.copy())
            if it + 1 in ends:
                b = np.array(buf)
                k = len(b)
                minv = (k / (k + 5)) * b.var(0) + 1e-3 * (5 / (k + 5))
                buf = []
                eps = find_eps(f, x, minv, rng)
                da = DualAveraging(eps, delta)
        else:
            out.append(x.copy())
            divs += div
    res = (np.array(out), f.n)
    return (res, minv, eps, divs) if return_metric else res


# --- MCLMC -------------------------------------------------------------------------------------
def _esh_u(u, g, eps, d):
    gn = np.linalg.norm(g)
    if gn == 0:
        return u, 0.0
    e = g / gn
    ue = float(u @ e)
    delta = eps * gn / (d - 1)
    zeta = math.exp(-delta)
    uu = e * (1 - zeta) * (1 + zeta + ue * (1 - zeta)) + 2 * zeta * u
    uu /= np.linalg.norm(uu)
    dk = delta - math.log(2) + math.log(1 + ue + (1 - ue) * zeta ** 2)
    return uu, dk * (d - 1)


def mclmc(target, x0, rng, n=20000, thin=10, tune_steps=3000, energy_var=5e-4):
    """Unadjusted microcanonical Langevin with a diagonal preconditioner from a short NUTS run."""
    d = target.dim
    (pre, _), minv, _, _ = nuts(target, x0, rng, warmup=300, n=200, return_metric=True)
    s = np.sqrt(minv)                                         # preconditioning scales
    f0 = Counter(target)

    def f(y):
        lp, g = f0(s * y)
        return lp, s * g
    y = pre[-1] / s
    u = rng.normal(size=d)
    u /= np.linalg.norm(u)
    L = 0.5 * math.sqrt(d)
    lp, g = f(y)
    eps = 0.5 * math.sqrt(d)
    out = []
    xi_w, xi_x = 0.0, 0.0
    for it in range(tune_steps + n):
        if it == tune_steps:
            f0.n = 0
        u, k1 = _esh_u(u, g, eps / 2, d)
        y = y + eps * u
        lp1, g = f(y)
        u, k2 = _esh_u(u, g, eps / 2, d)
        de = (k1 + k2) - (lp1 - lp)                          # energy error of this step
        lp = lp1
        nu = math.sqrt((math.exp(2 * eps / L) - 1) / d)
        u = u + nu * rng.normal(size=d)
        u /= np.linalg.norm(u)
        if it < tune_steps:
            if not np.isfinite(de):
                eps *= 0.5
                continue
            xi = de ** 2 / (d * energy_var) + 1e-8          # Robnik et al.: aim at Var[dE]/d = energy_var
            w = math.exp(-0.5 * (math.log(xi) / 6.0) ** 2)
            xi_x = 0.95 * xi_x + w * xi / eps ** 6
            xi_w = 0.95 * xi_w + w
            eps = (xi_x / xi_w) ** (-1 / 6)
        elif (it - tune_steps) % thin == thin - 1:
            out.append(s * y)
    return np.array(out), f0.n


SAMPLERS = {"RWM": rwm, "MALA": mala, "HMC": hmc, "RHMC": rhmc, "GHMC": ghmc, "NUTS": nuts, "MCLMC": mclmc}
