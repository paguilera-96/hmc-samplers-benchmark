"""Multi-chain diagnostics: split-R-hat and ESS with Geyer's initial monotone sequence (Stan style)."""

from __future__ import annotations

import numpy as np


def _autocov(x: np.ndarray) -> np.ndarray:
    n = len(x)
    f = np.fft.rfft(x - x.mean(), n=2 * n)
    ac = np.fft.irfft(f * np.conj(f))[:n] / n
    return ac


def ess(chains: np.ndarray) -> float:
    """chains: (m, n) draws of one scalar. Multi-chain ESS (Geyer initial monotone sequence)."""
    m, n = chains.shape
    acov = np.array([_autocov(c) for c in chains])
    chain_var = acov[:, 0] * n / (n - 1)
    mean_var = chain_var.mean()
    var_plus = mean_var * (n - 1) / n
    if m > 1:
        var_plus += chains.mean(1).var(ddof=1)
    if var_plus <= 0:
        return float(m * n)
    rho = 1 - (mean_var - acov.mean(0)) / var_plus
    rho[0] = 1.0
    t, pairs = 0, []
    while t + 1 < n:
        s = rho[t] + rho[t + 1]
        if s < 0:
            break
        pairs.append(s)
        t += 2
    pairs = np.minimum.accumulate(np.array(pairs)) if pairs else np.array([1.0])
    tau = -1 + 2 * pairs.sum()
    return float(m * n / max(tau, 1.0 / np.log10(m * n)))


def split_rhat(chains: np.ndarray) -> float:
    m, n = chains.shape
    half = n // 2
    sp = np.concatenate([chains[:, :half], chains[:, half:2 * half]])
    w = sp.var(axis=1, ddof=1).mean()
    b = half * sp.mean(1).var(ddof=1)
    var = (half - 1) / half * w + b / half
    return float(np.sqrt(var / w)) if w > 0 else np.inf


def summarize(draws: np.ndarray, ref_mean: np.ndarray, ref_sd: np.ndarray, grads: int) -> dict:
    """draws: (chains, draws, dim)."""
    d = draws.shape[2]
    e = np.array([ess(draws[:, :, i]) for i in range(d)])
    r = np.array([split_rhat(draws[:, :, i]) for i in range(d)])
    flat = draws.reshape(-1, d)
    mean_err = np.max(np.abs(flat.mean(0) - ref_mean) / ref_sd)
    sd_err = np.max(np.abs(flat.std(0) - ref_sd) / ref_sd)
    flagged = bool(r.max() > 1.05 or mean_err > 0.3 or sd_err > 0.3)
    return {"ess_per_kgrad": 1000 * e.min() / grads, "min_ess": float(e.min()), "rhat_max": float(r.max()),
            "mean_err": float(mean_err), "sd_err": float(sd_err), "gradients": int(grads), "unreliable": flagged}
