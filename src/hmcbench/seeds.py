"""Seed sensitivity for the configurations whose reliability differs from the thesis."""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np

from .diagnostics import summarize
from .samplers import SAMPLERS
from .targets import banana2, funnel10

CASES = [("Banana-2", s) for s in ("RWM", "MALA", "HMC", "RHMC", "GHMC", "NUTS", "MCLMC")] + [("Funnel-10", "NUTS")]


def run(seeds: int = 20, out_dir: str = "results") -> dict:
    warnings.filterwarnings("ignore")
    targets = {"Banana-2": banana2(), "Funnel-10": funnel10()}
    res = {}
    for tname, sname in CASES:
        t, flags, eff = targets[tname], [], []
        for s in range(seeds):
            rng = np.random.default_rng([7, s])
            chains, grads = [], 0
            for _ in range(4):
                d, g = SAMPLERS[sname](t, rng.normal(0, 0.5, t.dim), rng)
                chains.append(d[-2000:])
                grads += g
            m = summarize(np.array(chains), t.ref_mean, t.ref_sd, grads)
            flags.append(m["unreliable"])
            eff.append(m["ess_per_kgrad"])
        res[f"{tname} {sname}"] = {"seeds": seeds, "unreliable_runs": int(sum(flags)),
                                   "ess_per_kgrad_median": float(np.median(eff))}
        print(tname, sname, res[f"{tname} {sname}"], flush=True)
    Path(out_dir, "seed_sensitivity.json").write_text(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    run()
