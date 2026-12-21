"""Run seven samplers on five targets (thesis, chapter 11) and write results/benchmark.json.

Four chains per configuration, initialised from N(0, 0.5^2 I); 2000 retained
draws per chain. Reference moments for Logistic-31 and 8Schools-NCP come from
long NUTS runs (cached in results/reference_*.npz).
"""

from __future__ import annotations

import json
import sys
import time
import warnings
import zlib
from pathlib import Path

import numpy as np

from .diagnostics import summarize
from .samplers import SAMPLERS, nuts
from .targets import all_targets

THESIS = json.loads((Path(__file__).parent / "thesis_table_11_1.json").read_text())


def reference(target, draws_per_chain: int, out: Path, seed: int = 99) -> None:
    path = out / f"reference_{target.name}.npz"
    if path.exists():
        z = np.load(path)
        target.ref_mean, target.ref_sd = z["mean"], z["sd"]
        return
    rng = np.random.default_rng(seed)
    chains = [nuts(target, rng.normal(0, 0.5, target.dim), rng, warmup=1000, n=draws_per_chain)[0] for _ in range(4)]
    flat = np.concatenate(chains)
    target.ref_mean, target.ref_sd = flat.mean(0), flat.std(0)
    np.savez(path, mean=target.ref_mean, sd=target.ref_sd)


def run(out_dir: str = "results", seed: int = 2026, only: list[str] | None = None) -> dict:
    warnings.filterwarnings("ignore")  # overflow in rejected far-out proposals is expected
    out = Path(out_dir)
    out.mkdir(exist_ok=True)
    results = {}
    for t in all_targets():
        if t.name == "Logistic-31":
            reference(t, 4000, out)
        if t.name == "8Schools-NCP":
            reference(t, 10000, out)
        for name, sampler in SAMPLERS.items():
            if only and name not in only:
                continue
            rng = np.random.default_rng([seed, zlib.crc32(t.name.encode()), zlib.crc32(name.encode())])
            t0 = time.time()
            chains, grads = [], 0
            for _ in range(4):
                d, g = sampler(t, rng.normal(0, 0.5, t.dim), rng)
                chains.append(d[-2000:])
                grads += g
            s = summarize(np.array(chains), t.ref_mean, t.ref_sd, grads)
            s["seconds"] = round(time.time() - t0, 1)
            s["thesis"] = THESIS[t.name][name]
            results.setdefault(t.name, {})[name] = s
            print(f"{t.name:13s} {name:6s} ESS/kgrad {s['ess_per_kgrad']:7.2f}{'*' if s['unreliable'] else ' '} "
                  f"(thesis {s['thesis'][0]:6.2f}{'*' if s['thesis'][5] else ' '})  Rhat {s['rhat_max']:.3f}  "
                  f"mean {s['mean_err']:.2f} sd {s['sd_err']:.2f}  grads {grads/1000:.0f}k  {s['seconds']}s", flush=True)
    (out / "benchmark.json").write_text(json.dumps(results, indent=1, default=float))
    return results


if __name__ == "__main__":
    run(only=sys.argv[1:] or None)
