# hmc-samplers-benchmark

Seven MCMC samplers (RWM, MALA, HMC, randomised HMC, generalised HMC, NUTS, MCLMC) on five
targets (rotated 50-d Gaussian, banana, Bayesian logistic regression, non-centred eight
schools, Neal's funnel), scored by minimum ESS per 1000 gradient evaluations, split-R̂ and
standardised moment errors.

> Code written in 2026; results below are compared with the published figures. It covers the
> benchmark of chapter 11 (Table 11.1) of my ETH Zürich thesis on Hamiltonian Monte Carlo,
> following the method in section 11.1. Where the two disagree, the disagreement is reported and the thesis
> text is corrected. The other experiments of the thesis (chapters 2–10: integrators, BNNs,
> GPs, bandits, Tables 6.1 and 11.2) are **not** included.

Pure NumPy, no autodiff, no compiled kernels. Every gradient is hand-written and tested
against finite differences. Wall-clock times are not representative; efficiency is per gradient.

## Run it

```bash
pip install -e ".[dev]"
pytest -q                          # 11 tests, ~5 s
python -m hmcbench.benchmark       # Table 11.1, ~3 min on 2 cores -> results/benchmark.json
python -m hmcbench.seeds           # seed sensitivity, ~5 min -> results/seed_sensitivity.json
```

## Protocol (thesis §11.1)

| Sampler | Warm-up / sampling | Tuning |
|---|---|---|
| RWM | 3000 / 10 000, thin 5 | Robbins–Monro to acceptance 0.234 |
| MALA | 1200 / 4000, thin 2 | dual averaging to 0.574 |
| HMC | 600 / 2000 | L = 10, ±20 % step jitter, dual averaging to 0.8, identity metric |
| RHMC | 600 / 2000 | as HMC, L ~ Geometric(mean 10) |
| GHMC | 3000 / 20 000, thin 10 | one leapfrog step, partial refresh α = 0.95, acceptance 0.9 |
| NUTS | 600 / 2000 | multinomial, generalised U-turn, biased progressive sampling, Stan windows, diagonal metric, depth 10 |
| MCLMC | NUTS pre-run / 20 000, thin 10 | diagonal preconditioner, L = 0.5√d, step from Var[ΔE]/d = 5·10⁻⁴ |

Four chains from N(0, 0.5² I), 2000 retained draws each, seed 2026. Gradients are counted
during sampling only (density evaluations for RWM). A run is **unreliable** (`*`) if
R̂ > 1.05 or a standardised mean or s.d. error exceeds 0.3. Reference moments are exact for
the Gaussian, banana and funnel, and come from long NUTS runs for the logistic (4 × 4000) and
eight-schools (4 × 10 000) targets.

## Reproducibility report: Table 11.1, thesis vs. this code

| Target | Sampler | ESS/kgrad (thesis → 2026) | R̂ max (thesis → 2026) | Gradients (thesis → 2026) | Reliable? (thesis / 2026) |
|---|---|---|---|---|---|
| Gaussian-50 | RWM | 0.21* → 0.12* | 1.427 → 1.562 | 40k → 40k | ✗ / ✗ |
| Gaussian-50 | MALA | 1.96* → 2.44* | 1.096 → 1.073 | 16k → 16k | ✗ / ✗ |
| Gaussian-50 | HMC | 29.88 → 29.79 | 1.003 → 1.002 | 80k → 80k | ✓ / ✓ |
| Gaussian-50 | RHMC | 29.19 → 28.53 | 1.003 → 1.002 | 79k → 81k | ✓ / ✓ |
| Gaussian-50 | GHMC | 17.77 → 19.35 | 1.007 → 1.005 | 80k → 80k | ✓ / ✓ |
| Gaussian-50 | NUTS | 24.18 → 28.49 | 1.001 → 1.001 | 275k → 257k | ✓ / ✓ |
| Gaussian-50 | MCLMC | 7.52 → 11.92 | 1.009 → 1.013 | 80k → 80k | ✓ / ✓ |
| Banana-2 | RWM | 8.39 → 7.77 | 1.012 → 1.022 | 40k → 40k | ✓ / ✓ |
| Banana-2 | MALA | 9.37* → 7.68* | 1.018 → 1.032 | 16k → 16k | ✗ / ✗ |
| Banana-2 | HMC | 0.10* → 6.74 | 1.444 → 1.005 | 80k → 80k | ✗ / ✓ **differs** |
| Banana-2 | RHMC | 10.95* → 7.75 | 1.007 → 1.004 | 79k → 76k | ✗ / ✓ **differs** |
| Banana-2 | GHMC | 6.59 → 1.11 | 1.009 → 1.041 | 80k → 80k | ✓ / ✓ |
| Banana-2 | NUTS | 3.46 → 1.14 | 1.014 → 1.046 | 84k → 75k | ✓ / ✓ |
| Banana-2 | MCLMC | 4.12 → 6.55 | 1.011 → 1.012 | 80k → 80k | ✓ / ✓ |
| Logistic-31 | RWM | 0.55* → 0.59* | 1.125 → 1.115 | 40k → 40k | ✗ / ✗ |
| Logistic-31 | MALA | 1.19* → 3.50* | 1.136 → 1.078 | 16k → 16k | ✗ / ✗ |
| Logistic-31 | HMC | 39.40 → 37.89 | 1.001 → 1.001 | 80k → 80k | ✓ / ✓ |
| Logistic-31 | RHMC | 30.45 → 32.60 | 1.002 → 1.002 | 81k → 79k | ✓ / ✓ |
| Logistic-31 | GHMC | 28.65 → 24.32 | 1.003 → 1.002 | 80k → 80k | ✓ / ✓ |
| Logistic-31 | NUTS | 29.69 → 29.58 | 1.000 → 1.000 | 244k → 246k | ✓ / ✓ |
| Logistic-31 | MCLMC | 9.76 → 13.34 | 1.009 → 1.008 | 80k → 80k | ✓ / ✓ |
| 8Schools-NCP | RWM | 2.62 → 2.83 | 1.034 → 1.024 | 40k → 40k | ✓ / ✓ |
| 8Schools-NCP | MALA | 15.45 → 16.15 | 1.012 → 1.004 | 16k → 16k | ✓ / ✓ |
| 8Schools-NCP | HMC | 43.04 → 40.88 | 1.001 → 1.001 | 80k → 80k | ✓ / ✓ |
| 8Schools-NCP | RHMC | 32.32 → 30.96 | 1.001 → 1.001 | 79k → 80k | ✓ / ✓ |
| 8Schools-NCP | GHMC | 53.13 → 49.97 | 1.001 → 1.001 | 80k → 80k | ✓ / ✓ |
| 8Schools-NCP | NUTS | 54.68 → 52.84 | 1.000 → 1.000 | 69k → 64k | ✓ / ✓ |
| 8Schools-NCP | MCLMC | 31.16 → 29.89 | 1.002 → 1.003 | 80k → 80k | ✓ / ✓ |
| Funnel-10 | RWM | 0.10* → 0.49* | 1.901 → 1.190 | 40k → 40k | ✗ / ✗ |
| Funnel-10 | MALA | 0.61* → 1.35* | 1.274 → 1.149 | 16k → 16k | ✗ / ✗ |
| Funnel-10 | HMC | 1.60* → 0.69* | 1.045 → 1.070 | 80k → 80k | ✗ / ✗ |
| Funnel-10 | RHMC | 0.20* → 0.19* | 1.228 → 1.168 | 78k → 80k | ✗ / ✗ |
| Funnel-10 | GHMC | 0.37* → 0.72* | 1.104 → 1.083 | 80k → 80k | ✗ / ✗ |
| Funnel-10 | NUTS | 0.31* → 0.53* | 1.036 → 1.033 | 292k → 238k | ✗ / ✗ |
| Funnel-10 | MCLMC | 0.06* → 0.21* | 1.352 → 1.152 | 80k → 80k | ✗ / ✗ |

**The reliability verdict agrees on 33 of 35 configurations.** All but two of the claims in §11.2
hold (✗ below).

| Thesis claim (§11.2) | 2026 result | Verdict |
|---|---|---|
| Hamiltonian samplers are 1–2 orders of magnitude more efficient than RWM/MALA on the smooth targets, and RWM/MALA do not converge on Gaussian/logistic | 29.8 vs 0.12 / 2.4 on Gaussian; RWM/MALA flagged on both | ✓ holds |
| Static HMC (L = 10) is the most efficient on Gaussian and logistic; RHMC and NUTS within ~25 % | HMC best on both; RHMC −4 % / −14 %, NUTS −4 % / −22 % | ✓ holds |
| NUTS uses ~3× the gradients of HMC on these targets | 257k vs 80k on Gaussian, 246k vs 80k on logistic | ✓ holds (3.1–3.2×) |
| NUTS has "ESS larger than the number of draws on the Gaussian" (antithetic behaviour) | min ESS 7323 for 8000 draws (thesis table: 6658) | ✗ not supported, by either table |
| On eight schools, NUTS and GHMC are the most efficient | NUTS 52.8, GHMC 50.0, HMC 40.9 | ✓ holds |
| MCLMC is reliable everywhere except the funnel, but 2–4× less efficient than the best | reliable on 4/5; 1.8–2.8× less efficient | ✓ holds (range is 2–3×) |
| Funnel-10 defeats all seven samplers | 7/7 flagged at seed 2026; NUTS flagged in 19/20 seeds | ✓ holds |
| **On Banana-2, static HMC "failed entirely (R̂ = 1.44)" whereas NUTS "remained reliable with no tuning"** | At seed 2026 HMC and RHMC are reliable. Over 20 seeds: HMC fails 2/20, **NUTS fails 3/20**, RHMC 1/20, GHMC 4/20, MCLMC 0/20 | **✗ does not hold.** The thesis result was one unlucky seed; it is not evidence that NUTS is more robust on this target |

Seed sensitivity on Banana-2 (20 seeds, 4 chains each, `results/seed_sensitivity.json`):

| Sampler | Unreliable runs | Median ESS/kgrad |
|---|---|---|
| RWM | 2 / 20 | 6.48 |
| MALA | 20 / 20 | 2.82 |
| HMC | 2 / 20 | 3.81 |
| RHMC | 1 / 20 | 4.99 |
| GHMC | 4 / 20 | 1.40 |
| NUTS | 3 / 20 | 6.02 |
| MCLMC | 0 / 20 | 5.34 |

On this two-dimensional target, single-seed ESS values vary by a factor of 3–6. The exact
Banana-2 numbers in Table 11.1 should therefore be read as one draw from a wide distribution.

### Corrections to the thesis

1. **§11.2, "Static, randomised…" paragraph, and R1 in §12.2.** Replace the Banana-2 sentence
   with: *"On Banana-2, single runs are seed-sensitive: over 20 seeds, static HMC was unreliable
   in 2 and NUTS in 3. The robustness argument for NUTS rests on the absence of a path-length
   parameter to tune, not on this target."* R1 should stop citing Banana-2 as evidence.
2. **§11.2, same paragraph.** Delete "(note its ESS larger than the number of draws on the
   Gaussian, a sign of antithetic behaviour)": Table 11.1 itself gives 6658 for 8000 draws.
3. **§11.2, microcanonical paragraph.** "two to four times less efficient" → "about two to
   three times less efficient".
4. **Appendix B.4.** "The source code accompanies this thesis" → link to this repository
   (chapter 11 only).

## Layout

```
src/hmcbench/targets.py       five targets with analytic log-density gradients
src/hmcbench/samplers.py      seven samplers, gradient counting
src/hmcbench/diagnostics.py   multi-chain ESS (Geyer IMS), split-R̂, summary + flag
src/hmcbench/benchmark.py     Table 11.1
src/hmcbench/seeds.py         seed sensitivity
src/hmcbench/thesis_table_11_1.json   published values, for the comparison
```

## Licence

MIT. Thesis: Pablo Aguilera Aguilar, *Hamiltonian Monte Carlo* (ETH Zürich).
