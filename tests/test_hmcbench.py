import numpy as np
import pytest

from hmcbench.diagnostics import ess, split_rhat, summarize
from hmcbench.samplers import SAMPLERS, hmc, nuts
from hmcbench.targets import all_targets, banana2


@pytest.mark.parametrize("t", all_targets(), ids=lambda t: t.name)
def test_gradients_match_finite_differences(t):
    rng = np.random.default_rng(0)
    x = rng.normal(0, 0.3, t.dim)
    _, g = t.logp_grad(x)
    h = 1e-6
    fd = np.array([(t.logp_grad(x + h * e)[0] - t.logp_grad(x - h * e)[0]) / (2 * h) for e in np.eye(t.dim)])
    assert np.allclose(g, fd, rtol=1e-5, atol=1e-5)


def test_ess_and_rhat_on_iid_draws():
    rng = np.random.default_rng(1)
    c = rng.normal(size=(4, 2000))
    assert 6000 < ess(c) < 10000
    assert split_rhat(c) < 1.01
    shifted = c + np.array([[0], [0], [0], [3]])
    assert split_rhat(shifted) > 1.5


def test_ess_detects_autocorrelation():
    rng = np.random.default_rng(2)
    x = np.zeros((4, 4000))
    for t in range(1, 4000):
        x[:, t] = 0.95 * x[:, t - 1] + rng.normal(size=4)
    assert ess(x) < 600


@pytest.mark.parametrize("sampler", [hmc, nuts])
def test_hamiltonian_samplers_recover_banana_moments(sampler):
    t, rng = banana2(), np.random.default_rng(3)
    chains = [sampler(t, rng.normal(0, 0.5, 2), rng)[0][-2000:] for _ in range(4)]
    flat = np.concatenate(chains)
    assert np.all(np.abs(flat.mean(0) - t.ref_mean) / t.ref_sd < 0.3)


def test_every_sampler_runs_and_counts_gradients():
    t, rng = banana2(), np.random.default_rng(4)
    for name, s in SAMPLERS.items():
        d, g = s(t, rng.normal(0, 0.5, 2), rng)
        assert d.shape[1] == 2 and len(d) >= 2000 and g > 0, name
        assert np.isfinite(d).all(), name


def test_summary_flags_unconverged_runs():
    rng = np.random.default_rng(5)
    good = rng.normal(size=(4, 2000, 2))
    bad = good + np.array([0, 0, 0, 4]).reshape(4, 1, 1)
    assert not summarize(good, np.zeros(2), np.ones(2), 10_000)["unreliable"]
    assert summarize(bad, np.zeros(2), np.ones(2), 10_000)["unreliable"]
