"""H3 networks and training (h3_deep_volatility.md §4; V1 for the TCN, V4, V5)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from project.risk import deep_models as M
from project.risk.deep_data import Samples


def fake(n: int, seed: int, length: int = 20) -> Samples:
    """Windows whose last |z| drives next-month variance, so there is something to learn."""
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n, length))
    x = np.stack([z, np.abs(z)], axis=2).astype(np.float32)
    s2 = rng.uniform(1e-4, 4e-4, n)
    n_next = np.full(n, 21.0)
    u_true = np.exp(1.5 * (np.abs(z[:, -3:]).mean(1) - 0.8))
    rv = n_next * s2 * u_true * rng.chisquare(100, n) / 100
    return Samples(pd.PeriodIndex(["2000-01"] * n, freq="M"), np.array(["A"] * n), x, s2,
                   n_next, rv)  # fmt: skip


def test_qlike_g_matches_the_qlike_formula() -> None:
    g, u = torch.tensor([0.0, 0.5, -1.0]), torch.tensor([1.0, 2.0, 0.3])
    h_over_rv = torch.exp(g) / u
    ref = (1 / h_over_rv - torch.log(1 / h_over_rv) - 1).mean()
    assert float(M.qlike_g(g, u)) == pytest.approx(float(ref))
    assert float(M.qlike_g(torch.log(u), u)) == pytest.approx(0.0, abs=1e-7)  # minimum at h = RV


@pytest.mark.parametrize("kind", ["lstm", "tcn"])
def test_v5_gradients_against_finite_differences(kind: str) -> None:
    torch.manual_seed(0)
    net = M.make(kind, 4).double()
    s = fake(8, 0, length=12)
    x, u = torch.from_numpy(s.x).double(), torch.from_numpy(M.ratio(s))

    def loss(*params: torch.Tensor) -> torch.Tensor:
        state = dict(zip([k for k, _ in net.named_parameters()], params, strict=True))
        g = torch.func.functional_call(net, state, (x,))
        return M.qlike_g(g, u)

    params = tuple(p.detach().clone().requires_grad_(True) for p in net.parameters())
    assert torch.autograd.gradcheck(loss, params, eps=1e-6, atol=1e-5)


def test_v1_tcn_is_causal_within_the_window() -> None:
    torch.manual_seed(0)
    net = M.TCNNet(8)
    x = torch.randn(3, 40, 2)
    y = x.clone()
    y[:, 25:] += 10.0  # change only steps >= 25
    with torch.no_grad():
        a, b = net.features(x), net.features(y)
    assert torch.equal(a[:, :, :25], b[:, :, :25]) and not torch.equal(a[:, :, 25:], b[:, :, 25:])


def test_parameter_counts() -> None:
    count = {(k, h): sum(p.numel() for p in M.make(k, h).parameters())
             for k in ("lstm", "tcn") for h in (16, 32)}  # fmt: skip
    assert count == {("lstm", 16): 1297, ("lstm", 32): 4641,
                     ("tcn", 16): 8801, ("tcn", 32): 34497}  # fmt: skip


@pytest.mark.parametrize("kind", ["lstm", "tcn"])
def test_v4_training_is_deterministic_and_learns(kind: str) -> None:
    tr, va = fake(2000, 1), fake(500, 2)
    f1 = M.train(kind, 8, tr, va, seed=3, max_epochs=12, patience=4)
    f2 = M.train(kind, 8, tr, va, seed=3, max_epochs=12, patience=4)
    assert f1.best_epoch == f2.best_epoch and f1.val_qlike == f2.val_qlike
    assert all(torch.equal(f1.state[k], f2.state[k]) for k in f1.state)
    # better than the constant forecast h = n s2 (g = 0)
    u = torch.from_numpy(M.ratio(va)).float()
    assert f1.val_qlike < float(M.qlike_g(torch.zeros_like(u), u))


def test_ensemble_is_the_geometric_mean() -> None:
    s = fake(4, 5)
    g = np.array([[0.1, 0.2, 0.0, -0.3], [0.3, 0.0, 0.2, -0.1]])
    h = M.forecast(g, s)
    h1, h2 = s.n_next * s.s2 * np.exp(g[0]), s.n_next * s.s2 * np.exp(g[1])
    assert np.allclose(h, np.sqrt(h1 * h2))
