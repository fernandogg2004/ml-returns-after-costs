"""deep_forecasting.md V1, V3, V4, V8 and the data layout."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch
from torch.func import functional_call

from project.models import deep_data as D
from project.models import deep_nets as N
from project.models.adapters import TARGET


def panel(months: int = 60, n: int = 12, seed: int = 0, signal: float = 0.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.MultiIndex.from_product(
        [pd.period_range("1970-01", periods=months, freq="M"), [f"I{k:02d}" for k in range(n)]],
        names=["month", "industry"],
    )
    df = pd.DataFrame({c: rng.uniform(-1, 1, len(idx)) for c in D.Z_COLS}, index=idx)
    df[D.D_COLS] = 0.0
    for c in D.X_COLS:
        df[c] = np.repeat(rng.normal(size=months), n)
    r = signal * np.sign(df["z_rev"]) * df["z_bm"] + rng.normal(0, 0.05, len(idx))
    df[TARGET] = r - r.groupby(level="month").transform("mean")
    return df


def test_build_masks_missing_rows_and_round_trips() -> None:
    df = panel(5, 6).drop(index=[(pd.Period("1970-02", "M"), "I03")])
    m = D.build(df)
    assert m.mask.sum() == len(df) and not m.mask[1, 3]
    pd.testing.assert_series_equal(m.to_series(m.y), df[TARGET], check_names=False)


def test_lemma_1_demeaning_a_forecast() -> None:
    m = D.build(panel(20, 9))
    mu = np.random.default_rng(1).normal(size=m.y.shape)
    lhs = m.mask.sum(1) * D.month_loss(m.y, mu, m.mask)
    rhs = m.mask.sum(1) * D.month_loss(m.y, D.demean(mu, m.mask), m.mask)
    np.testing.assert_allclose(lhs, rhs + 9 * mu.mean(1) ** 2, atol=1e-12)


def test_managed_portfolios_satisfy_the_normal_equations() -> None:
    m = D.build(panel(6, 20))
    zc, x = D.demean(m.z, m.mask), D.managed_portfolios(m)
    res = m.y - np.einsum("tnk,tk->tn", zc, x)
    np.testing.assert_allclose(np.einsum("tnk,tn->tk", zc, res), 0.0, atol=1e-12)


@pytest.mark.parametrize("depth,count", [(1, 577), (2, 1089), (3, 1217), (4, 1249), (5, 1257)])
def test_parameter_counts(depth: int, count: int) -> None:
    net = N.ReturnNet(N.PYRAMID[:depth])
    linear = [p for m in net.modules() if isinstance(m, torch.nn.Linear) for p in m.parameters()]
    assert sum(p.numel() for p in linear) == count


@pytest.mark.parametrize("kind,hidden,k", [("nn", (6, 4), 0), ("ca", (), 2), ("ca", (5,), 3)])
def test_gradients_match_central_differences(kind: str, hidden: tuple[int, ...], k: int) -> None:
    m = D.build(panel(8, 7, seed=3))
    t = N.tensors(m, D.Scale.of(m), True)
    b = N.Tensors(t.u.double(), t.mask, t.y.double(), t.xmp.double())
    torch.manual_seed(0)
    net = N.make(kind, hidden, k).double().eval()
    names = [n for n, _ in net.named_parameters()]
    params = [p.detach().clone().requires_grad_(True) for p in net.parameters()]

    class Call(torch.nn.Module):
        def __init__(self, ps: tuple[torch.Tensor, ...]) -> None:
            super().__init__()
            self.ps = dict(zip(names, ps, strict=True))

        def forward(self, batch: N.Tensors) -> torch.Tensor:
            out: torch.Tensor = functional_call(net, self.ps, (batch,))
            return out

    def f(*ps: torch.Tensor) -> torch.Tensor:
        return N.loss_fn(Call(ps), b)

    assert torch.autograd.gradcheck(f, tuple(params), eps=1e-6, atol=1e-8, rtol=1e-5)


def test_training_is_deterministic_and_output_is_demeaned() -> None:
    tr, va = D.build(panel(48, 10)), D.build(panel(24, 10, seed=9))
    sc = D.Scale.of(tr)
    a, b = N.tensors(tr, sc, True), N.tensors(va, sc, True)
    p = [N.predict(N.train("nn", (8,), 0, 1e-4, 1e-2, a, b, 5, 6).net, b) for _ in range(2)]
    np.testing.assert_array_equal(p[0], p[1])
    np.testing.assert_allclose(p[0].sum(1), 0.0, atol=1e-5)


def test_reconstruction_and_forecast_are_rotation_invariant() -> None:
    m = D.build(panel(30, 15))
    t = N.tensors(m, D.Scale.of(m), True)
    torch.manual_seed(1)
    net = N.Autoencoder((6,), 3).eval()
    beta, f = N.loadings(net, t), N.factors(net, t)
    a = np.random.default_rng(2).normal(size=(3, 3)) + 3 * np.eye(3)
    f2 = np.linalg.solve(a, f.T).T
    np.testing.assert_allclose(np.einsum("tnk,tk->tn", beta, f),
                               np.einsum("tnk,tk->tn", beta @ a, f2), atol=1e-10)  # fmt: skip
    np.testing.assert_allclose(beta @ f.mean(0), (beta @ a) @ f2.mean(0), atol=1e-10)


def ipca_loss(y: np.ndarray, zc: np.ndarray, k: int, iters: int = 400) -> float:
    """IPCA by alternating least squares: f_t given Gamma, then vec(Gamma) given f."""
    p = zc.shape[2]
    g = np.linalg.qr(np.random.default_rng(0).normal(size=(p, k)))[0]
    for _ in range(iters):
        f = np.array([np.linalg.lstsq(z @ g, r, rcond=None)[0] for z, r in zip(zc, y, strict=True)])
        x = np.concatenate([np.kron(z, ft[None, :]) for z, ft in zip(zc, f, strict=True)])
        g = np.linalg.lstsq(x, y.ravel(), rcond=None)[0].reshape(p, k)
    f = np.array([np.linalg.lstsq(z @ g, r, rcond=None)[0] for z, r in zip(zc, y, strict=True)])
    return float(np.mean((y - np.einsum("tnk,tk->tn", zc @ g, f)) ** 2))


def ca0_loss(t: N.Tensors, k: int, steps: int = 4000) -> float:
    torch.manual_seed(0)
    net = N.Autoencoder((), k).double()
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    for _ in range(steps):
        opt.zero_grad()
        loss = N.loss_fn(net, t)
        torch.autograd.backward(loss)
        opt.step()
    return float(loss.detach())


@pytest.mark.parametrize("constant", [True, False])
def test_proposition_2_ca0_against_ipca(constant: bool) -> None:
    """Equal minimized loss when S_t is constant; CA0 is never below IPCA in general."""
    df = panel(60, 25, seed=4)
    m = D.build(df)
    z = np.broadcast_to(m.z[:1], m.z.shape).copy() if constant else m.z
    rng = np.random.default_rng(5)
    zc = D.demean(z, m.mask)
    f = rng.normal(size=(60, 2)) * [2.0, 1.0]
    y = np.einsum("tnk,tk->tn", zc @ rng.normal(size=(8, 2)), f)
    y = y + D.demean(rng.normal(size=y.shape), m.mask)
    m = D.Months(z, m.d, m.x, y, m.mask, m.row, m.index)
    sc = D.Scale(1.0, np.zeros(3), np.ones(3))
    t = N.tensors(m, sc, True)
    t = N.Tensors(t.u.double(), t.mask, t.y.double(), t.xmp.double())
    ca, ip = ca0_loss(t, 2), ipca_loss(y, zc, 2)
    assert ca >= ip * (1 - 1e-6)
    if constant:
        assert ca <= ip * 1.01


def test_ca0_with_identity_characteristics_is_pca() -> None:
    """Z = I: the best rank-K reconstruction is the uncentred principal subspace.
    Eight 'industries' equal the eight characteristics; demeaned returns have rank 7."""
    rng = np.random.default_rng(6)
    y = rng.normal(size=(80, 8)) @ np.diag([4, 3, 1, 1, 0.5, 0.5, 0.3, 0.3])
    y -= y.mean(1, keepdims=True)
    mask = np.ones((80, 8), dtype=bool)
    m = D.Months(np.broadcast_to(np.eye(8), (80, 8, 8)).copy(), np.zeros((80, 8, 5)),
                 np.zeros((80, 3)), y, mask, np.zeros((0, 2), dtype=int),
                 pd.MultiIndex.from_arrays([[], []]))  # fmt: skip
    t = N.tensors(m, D.Scale(1.0, np.zeros(3), np.ones(3)), True)
    t = N.Tensors(t.u.double(), t.mask, t.y.double(), t.xmp.double())
    sv = np.linalg.svd(y, compute_uv=False)
    pca = float((sv[2:] ** 2).sum() / y.size)
    assert pca * (1 - 1e-6) <= ca0_loss(t, 2) <= pca * 1.01
