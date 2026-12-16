"""NN1-NN5 and the conditional autoencoder: networks and training (deep_forecasting.md §2, §3).

Everything is in units of s, the training-block sd of the target, so losses and the L1 penalty
are dimensionless. Outputs are demeaned across each month (Lemma 1).
  ReturnNet      mu_t / s = M_t h(Z_t, d_t, x_t)
  Autoencoder    r_{t+1} / s = M_t beta(Z_t, d_t) W x_mp_{t+1} / s      (reconstruction)
Hidden layers: linear -> batch normalization -> ReLU (Ioffe & Szegedy 2015); linear output.
Training: Adam (Kingma & Ba 2015), batches of 12 whole months, L1 on weight matrices, early
stopping on the validation loss (patience 5, at most 100 epochs), best epoch kept.
One thread and deterministic algorithms: same seed, same machine, same result (V8).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from project.models.deep_data import Months, Scale, managed_portfolios

BATCH, MAX_EPOCHS, PATIENCE = 12, 100, 5
PYRAMID = (32, 16, 8, 4, 2)  # Gu, Kelly & Xiu (2020, §1.7): NNk uses the first k layers


@dataclass(frozen=True)
class Tensors:
    u: torch.Tensor  # (T, N, 16): Z, d, standardized x
    mask: torch.Tensor  # (T, N)
    y: torch.Tensor  # (T, N), target / s, 0 where masked
    xmp: torch.Tensor  # (T, 8), managed portfolios / s


def tensors(m: Months, sc: Scale, fitting: bool) -> Tensors:
    """fitting=True keeps only months and rows with a known label; False keeps every row."""
    ok = m.fit_mask if fitting else m.mask
    keep = ok.any(1)
    x = np.broadcast_to(((m.x - sc.x_mean) / sc.x_sd)[:, None, :], (*m.mask.shape, m.x.shape[1]))
    u = np.concatenate([m.z, m.d, x], axis=2)[keep]
    y = np.where(m.fit_mask, np.nan_to_num(m.y), 0.0)[keep] / sc.s
    f = torch.float32
    return Tensors(torch.tensor(u, dtype=f), torch.tensor(ok[keep]), torch.tensor(y, dtype=f),
                   torch.tensor(managed_portfolios(m)[keep] / sc.s, dtype=f))  # fmt: skip


class RowNet(nn.Module):
    """The same network applied to every industry, then demeaned within the month."""

    def __init__(self, n_in: int, hidden: tuple[int, ...], n_out: int) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        for h in hidden:
            layers += [nn.Linear(n_in, h), nn.BatchNorm1d(h), nn.ReLU()]
            n_in = h
        self.net = nn.Sequential(*layers, nn.Linear(n_in, n_out))

    def forward(self, u: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        rows = self.net(u[mask])  # batch normalization sees existing rows only
        full = u.new_zeros((*mask.shape, rows.shape[-1]))
        full[mask] = rows
        m = mask.unsqueeze(-1).to(u.dtype)
        out: torch.Tensor = (full - full.sum(1, keepdim=True) / m.sum(1, keepdim=True)) * m
        return out


class ReturnNet(nn.Module):
    def __init__(self, hidden: tuple[int, ...]) -> None:
        super().__init__()
        self.rows = RowNet(16, hidden, 1)

    def forward(self, b: Tensors) -> torch.Tensor:
        out: torch.Tensor = self.rows(b.u, b.mask).squeeze(-1)
        return out


class Autoencoder(nn.Module):
    def __init__(self, hidden: tuple[int, ...], k: int) -> None:
        super().__init__()
        self.rows = RowNet(13, hidden, k)  # loadings from Z and d only
        self.w = nn.Linear(8, k, bias=False)

    def beta(self, b: Tensors) -> torch.Tensor:
        out: torch.Tensor = self.rows(b.u[..., :13], b.mask)
        return out

    def forward(self, b: Tensors) -> torch.Tensor:
        return torch.einsum("tnk,tk->tn", self.beta(b), self.w(b.xmp))


def loss_fn(net: nn.Module, b: Tensors) -> torch.Tensor:
    """Mean over months of the cross-sectional mean squared error, in units of s^2."""
    sq = (b.y - net(b)) ** 2 * b.mask
    out: torch.Tensor = (sq.sum(1) / b.mask.sum(1)).mean()
    return out


def l1(net: nn.Module) -> torch.Tensor:
    """Sum of |weights| over weight matrices (no biases, no batch-normalization parameters)."""
    return torch.stack([p.abs().sum() for p in net.parameters() if p.ndim == 2]).sum()


def make(kind: str, hidden: tuple[int, ...], k: int = 0) -> nn.Module:
    return ReturnNet(hidden) if kind == "nn" else Autoencoder(hidden, k)


@dataclass(frozen=True)
class Fit:
    net: nn.Module
    val_loss: float
    best_epoch: int


def train(kind: str, hidden: tuple[int, ...], k: int, kappa: float, lr: float, tr: Tensors,
          va: Tensors, seed: int, max_epochs: int = MAX_EPOCHS, patience: int = PATIENCE,
          ) -> Fit:  # fmt: skip
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net = make(kind, hidden, k)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    gen = torch.Generator().manual_seed(seed)
    best, best_ep, state = float("inf"), -1, copy.deepcopy(net.state_dict())
    for ep in range(max_epochs):
        net.train()
        for i in torch.split(torch.randperm(len(tr.y), generator=gen), BATCH):
            batch = Tensors(tr.u[i], tr.mask[i], tr.y[i], tr.xmp[i])
            opt.zero_grad()
            torch.autograd.backward(loss_fn(net, batch) + kappa * l1(net))
            opt.step()
        net.eval()
        with torch.no_grad():
            v = float(loss_fn(net, va))
        if v < best:
            best, best_ep, state = v, ep, copy.deepcopy(net.state_dict())
        elif ep - best_ep >= patience:
            break
    if best_ep < 0:
        raise RuntimeError("training diverged: the validation loss was never finite")
    net.load_state_dict(state)
    net.eval()
    return Fit(net, best, best_ep)


def predict(net: nn.Module, b: Tensors) -> np.ndarray:
    """Demeaned output in units of s, (T, N)."""
    with torch.no_grad():
        out: np.ndarray = net(b).double().numpy()
    return out


def loadings(net: nn.Module, b: Tensors) -> np.ndarray:
    assert isinstance(net, Autoencoder)
    with torch.no_grad():
        out: np.ndarray = net.beta(b).double().numpy()
    return out


def factors(net: nn.Module, b: Tensors) -> np.ndarray:
    """f_{t+1} = W x_mp_{t+1} in units of s, (T, K). Contains month t + 1 returns."""
    assert isinstance(net, Autoencoder)
    with torch.no_grad():
        out: np.ndarray = net.w(b.xmp).double().numpy()
    return out
