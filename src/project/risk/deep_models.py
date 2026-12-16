"""LSTM and TCN variance models and their QLIKE training (h3_deep_volatility.md §4).

A network maps the scaled window X_{i,t} (L x 2) to g = clip(raw, -5, 5); the forecast is
h_{i,t+1|t} = n_{t+1} s2_{i,t} exp(g). With u = RV_{t+1} / (n_{t+1} s2_{i,t}),
  QLIKE(RV, h) = u exp(-g) + g - ln u - 1,
so the loss depends on the data only through u (dimensionless) and training is scale-free.

- LSTM: Hochreiter & Schmidhuber (1997); one layer, last hidden state -> linear head.
- TCN: Bai, Kolter & Koltun (2018); residual blocks of two causal dilated convolutions
  (kernel 3, dilations 1..32, left zero-padding only), ReLU; last time step -> linear head.
  Receptive field 1 + 2 (3 - 1)(1 + 2 + ... + 32) = 253 >= L = 126.
- Training: Adam (lr 1e-3), batch 256, gradient norm clipped at 1, at most 200 epochs, early
  stopping on validation QLIKE with patience 20, best epoch kept. Deterministic on CPU:
  fixed seed, one thread, deterministic algorithms (V4).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from project.risk.deep_data import Samples

G_CLIP = 5.0
MAX_EPOCHS, PATIENCE, BATCH, LR = 200, 20, 256, 1e-3


class LSTMNet(nn.Module):
    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.rnn = nn.LSTM(2, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.rnn(x)  # (B, L, H)
        g: torch.Tensor = self.head(out[:, -1]).squeeze(-1).clamp(-G_CLIP, G_CLIP)
        return g


class CausalBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, dilation: int) -> None:
        super().__init__()
        self.pad = 2 * dilation  # (kernel - 1) * dilation, on the left only
        self.c1 = nn.Conv1d(c_in, c_out, 3, dilation=dilation)
        self.c2 = nn.Conv1d(c_out, c_out, 3, dilation=dilation)
        self.skip = nn.Conv1d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (B, C, L)
        y = torch.relu(self.c1(nn.functional.pad(x, (self.pad, 0))))
        y = torch.relu(self.c2(nn.functional.pad(y, (self.pad, 0))))
        return torch.relu(y + self.skip(x))


class TCNNet(nn.Module):
    def __init__(self, hidden: int) -> None:
        super().__init__()
        dil = [1, 2, 4, 8, 16, 32]
        self.blocks = nn.Sequential(
            *[CausalBlock(2 if k == 0 else hidden, hidden, d) for k, d in enumerate(dil)]
        )
        self.head = nn.Linear(hidden, 1)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        """Per-time-step features (B, H, L); step k depends on inputs 0..k only (V1)."""
        out: torch.Tensor = self.blocks(x.transpose(1, 2))
        return out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g: torch.Tensor = self.head(self.features(x)[:, :, -1]).squeeze(-1)
        return g.clamp(-G_CLIP, G_CLIP)


def make(kind: str, hidden: int) -> nn.Module:
    return {"lstm": LSTMNet, "tcn": TCNNet}[kind](hidden)


def qlike_g(g: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """Mean QLIKE in terms of g and u = RV / (n s2): u exp(-g) + g - ln u - 1."""
    return (u * torch.exp(-g) + g - torch.log(u) - 1.0).mean()


def ratio(s: Samples) -> np.ndarray:
    """u = RV_{t+1} / (n_{t+1} s2_t), the dimensionless target."""
    u: np.ndarray = s.rv_next / (s.n_next * s.s2)
    return u


def deterministic(seed: int) -> None:
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


@dataclass(frozen=True)
class Fit:
    state: dict[str, torch.Tensor]
    val_qlike: float
    best_epoch: int
    epochs_run: int


def train(kind: str, hidden: int, tr: Samples, va: Samples, seed: int,
          max_epochs: int = MAX_EPOCHS, patience: int = PATIENCE) -> Fit:  # fmt: skip
    """One seed. Rows with a non-finite or non-positive u are dropped (no target)."""
    deterministic(seed)
    net = make(kind, hidden)
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    keep_tr, keep_va = (
        np.isfinite(ratio(tr)) & (ratio(tr) > 0),
        np.isfinite(ratio(va)) & (ratio(va) > 0),
    )
    xt, ut = torch.from_numpy(tr.x[keep_tr]), torch.from_numpy(ratio(tr)[keep_tr]).float()
    xv, uv = torch.from_numpy(va.x[keep_va]), torch.from_numpy(ratio(va)[keep_va]).float()
    gen = torch.Generator().manual_seed(seed)
    best, best_ep, best_state, ep = float("inf"), -1, None, 0
    for ep in range(max_epochs):
        net.train()
        for b in torch.split(torch.randperm(len(xt), generator=gen), BATCH):
            opt.zero_grad()
            torch.autograd.backward(qlike_g(net(xt[b]), ut[b]))
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        net.eval()
        with torch.no_grad():
            v = float(qlike_g(net(xv), uv))
        if v < best:
            best, best_ep = v, ep
            best_state = {k: t.detach().clone() for k, t in net.state_dict().items()}
        elif ep - best_ep >= patience:
            break
    assert best_state is not None
    return Fit(best_state, best, best_ep, ep + 1)


def predict_g(kind: str, hidden: int, state: dict[str, torch.Tensor], s: Samples) -> np.ndarray:
    net = make(kind, hidden)
    net.load_state_dict(state)
    net.eval()
    with torch.no_grad():
        g: np.ndarray = net(torch.from_numpy(s.x)).double().numpy()
    return g


def forecast(g_seeds: np.ndarray, s: Samples) -> np.ndarray:
    """Ensemble: h = n s2 exp(mean_k g_k), the geometric mean of the seeds' forecasts."""
    h: np.ndarray = s.n_next * s.s2 * np.exp(np.mean(g_seeds, axis=0))
    return h
