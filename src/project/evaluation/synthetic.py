"""Synthetic world for the coverage study (docs/math/evaluation.md §9.4).

Months are i.i.d. Each month m draws a signal s_{i,m} ~ N(0, 1) per industry; the true monthly
mean is mu0 + beta * s_{i,m}, and the policy's forecast is mu_hat = beta * s_{i,m} (exact up to
the common level, which the target ignores: Lemma 1 of policies.md). Daily returns are Gaussian
with mean (monthly mean)/D and covariance Sigma/D over the month's D trading days, Sigma a
one-factor covariance (monthly vol `vol`, pairwise correlation `rho`). The market asset is the
equal-weighted average of the industries. The policy covariance is the true Sigma.
The signal is the month's *own* draw, as in a real bundle (forecast made at m-1 for month m).
Parameters are fixed here, before any run, and not tuned toward coverage.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from project.evaluation.bundles import MARKET, BundleStore
from project.policies.target import target_weights


@dataclass(frozen=True)
class World:
    n: int = 10
    mu0: float = 0.006  # common monthly mean
    beta: float = 0.002  # predictable spread per unit signal (monthly)
    vol: float = 0.05  # monthly volatility of each industry
    rho: float = 0.6  # pairwise correlation
    start: pd.Period = pd.Period("2012-01", "M")  # noqa: RUF009 (immutable value)

    @property
    def sigma(self) -> np.ndarray:
        c = self.rho * np.ones((self.n, self.n)) + (1 - self.rho) * np.eye(self.n)
        out: np.ndarray = self.vol**2 * c
        return out

    def draw(
        self, rng: np.random.Generator, months: int, gammas: tuple[float, ...] = (5.0,)
    ) -> BundleStore:
        """A store of `months` i.i.d. bundles labelled start, start+1, ...: model 'M5' only."""
        per = pd.period_range(self.start, periods=months, freq="M")
        inds = [f"I{i:02d}" for i in range(self.n)]
        chol = np.linalg.cholesky(self.sigma)
        frames: list[pd.DataFrame] = []
        w: dict[float, list[np.ndarray]] = {g: [] for g in gammas}
        mu: list[np.ndarray] = []
        for p in per:
            days = pd.bdate_range(p.start_time, p.end_time)
            s = rng.normal(size=self.n)
            mean = self.mu0 + self.beta * s
            r = mean / len(days) + rng.normal(size=(len(days), self.n)) @ chol.T / np.sqrt(
                len(days)
            )
            frames.append(pd.DataFrame(np.column_stack([r, r.mean(axis=1)]), days, [*inds, MARKET]))
            mu.append(self.beta * s)
            for g in gammas:
                w[g].append(target_weights(self.beta * s, self.sigma, g).x)
        sig = np.repeat(self.sigma[None], months, axis=0)
        w_star = {("M5", g): np.array(v) for g, v in w.items()}
        return BundleStore(per, pd.concat(frames), inds, w_star, sig, {"M5": np.array(mu)})
