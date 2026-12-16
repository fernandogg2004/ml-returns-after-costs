"""Two-level bootstrap harness: terminal wealth for every policy, C0 and path (evaluation.md §4).

Common random numbers: within a replicate, every policy and every C0 runs on the same index
paths. Seeds: SeedSequence(seed).spawn(n) gives one independent child per replicate (child 0 is
the point estimate on the actual block); a replicate's paths depend only on its child, so results
do not depend on how replicates are spread over worker processes.
Output: wealth[policy, c0, path] (after-tax, liquidated) and violations[policy, c0] (W_T <= 0).
CE and Delta are computed afterwards (utility.py, bands.py), so one run serves every summary.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from project.evaluation.bootstrap import stationary_indices
from project.evaluation.bundles import MARKET, BundleStore, path_from_indices
from project.policies.adp import P5
from project.policies.p4 import P4
from project.policies.rules import P0, P1, P2, P3, Signals
from project.simulator.engine import Account, Costs, Decision
from project.simulator.market import MarketPath
from project.simulator.run import run_path
from project.simulator.tax import Brackets

Decide = Callable[[int, Account, MarketPath], Decision]


@dataclass(frozen=True)
class Setting:
    gamma: float = 5.0
    model: str = "M5"
    a: float = 100.0
    horizon: int = 120
    plan_dom: int = 2
    tax_on: bool = True
    costs: Costs = field(default_factory=Costs)
    params: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)  # {"P3": {"delta": .02}}
    p0_half_spread: float | None = None  # evaluation.md §6.2: s_P0; None -> costs.half_spread
    readings: tuple[str, str, str] = ("a", "a", "a")  # O1/O2/O3 (secondary_runs.md §7a)
    two_month: bool = True  # False: raw FIFO results, scenario tmoff (secondary_runs.md §7a)


def costs_for(name: str, st: Setting) -> Costs:
    """evaluation.md §6.2 (Proposition 3): the half-spread of the policy's asset group.

    P0 trades only the market ETF and gets s_P0; P1-P4 trade only industry ETFs and get
    st.costs (s_IND). With p0_half_spread None every policy gets st.costs (earlier behaviour)."""
    if name == "P0" and st.p0_half_spread is not None:
        return replace(st.costs, half_spread=st.p0_half_spread)
    return st.costs


def check_group(name: str, traded: Iterable[str]) -> None:
    """Assumption (A2) of Proposition 3: P0 trades only MARKET, P1-P4 never trade it."""
    t = set(traded)
    outside = t - {MARKET} if name == "P0" else t & {MARKET}
    if outside:
        raise AssertionError(f"{name} traded outside its spread group: {sorted(t)}")


def make_policy(name: str, sig: Signals, mu: np.ndarray, c0: float, st: Setting,
                scale: Brackets) -> Decide:  # fmt: skip
    p = dict(st.params.get(name, {}))
    if name == "P0":
        return P0(c0, st.a)
    if name == "P1":
        return P1(sig, c0, st.a, st.costs)
    if name == "P2":
        return P2(sig, c0, st.a, st.costs)
    if name == "P3":
        return P3(sig, c0, st.a, st.costs, float(p["delta"]))
    if name == "P4":
        return P4(sig, mu, st.gamma, c0, st.a, st.costs, scale, **p)
    if name == "P5":
        return P5(sig, mu, st.gamma, c0, st.a, st.costs, scale, **p)
    raise ValueError(f"unknown policy {name}")


def index_paths(rng: np.random.Generator, t: int, mean_block: float, m: int, h: int,
                outer: bool) -> np.ndarray:  # fmt: skip
    """(m, h) month positions: inner stationary-bootstrap paths of length h drawn from the actual
    block (outer=False) or from one pseudo-history of length t resampled from it (outer=True).
    The first h entries of a stationary-bootstrap draw are themselves such a draw of length h.
    For h > t the inner draw is h long (secondary_runs.md §7b); for h <= t it is t long, as before,
    so every earlier run is reproduced and shorter paths are prefixes of longer ones (Lemma 3)."""
    hist = stationary_indices(t, mean_block, 1, rng)[0] if outer else np.arange(t)
    inner = stationary_indices(t, mean_block, m, rng, length=max(t, h))[:, :h]
    out: np.ndarray = hist[inner]
    return out


def wealth(
    store: BundleStore,
    paths: np.ndarray,
    policies: Sequence[str],
    c0s: Sequence[float],
    st: Setting,
    ter: Mapping[str, float],
    scale: Brackets,
) -> tuple[np.ndarray, np.ndarray]:
    w = np.empty((len(policies), len(c0s), len(paths)))
    bad = np.zeros((len(policies), len(c0s)), dtype=int)
    for j, idx in enumerate(paths):
        path, sig, mu = path_from_indices(store, idx, ter, st.model, st.gamma, st.plan_dom)
        for c, c0 in enumerate(c0s):
            for i, name in enumerate(policies):
                pol = make_policy(name, sig, mu, c0, st, scale)
                res = run_path(
                    path,
                    pol,
                    c0,
                    st.a,
                    costs_for(name, st),
                    scale,
                    tax_on=st.tax_on,
                    readings=st.readings,
                    two_month=st.two_month,
                )
                check_group(name, res.account.log if res.account else ())
                w[i, c, j] = res.wealth_after_tax
                bad[i, c] += int(res.violation)
    return w, bad


@dataclass(frozen=True)
class RunState:
    """Everything a worker needs; sent once per process (initializer), not once per job."""

    store: BundleStore
    setting: Setting
    policies: list[str]
    c0s: list[float]
    ter: dict[str, float]
    scale: Brackets
    mean_block: float


_STATE: list[RunState] = []


def _init(state: RunState) -> None:
    _STATE[:] = [state]


def _replicate(job: tuple[np.random.SeedSequence, bool, int]) -> tuple[np.ndarray, np.ndarray]:
    seed, outer, m = job
    s = _STATE[0]
    rng = np.random.default_rng(seed)
    paths = index_paths(rng, len(s.store.months), s.mean_block, m, s.setting.horizon, outer)
    return wealth(s.store, paths, s.policies, s.c0s, s.setting, s.ter, s.scale)


def run(store: BundleStore, policies: Sequence[str], c0s: Sequence[float], st: Setting,
        ter: Mapping[str, float], scale: Brackets, mean_block: float, seed: int, b: int,
        m: int, m0: int, workers: int = 1) -> dict[str, np.ndarray]:  # fmt: skip
    """Point estimate (child 0, actual block, m0 paths) and b outer replicates (m paths each)."""
    kids = np.random.SeedSequence(seed).spawn(b + 1)
    jobs = [(kids[0], False, m0)] + [(k, True, m) for k in kids[1:]]
    state = RunState(store, st, list(policies), list(c0s), dict(ter), scale, mean_block)
    if workers == 1:
        _init(state)
        out = [_replicate(j) for j in jobs]
    else:
        with ProcessPoolExecutor(workers, initializer=_init, initargs=(state,)) as ex:
            out = list(ex.map(_replicate, jobs))
    return {
        "point_wealth": out[0][0],
        "point_violations": out[0][1],
        "rep_wealth": np.stack([o[0] for o in out[1:]]) if b else np.empty((0,)),
        "rep_violations": np.stack([o[1] for o in out[1:]]) if b else np.empty((0,)),
    }
