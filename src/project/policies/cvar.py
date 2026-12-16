"""Mean-CVaR target on the simplex (docs/math/tail_risk.md, Part B; Rockafellar & Uryasev 2000).

CVaR_b(w) = min_z z + 1/((1-b)S) sum_s (-r_s'w - z)^+   (scenarios r_s equally weighted)
w^C = argmax_{w in simplex} mu'w - lam CVaR_b(w), solved as the LP (Proposition B1)
  min  -mu'w + lam z + lam/((1-b)S) sum_s u_s
  s.t. -r_s'w - z - u_s <= 0,  u_s >= 0,  1'w = 1,  w >= 0,  z free.
The optimum need not be unique (B1 counterexample). Tie-break (B1): among solutions whose objective
is within ``tol`` of the optimum, minimize ||w - w_ref||_1, with w_ref the mean-variance target.
The slack ``tol`` (relative, 1e-9) is used by stage 2: weights can move by about tol / (gap in
the objective's slope), observed up to ~4e-7 in tests. That is below €0.03 at C = €50,000.
Units: mu and returns in monthly decimal returns; lam dimensionless; objective in return units.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, hstack, identity, vstack

# HiGHS default feasibility tolerances (1e-7) would let stage 2 trade ~1e-7 of objective for a
# smaller tie-break distance; tighter tolerances keep the stage-1 optimum to ~tol.
HIGHS = {"primal_feasibility_tolerance": 1e-10, "dual_feasibility_tolerance": 1e-10}


def cvar(w: np.ndarray, scenarios: np.ndarray, beta: float) -> float:
    """Exact CVaR_b of the loss -scenarios @ w: the RU function minimized over its breakpoints."""
    loss = -np.asarray(scenarios, dtype=float) @ np.asarray(w, dtype=float)
    s = len(loss)
    excess = np.maximum(loss[None, :] - loss[:, None], 0.0).sum(axis=1)
    return float(np.min(loss + excess / ((1 - beta) * s)))


@dataclass(frozen=True)
class CVaRTarget:
    w: np.ndarray
    objective: float  # mu'w - lam CVaR_b(w), return units
    cvar: float
    tie_l1: float  # ||w - w_ref||_1 after the tie-break


def cvar_target(
    mu: np.ndarray, scenarios: np.ndarray, beta: float, lam: float, w_ref: np.ndarray,
    tol: float = 1e-9,
) -> CVaRTarget:  # fmt: skip
    mu = np.asarray(mu, dtype=float)
    r = np.asarray(scenarios, dtype=float)
    s, n = r.shape
    if len(mu) != n or len(w_ref) != n:
        raise ValueError("mu, scenarios and w_ref must share the asset dimension")
    if not (0 < beta < 1) or lam < 0:
        raise ValueError("need 0 < beta < 1 and lam >= 0")
    k = lam / ((1 - beta) * s)
    # variables x = [w (n), z (1), u (s)]
    c1 = np.concatenate([-mu, [lam], np.full(s, k)])
    a_ub = hstack([csr_matrix(-r), csr_matrix(-np.ones((s, 1))), -identity(s, format="csr")])
    b_ub = np.zeros(s)
    a_eq = csr_matrix(np.concatenate([np.ones(n), np.zeros(1 + s)])[None, :])
    bounds = [(0, None)] * n + [(None, None)] + [(0, None)] * s
    st1 = linprog(c1, A_ub=a_ub, b_ub=b_ub, A_eq=a_eq, b_eq=[1.0], bounds=bounds, method="highs",
                  options=HIGHS)  # fmt: skip
    if st1.status != 0:
        raise RuntimeError(f"stage 1 LP failed: {st1.message}")
    f_star = float(st1.fun)
    # stage 2: variables x = [w, z, u, t (n)], t >= |w - w_ref|, stage-1 objective <= f* + tol
    zn = csr_matrix((s, n))
    a2 = vstack([
        hstack([a_ub, zn]),
        hstack([csr_matrix(c1[None, :]), csr_matrix((1, n))]),
        hstack([identity(n, format="csr"), csr_matrix((n, 1 + s)), -identity(n, format="csr")]),
        hstack([-identity(n, format="csr"), csr_matrix((n, 1 + s)), -identity(n, format="csr")]),
    ])  # fmt: skip
    b2 = np.concatenate([b_ub, [f_star + tol * max(1.0, abs(f_star))], w_ref, -w_ref])
    c2 = np.concatenate([np.zeros(n + 1 + s), np.ones(n)])
    a_eq2 = hstack([a_eq, csr_matrix((1, n))])
    st2 = linprog(c2, A_ub=a2, b_ub=b2, A_eq=a_eq2, b_eq=[1.0],
                  bounds=bounds + [(0, None)] * n, method="highs", options=HIGHS)  # fmt: skip
    if st2.status != 0:
        raise RuntimeError(f"stage 2 LP failed: {st2.message}")
    w = np.clip(st2.x[:n], 0.0, None)
    w = w / w.sum()
    cv = cvar(w, r, beta)
    return CVaRTarget(w=w, objective=float(mu @ w - lam * cv), cvar=cv,
                      tie_l1=float(np.abs(w - w_ref).sum()))  # fmt: skip
