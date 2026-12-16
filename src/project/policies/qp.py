"""Convex QP over a scaled simplex (docs/math/policies.md §8).

    minimize  f(x) = 1/2 x'Qx - q'x   subject to  x >= 0,  1'x = total,   Q symmetric PSD.

Used for the common target w* (Q = gamma*Sigma, q = mu, total = 1; policies.md §1) and for P2's
plan allocation (Q = Sigma, q = Sigma d, total = A; §4).

Method: FISTA (Beck & Teboulle 2009) with gradient-based adaptive restart (O'Donoghue & Candes
2015), step 1/L with L = lambda_max(Q) from `eigvalsh` (no inverse), and Euclidean projection onto
the simplex (sort-based; Duchi, Shalev-Shwartz, Singer & Chandra 2008). Then a polish step solves
the equality-constrained KKT system on the identified support (np.linalg.solve, no inverse) and is
kept only if it stays feasible and certifies at least as well.

Certificate: the Frank-Wolfe gap  g(x) = grad'x - total * min_i grad_i  >= f(x) - f*  (convexity:
f* >= f(x) + min_{y in simplex} grad'(y - x)), and g(x) = 0 iff x satisfies the KKT conditions.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class QPResult:
    x: np.ndarray
    gap: float  # Frank-Wolfe gap: an upper bound on f(x) - f*
    iterations: int
    polished: bool
    method: str = "fista"  # "active_set" when the exact active-set path certified first


def project_simplex(v: np.ndarray, total: float = 1.0) -> np.ndarray:
    """Euclidean projection of v onto {x >= 0, 1'x = total} (Duchi et al. 2008, Fig. 1)."""
    if total <= 0:
        raise ValueError("total must be positive")
    u = np.sort(v)[::-1]
    css = np.cumsum(u) - total
    k = np.arange(1, v.size + 1)
    rho = int(np.nonzero(u - css / k > 0)[0][-1])  # last index with a positive gap
    theta = css[rho] / (rho + 1)
    out: np.ndarray = np.maximum(v - theta, 0.0)
    return out


def fw_gap(Q: np.ndarray, q: np.ndarray, x: np.ndarray, total: float) -> float:
    g = Q @ x - q
    return float(g @ x - total * g.min())


def _kkt_on(Q: np.ndarray, q: np.ndarray, total: float, s: np.ndarray) -> np.ndarray | None:
    """Solve min 1/2 x'Qx - q'x s.t. 1'x = total, x_i = 0 off s (KKT linear system, no inverse)."""
    n = s.size
    kkt = np.zeros((n + 1, n + 1))
    kkt[:n, :n] = Q[np.ix_(s, s)]
    kkt[:n, n] = kkt[n, :n] = 1.0
    try:
        sol = np.linalg.solve(kkt, np.append(q[s], total))
    except np.linalg.LinAlgError:
        return None
    out = np.zeros(q.size)
    out[s] = sol[:n]
    return out


def _active_set(
    Q: np.ndarray, q: np.ndarray, total: float, thr: float
) -> tuple[np.ndarray, int] | None:
    """Exact solution by support search, returned only if its FW gap <= thr (else None).

    Start from the full support; drop coordinates that come out negative; when the support is
    feasible, add the coordinate with the smallest gradient if it beats the support's common
    gradient (it would enter at the optimum). At most 3n steps; no claim of finite termination
    is needed, because the result is accepted only with a certificate and FISTA is the fallback.
    """
    s = np.arange(q.size)
    for k in range(1, 3 * q.size + 1):
        x = _kkt_on(Q, q, total, s)
        if x is None:
            return None
        neg = x[s] < 0
        if neg.any():
            s = s[~neg]
            if s.size == 0:
                return None
            continue
        if fw_gap(Q, q, x, total) <= thr:
            return x, k
        g = Q @ x - q
        j = int(np.argmin(np.where(np.isin(np.arange(q.size), s), np.inf, g)))
        s = np.sort(np.append(s, j))
    return None


def _polish(Q: np.ndarray, q: np.ndarray, x: np.ndarray, total: float) -> np.ndarray | None:
    """Exact solution of the equality-constrained QP on supp(x), if it stays nonnegative."""
    s = np.flatnonzero(x > 0)
    n = s.size
    kkt = np.zeros((n + 1, n + 1))
    kkt[:n, :n] = Q[np.ix_(s, s)]
    kkt[:n, n] = kkt[n, :n] = 1.0
    try:
        sol = np.linalg.solve(kkt, np.append(q[s], total))
    except np.linalg.LinAlgError:
        return None
    if (sol[:n] < 0).any():
        return None
    out = np.zeros_like(x)
    out[s] = sol[:n]
    return out


def simplex_qp(Q: np.ndarray, q: np.ndarray, total: float = 1.0, tol: float = 1e-10,
               max_iter: int = 200_000, method: str = "auto") -> QPResult:  # fmt: skip
    """Minimize 1/2 x'Qx - q'x on the scaled simplex; stop when the FW gap <= tol * scale.

    scale = lambda_max(Q) * total**2 + max|q| * total + tiny: the natural size of f on the
    feasible set, so `tol` is relative and the test is unit-free. method="auto" tries the exact
    active-set path first and falls back to FISTA; method="fista" skips it (equivalence tests).
    """
    lam = np.linalg.eigvalsh(Q)
    if lam[0] < -1e-12 * max(1.0, abs(lam[-1])):
        raise ValueError("Q is not positive semidefinite")
    L = max(float(lam[-1]), 1e-300)
    scale = L * total**2 + float(np.abs(q).max()) * total + 1e-300
    fast = _active_set(Q, q, total, tol * scale) if total > 0 and method == "auto" else None
    if fast is not None:  # same certificate as below, so the same (unique) solution
        x_fast, k = fast
        return QPResult(x_fast, fw_gap(Q, q, x_fast, total), k, True, "active_set")
    x = y = np.full(q.size, total / q.size)
    t = 1.0
    it = 0
    for it in range(1, max_iter + 1):
        x_new = project_simplex(y - (Q @ y - q) / L, total)
        if (Q @ y - q) @ (x_new - x) > 0:  # restart: momentum points uphill; keep the step
            x, y, t = x_new, x_new, 1.0
            continue
        t_new = (1 + np.sqrt(1 + 4 * t * t)) / 2
        y = x_new + ((t - 1) / t_new) * (x_new - x)
        x, t = x_new, t_new
        if it % 25 == 0 and fw_gap(Q, q, x, total) <= tol * scale:
            break
    polished = False
    cand = _polish(Q, q, x, total)
    if cand is not None and fw_gap(Q, q, cand, total) <= fw_gap(Q, q, x, total):
        x, polished = cand, True
    gap = fw_gap(Q, q, x, total)
    if gap > tol * scale:
        raise RuntimeError(f"simplex_qp did not certify: gap {gap:.3g} > {tol * scale:.3g}")
    return QPResult(x=x, gap=gap, iterations=it, polished=polished)
