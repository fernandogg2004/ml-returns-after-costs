"""Design numbers quoted in docs/math/adp.md §3, §5.2 and §5.4, from K only (2000-02 .. 2011-12).

  c         slope E[mu'r] / E||mu||^2 of demeaned returns on the demeaned M5 forecast, with i.i.d.
            and Newey-West (6 lags) delta-method standard errors (Proposition 5)
  b_j       pooled regression coefficient of mu_{t+j} on mu_t, j = 0..24 (forecast persistence);
            frozen here and read by P5
  kappa     descriptive statistics of the robust target for eps_t = kappa ||P mu_t||
  mv_gain   ex-ante mean-variance gain of w* over equal weight (bp per month)
No policy is run and no certainty equivalent is computed. One "descriptive" log row.

Run:  python scripts/adp/design_numbers.py
"""

from __future__ import annotations

import csv
import hashlib
import subprocess
import uuid
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from project.evaluation.load import load_store
from project.policies.robust import radius, robust_target

OUT, SNAP, GAMMA = Path("experiments/adp"), Path("config/data_snapshot.yaml"), 5.0
KAPPAS, LAGS = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0), 24


def git(*a: str) -> str:
    return subprocess.run(["git", *a], capture_output=True, text=True).stdout.strip()


def newey_west(u: np.ndarray, lags: int) -> float:
    """Bartlett-weighted standard error of a mean whose (zero-mean) terms are u."""
    t = len(u)
    s = sum((1 if k == 0 else 2) * (1 - k / (lags + 1)) * float(u[k:] @ u[: t - k]) / t
            for k in range(lags + 1))  # fmt: skip
    return float(np.sqrt(s / t))


def main() -> None:
    dirty = [x for x in git("status", "--porcelain").splitlines() if "experiments/" not in x]
    st = load_store("K")
    mu, sig, w_mv = st.mu["M5"], st.sigma, st.w_star[("M5", GAMMA)]
    t, n = mu.shape
    m = mu - mu.mean(axis=1, keepdims=True)
    per = pd.DatetimeIndex(st.daily.index).to_period("M")
    r = ((1 + st.daily).groupby(per).prod() - 1)[st.industries].to_numpy()
    r = r - r.mean(axis=1, keepdims=True)
    a, b = (m * r).sum(axis=1), (m**2).sum(axis=1)
    c = float(a.mean() / b.mean())
    u = (a - c * b) / b.mean()
    bj = [float((m[j:] * m[: t - j]).sum() / b[: t - j].sum()) for j in range(LAGS + 1)]
    ew = np.full(n, 1 / n)

    def mv(k: int, w: np.ndarray) -> float:
        return float(mu[k] @ w - GAMMA / 2 * w @ sig[k] @ w)

    table = {}
    for kappa in KAPPAS:
        res = [robust_target(mu[k], sig[k], GAMMA, radius(mu[k], kappa)) for k in range(t)]
        x = np.array([z.w for z in res])
        table[kappa] = {
            "effective_n_mean": float((1 / (x**2).sum(axis=1)).mean()),
            "l1_to_mv_median": float(np.median(np.abs(x - w_mv).sum(axis=1))),
            "l1_to_ew_median": float(np.median(np.abs(x - ew).sum(axis=1))),
            "turnover_mean": float(0.5 * np.abs(np.diff(x, axis=0)).sum(axis=1).mean()),
            "share_equal_weight": float(np.mean([z.at_equal_weight for z in res])),
            "max_gap": float(max(z.gap for z in res)),
        }
    out = {
        "provenance": {
            "git_hash": git("rev-parse", "HEAD") + ("-dirty" if dirty else ""),
            "config_hash": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16],
            "data_snapshot_hash": hashlib.sha256(SNAP.read_bytes()).hexdigest()[:16]},
        "months": t, "c": c, "c_se_iid": float(u.std(ddof=1) / np.sqrt(t)),
        "c_se_nw6": newey_west(u, 6), "b": bj, "kappa": table,
        "mv_gain_bp": 1e4 * float(np.mean([mv(k, w_mv[k]) - mv(k, ew) for k in range(t)])),
    }  # fmt: skip
    p = out["provenance"]
    with Path("experiments/log.csv").open("a", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerow([uuid.uuid4().hex[:12],
            datetime.now(UTC).isoformat(timespec="seconds"), p["git_hash"], p["config_hash"],
            p["data_snapshot_hash"], "A", "", "descriptive", "K:2000-02..2011-12", "M5",
            "robust target", "design numbers", "c|se_iid|se_nw6",
            f"{c:.4g}|{out['c_se_iid']:.4g}|{out['c_se_nw6']:.4g}", "",
            "adp.md §3 and §5.2; b_j frozen for P5"])  # fmt: skip
    OUT.mkdir(parents=True, exist_ok=True)
    text = yaml.safe_dump(out, sort_keys=False)
    (OUT / "design_numbers.yaml").write_text(text, encoding="utf-8", newline="\n")
    print(text)


if __name__ == "__main__":
    main()
