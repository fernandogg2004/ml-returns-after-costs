"""V3 (docs/math/adp.md §7): the robust target when the truth is known.

Design. Sigma is drawn from the K covariances. The demeaned forecast has the K rms norm q and is
split as mu_hat = mu + e with independent Gaussian mu and e in {1'u = 0}, E||e||^2 = nu^2 q^2 and
E||mu||^2 = (1 - nu^2) q^2: nu = 0 is a perfect forecast, nu = 1 pure noise.
Score: the true mean-variance utility mu'w - gamma/2 w'Sigma w (bp per month) of the target built
from mu_hat, for eps = kappa ||P mu_hat|| and for equal weight; paired differences to kappa = 0.
Required (adp.md): kappa = 0 is best at nu = 0. Where robustness starts to help is reported only.
No return is used. One "simulation" log row. Output: experiments/adp/robust_sim.yaml

Run:  python scripts/adp/robust_sim.py [--draws 400]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import subprocess
import uuid
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import yaml

from project.evaluation.load import load_store
from project.policies.robust import center, radius, robust_target

OUT, SNAP = Path("experiments/adp"), Path("config/data_snapshot.yaml")
SEED, GAMMA = 20261216, 5.0
NUS, KAPPAS = (0.0, 0.5, 0.8, 0.9, 1.0), (0.0, 0.25, 0.5, 1.0, 2.0)


def git(*a: str) -> str:
    return subprocess.run(["git", *a], capture_output=True, text=True).stdout.strip()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=400)
    draws = ap.parse_args().draws
    dirty = [x for x in git("status", "--porcelain").splitlines() if "experiments/" not in x]
    st = load_store("K")
    mu_k = st.mu["M5"]
    t, n = mu_k.shape
    q2 = float(((mu_k - mu_k.mean(axis=1, keepdims=True)) ** 2).sum(axis=1).mean())
    rng, ew = np.random.default_rng(SEED), np.full(n, 1 / n)
    per_coord = np.sqrt(q2 / (n - 1))  # a centred Gaussian has n - 1 free coordinates
    table, ok = {}, True
    for nu in NUS:
        u = np.empty((draws, len(KAPPAS) + 1))
        for d in range(draws):
            s = st.sigma[rng.integers(t)]
            mu = np.sqrt(1 - nu**2) * per_coord * center(rng.normal(size=n))
            hat = mu + nu * per_coord * center(rng.normal(size=n))
            ws = [robust_target(hat, s, GAMMA, radius(hat, k)).w for k in KAPPAS] + [ew]
            u[d] = [1e4 * float(mu @ w - GAMMA / 2 * w @ s @ w) for w in ws]
        diff = u - u[:, [0]]
        names = [f"kappa={k:g}" for k in KAPPAS] + ["equal weight"]
        table[f"nu={nu:g}"] = {
            m: {"utility_bp": float(u[:, i].mean()), "minus_kappa0_bp": float(diff[:, i].mean()),
                "se_bp": float(diff[:, i].std(ddof=1) / np.sqrt(draws))}
            for i, m in enumerate(names)
        }  # fmt: skip
        if nu == 0:
            ok = bool((diff <= 1e-4).all())  # per draw; 1e-4 bp = the solver's certified gap
    prov = {"git_hash": git("rev-parse", "HEAD") + ("-dirty" if dirty else ""),
            "config_hash": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16],
            "data_snapshot_hash": hashlib.sha256(SNAP.read_bytes()).hexdigest()[:16]}  # fmt: skip
    out = {"provenance": prov, "seed": SEED, "draws": draws,
           "rms_forecast_norm": float(np.sqrt(q2)), "v3_pass": ok, "table": table}  # fmt: skip
    with Path("experiments/log.csv").open("a", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerow([uuid.uuid4().hex[:12],
            datetime.now(UTC).isoformat(timespec="seconds"), prov["git_hash"],
            prov["config_hash"], prov["data_snapshot_hash"], "A", "", "simulation",
            "planted truth, K covariances", "", "robust target", "V3", "pass", str(ok), "",
            "adp.md §7 V3"])  # fmt: skip
    text = yaml.safe_dump(out, sort_keys=False)
    (OUT / "robust_sim.yaml").write_text(text, encoding="utf-8", newline="\n")
    print(f"V3 pass: {ok}")
    for nu_name, row in table.items():
        cells = [f"{k} {v['minus_kappa0_bp']:+.1f} ({v['se_bp']:.1f})" for k, v in row.items()]
        print(nu_name, f"u0 {row['kappa=0']['utility_bp']:.1f} |", " | ".join(cells[1:]))


if __name__ == "__main__":
    main()
