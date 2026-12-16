"""Selection rule for the calibration on K (docs/math/evaluation.md §6, §6.1).

1. c_hat = argmax_c CE_c (first on exact ties of the maximum).
2. Tie set T = {c : CE_{c_hat} - CE_c < 2 se_paired(c_hat, c)}, relative to c_hat only (no
   chaining); c_hat is in T, and so is any c with exactly the same CE (gap 0, se 0: identical
   outcomes are a tie, the degenerate case of the strict inequality).
3. The chosen configuration is the least-trading member of T: the smallest `less_trading` key.
A configuration whose CE is 0 by Lemma 1 has a NaN paired s.e. and can only be in T if it is c_hat.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from project.evaluation.utility import ce_diff_standard_error, certainty_equivalent


@dataclass(frozen=True)
class Selection:
    best: int  # index of c_hat
    chosen: int  # index of the least-trading member of the tie set
    ties: tuple[int, ...]
    ce: tuple[float, ...]
    gap: tuple[float, ...]  # CE_{c_hat} - CE_c
    gap_se: tuple[float, ...]  # paired s.e. of the gap (0 for c_hat itself)


def select(wealth: np.ndarray, gamma: float, configs: Sequence[Any],
           less_trading: Callable[[Any], Any], z: float = 2.0) -> Selection:  # fmt: skip
    """wealth[config, path] on common paths -> the §6.1 selection."""
    w = np.asarray(wealth, dtype=float)
    if w.ndim != 2 or w.shape[0] != len(configs) or w.shape[0] == 0:
        raise ValueError("need wealth[config, path] with one row per configuration")
    ce = np.array([certainty_equivalent(row, gamma) for row in w])
    best = int(np.argmax(ce))
    gap = ce[best] - ce
    se = np.array([0.0 if c == best else ce_diff_standard_error(w[best], w[c], gamma)
                   for c in range(len(w))])  # fmt: skip
    ties = tuple(int(c) for c in range(len(w)) if c == best or gap[c] == 0 or gap[c] < z * se[c])
    chosen = min(ties, key=lambda c: less_trading(configs[c]))
    return Selection(best, chosen, ties, tuple(ce.tolist()), tuple(gap.tolist()),
                     tuple(se.tolist()))  # fmt: skip


def p3_key(cfg: Any) -> float:
    """P3: less trading = larger delta."""
    return -float(cfg["delta"])


def p4_key(cfg: Any) -> tuple[int, float, bool]:
    """P4: smaller K, then larger P_min, then no-rebuy on (True sorts first via `not`)."""
    return int(cfg["K"]), -float(cfg["p_min"]), not bool(cfg["no_rebuy"])
