"""Two-month rule (LIRPF art. 33.5.f; AEAT Manual IRPF 2025) as an offline replay of one asset's
trade log (tax_scope.md §3). Returns the result recognized in each tax year.

For a sale at s (window W(s) = [s - 2m, s + 2m], calendar months; events ordered by sequence, so
sells precede same-day buys and a same-day later purchase is a posterior repurchase):
  loss units Q-, mean unit loss lam (O3-a: the sale's loss slices; O3-b: its net result if < 0)
  H+ = units held after the sale; B_pre = units bought in [s - 2m, s) still held after the sale
  n_pre = min(H+, B_pre), or 0 if exactly one purchase in [s - 2m, s) and none held at s - 2m
  n_post = units bought in (s, s + 2m]
  capacity R = n_pre + n_post (O1-a) or max(n_pre, n_post) (O1-b); with O2-a each purchased unit
  can serve one loss sale only (it is consumed), with O2-b it is never consumed.
Capacity serves the sale's fresh loss units first, then sold units that carry a deferred loss
(chained deferral). Deferred amounts attach per unit to the repurchased units: prior-window ones
most recent first, then posterior ones in date order. Units sold in a sale whose capacity does not
cover them release their attached loss into that sale's year (a "definitive" transmission).
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import pandas as pd

from project.simulator.lots import UNIT_TOL, LotLedger

MONTHS = pd.DateOffset(months=2)


@dataclass(frozen=True)
class Trade:
    seq: int  # global event order (ties on dates broken by execution order)
    date: pd.Timestamp
    side: str  # "buy" or "sell"
    units: float
    gross: float  # price x units, EUR (spread already in the price)
    fee: float


def replay(trades: list[Trade], o1: str = "a", o2: str = "a", o3: str = "a") -> dict[int, float]:
    """Recognized result per year (EUR) for one asset, plus deferred losses left at the end
    under the key -1 (negative total; 0 if everything was released)."""
    trades = sorted(trades, key=lambda t: t.seq)
    buys = [t for t in trades if t.side == "buy"]
    avail = {t.seq: t.units for t in buys}  # units still able to serve as a repurchase
    att: dict[int, float] = defaultdict(float)  # buy seq -> deferred loss attached (EUR, <= 0)
    att_units: dict[int, float] = defaultdict(float)  # buy seq -> units carrying it
    led = LotLedger()
    year_result: dict[int, float] = defaultdict(float)
    buy_id_to_seq: dict[int, int] = {}
    for tr in trades:
        if tr.side == "buy":
            buy_id_to_seq[led.buy("x", tr.date, tr.units, tr.gross + tr.fee)] = tr.seq
            continue
        slices = led.sell("x", tr.units, tr.gross - tr.fee)
        held_after = {lot.buy_id: lot.units for lot in led.lots.get("x", [])}
        h_plus = sum(held_after.values())
        # fresh loss units (O3) and gains recognized now
        net = sum(s.result for s in slices)
        if o3 == "a":
            loss = [s for s in slices if s.result < 0]
            q_minus, loss_total = sum(s.units for s in loss), sum(s.result for s in loss)
            year_result[tr.date.year] += sum(s.result for s in slices if s.result >= 0)
        else:
            q_minus, loss_total = (tr.units, net) if net < 0 else (0.0, 0.0)
            year_result[tr.date.year] += net if net >= 0 else 0.0
        # sold units carrying attachments
        carried: list[tuple[int, float, float]] = []  # (seq, units, amount)
        for s in slices:
            seq = buy_id_to_seq[s.buy_id]
            if att_units[seq] > UNIT_TOL:
                u = min(s.units, att_units[seq])
                amt = att[seq] * u / att_units[seq]
                att[seq] -= amt
                att_units[seq] -= u
                carried.append((seq, u, amt))
        # repurchase capacity
        lo, hi = tr.date - MONTHS, tr.date + MONTHS
        prior = [b for b in buys if b.seq < tr.seq and b.date >= lo]
        post = [b for b in buys if b.seq > tr.seq and b.date <= hi]
        held_at_lo = sum(b.units for b in buys if b.date < lo) - sum(
            t.units for t in trades if t.side == "sell" and t.date < lo
        )
        seq_of = {v: k for k, v in buy_id_to_seq.items()}
        # A held unit can serve this sale only if it does not already carry a deferral under O2-a
        # (sales consume attached units first, so held - attached = free held units).
        held_of = {b.seq: held_after.get(seq_of[b.seq], 0.0) for b in prior}
        busy = {b.seq: att_units[b.seq] if o2 == "a" else 0.0 for b in prior}
        b_pre_units = {
            b.seq: max(0.0, min(avail[b.seq], held_of[b.seq] - busy[b.seq])) for b in prior
        }
        limit = held_of | {b.seq: b.units for b in post}  # units a target lot can carry
        n_pre = min(h_plus, sum(b_pre_units.values()))
        if len(prior) == 1 and held_at_lo <= UNIT_TOL:
            n_pre = 0.0
        n_post = sum(avail[b.seq] for b in post)
        cap = n_pre + n_post if o1 == "a" else max(n_pre, n_post)
        # serve fresh loss units, then carried units
        lam = loss_total / q_minus if q_minus > UNIT_TOL else 0.0
        n_fresh = min(q_minus, cap)
        deferred = n_fresh * lam
        year_result[tr.date.year] += (q_minus - n_fresh) * lam
        room = cap - n_fresh
        for _seq, u, amt in carried:
            take = min(u, room)
            deferred += amt * take / u if u > 0 else 0.0
            year_result[tr.date.year] += amt * (u - take) / u if u > 0 else 0.0
            room -= take
        n_attach = cap - room
        # attach to repurchased units: prior (most recent first, up to n_pre), then posterior
        targets = [(b.seq, b_pre_units[b.seq]) for b in sorted(prior, key=lambda b: -b.seq)]
        targets = _cap_list(targets, n_pre) + [(b.seq, avail[b.seq]) for b in post]
        left = n_attach
        for seq, u in targets:
            if left <= UNIT_TOL:
                break
            take = min(u, left)
            att[seq] += deferred * take / n_attach
            # O2-b can stack several deferrals on the same units: carried units never exceed the lot
            att_units[seq] = min(att_units[seq] + take, limit[seq])
            if o2 == "a":
                avail[seq] -= take
            left -= take
    year_result[-1] = sum(att.values())
    return dict(year_result)


def fifo_results(trades: list[Trade]) -> dict[int, float]:
    """Two-month rule off (secondary_runs.md §7a): each sale's net FIFO result (the sum of its
    slice results, LIRPF art. 37.2 and 35) recognized in the sale's year; nothing is deferred, so
    the key -1 is 0. A comparison scenario only: the rule is law (art. 33.5.f)."""
    led = LotLedger()
    year_result: dict[int, float] = defaultdict(float)
    for tr in sorted(trades, key=lambda t: t.seq):
        if tr.side == "buy":
            led.buy("x", tr.date, tr.units, tr.gross + tr.fee)
        else:
            slices = led.sell("x", tr.units, tr.gross - tr.fee)
            year_result[tr.date.year] += sum(s.result for s in slices)
    year_result[-1] = 0.0
    return dict(year_result)


def _cap_list(items: list[tuple[int, float]], total: float) -> list[tuple[int, float]]:
    out, left = [], total
    for seq, u in items:
        if left <= UNIT_TOL:
            break
        out.append((seq, min(u, left)))
        left -= min(u, left)
    return out
