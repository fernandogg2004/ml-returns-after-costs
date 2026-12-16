"""Dashboard charts: pure Altair builders, tidy DataFrame in, chart out.

Marks: 2 px lines, >= 8 px points, bands as light area fills, a
solid zero rule, a log-C0 axis, one y-scale per panel, a tooltip on every mark, and direct
end labels where there are <= 4 series. Colours: the paper's policy colours; the Shapley parts
use three further hues (validated all-pairs; below 3:1 contrast, so they always carry direct
labels and a table).
"""

from __future__ import annotations

import altair as alt
import pandas as pd

POLICY = {"P0": "#6e7781", "P1": "#c0392b", "P2": "#2471a3", "P3": "#1e8449", "P4": "#7d3c98",
          "target w*": "#1f2328"}  # fmt: skip
PART = {"frictionless gap": "#6e7781", "€1 order fee": "#257de0", "spread": "#f47230",
        "IRPF tax": "#00b894", "total": "#1f2328"}  # fmt: skip
ACCENT, INK, RULE = "#1e8449", "#1f2328", "#d8dee4"
C0_AXIS = alt.X("c0:Q", scale=alt.Scale(type="log"), title="Initial capital C₀ (€)",
                axis=alt.Axis(values=[50, 100, 250, 500, 1000, 2500, 5000, 10000, 25000, 50000],
                              format="~s", grid=False))  # fmt: skip
EUR = ",.0f"


def _zero() -> alt.Chart:
    return alt.Chart(pd.DataFrame({"y": [0.0]})).mark_rule(color=INK, strokeWidth=1).encode(y="y:Q")


def _marker(c0: float) -> alt.Chart:
    """Vertical rule at the capital the reader selected."""
    d = pd.DataFrame({"c0": [c0]})
    return alt.Chart(d).mark_rule(color=ACCENT, strokeWidth=2, strokeDash=[4, 3]).encode(x="c0:Q")


def band_panel(d: pd.DataFrame, c0: float, color: str, title: str) -> alt.LayerChart:
    """One comparison: simultaneous band (area), Delta-hat (line + points), zero, selected C0.
    y is Delta-hat as % of the money paid in; the tooltip gives euros as well."""
    base = alt.Chart(d).encode(x=C0_AXIS)
    tip = [alt.Tooltip("c0:Q", title="C₀ (€)", format=EUR),
           alt.Tooltip("delta:Q", title="Δ̂ (€)", format=EUR),
           alt.Tooltip("lower:Q", title="band low (€)", format=EUR),
           alt.Tooltip("upper:Q", title="band high (€)", format=EUR),
           alt.Tooltip("delta_pct:Q", title="Δ̂ (% of paid)", format=".1f"),
           alt.Tooltip("excludes_zero:N", title="band excludes 0")]  # fmt: skip
    yt = "Δ̂ CE, % of money paid in"
    y = alt.Y("delta_pct:Q", title=yt)
    area = base.mark_area(color=color, opacity=0.18).encode(y=alt.Y("lower_pct:Q", title=yt),
                                                           y2="upper_pct:Q")  # fmt: skip
    line = base.mark_line(color=color, strokeWidth=2).encode(y=y)
    pts = base.mark_point(color=color, filled=True, size=64).encode(y=y, tooltip=tip)
    return alt.layer(area, _zero(), line, pts, _marker(c0)).properties(title=title, height=260)


def bands_chart(b: pd.DataFrame, c0: float) -> alt.HConcatChart:
    """The headline: the three confirmatory comparisons side by side, each on its own y."""
    panels = [band_panel(g, c0, POLICY[k[:2]], f"{g.label.iloc[0]} ({g.hypothesis.iloc[0]})")
              for k, g in b.groupby("comparison", sort=False)]  # fmt: skip
    return alt.hconcat(*[p.properties(width=170) for p in panels])


def lines_chart(d: pd.DataFrame, series: str, y: str, y_title: str, colors: dict[str, str],
                c0: float, band: tuple[str, str] | None = None,
                fmt: str = ".1f") -> alt.LayerChart:  # fmt: skip
    """Several series against C0 with direct end labels; optional band (lower, upper)."""
    keys = [k for k in colors if k in set(d[series])]
    col = alt.Color(f"{series}:N", scale=alt.Scale(domain=keys, range=[colors[k] for k in keys]),
                    legend=alt.Legend(title=None, orient="top"))  # fmt: skip
    base = alt.Chart(d).encode(x=C0_AXIS, color=col)
    tip = [alt.Tooltip(f"{series}:N", title=""), alt.Tooltip("c0:Q", title="C₀ (€)", format=EUR),
           alt.Tooltip(f"{y}:Q", title=y_title, format=fmt)]  # fmt: skip
    layers = []
    if band:
        layers.append(base.mark_area(opacity=0.12).encode(y=alt.Y(f"{band[0]}:Q", title=y_title),
                                                          y2=f"{band[1]}:Q"))  # fmt: skip
    yy = alt.Y(f"{y}:Q", title=y_title)
    layers += [_zero(), base.mark_line(strokeWidth=2).encode(y=yy),
               base.mark_point(filled=True, size=64).encode(y=yy, tooltip=tip)]  # fmt: skip
    if len(keys) <= 4:  # direct labels at the right end
        last = d[d.c0 == d.c0.max()]
        layers.append(alt.Chart(last).mark_text(align="left", dx=8, color=INK).encode(
            x=C0_AXIS, y=f"{y}:Q", text=f"{series}:N"))  # fmt: skip
    layers.append(_marker(c0))
    return alt.layer(*layers).properties(height=300)


def forest_chart(s: pd.DataFrame, comparison: str, skip_clip: str = "h240") -> alt.LayerChart:
    """Secondary scenarios at one C0: nominal pointwise band (rule) and Delta-hat (point), as %
    of paid. The x-range is set by every scenario except `skip_clip` (h240's band is far wider
    than the rest, as in the paper's figure); its rule is clamped to the axis."""
    d = s[s.comparison == comparison].copy()
    order = d.scenario.tolist()
    color = POLICY[comparison[:2]]
    rest = d[d.scenario != skip_clip]
    # every point estimate stays inside the axis; only the excluded scenario's band is cut
    lo = min(float(rest.lower_pct.min()), float(d.delta_pct.min()))
    hi = max(float(rest.upper_pct.max()), float(d.delta_pct.max()))
    pad = 0.1 * (hi - lo)
    xt, sc = "Δ̂ CE, % of money paid in", alt.Scale(domain=[lo - pad, hi + pad], clamp=True)
    x = alt.X("delta_pct:Q", title=xt, scale=sc)
    base = alt.Chart(d).encode(
        y=alt.Y("scenario:N", sort=order, title=None, axis=alt.Axis(labelOverlap=False))
    )
    tip = [alt.Tooltip("scenario:N"), alt.Tooltip("delta_pct:Q", title="Δ̂ (%)", format=".1f"),
           alt.Tooltip("lower_pct:Q", title="low (%)", format=".1f"),
           alt.Tooltip("upper_pct:Q", title="high (%)", format=".1f")]  # fmt: skip
    rule = base.mark_rule(color=color, strokeWidth=2).encode(
        x=alt.X("lower_pct:Q", title=xt, scale=sc), x2="upper_pct:Q"
    )
    pts = base.mark_point(filled=True, size=64, color=color).encode(x=x, tooltip=tip)
    zero = alt.Chart(pd.DataFrame({"x": [0.0]})).mark_rule(color=INK).encode(x="x:Q")
    return alt.layer(rule, zero, pts).properties(height=22 * len(order))


def holdout_chart(h: pd.DataFrame, c0: float) -> alt.LayerChart:
    """Wealth by policy on the holdout path at one C0 (dots), with the money paid in (rule)."""
    d = h[h.c0 == c0]
    keys = [k for k in POLICY if k in set(d.policy)]
    base = alt.Chart(d).encode(y=alt.Y("policy:N", sort=keys, title=None))
    pts = base.mark_point(filled=True, size=120).encode(
        x=alt.X("wealth:Q", title="After-tax wealth at 2026-09 (€)", scale=alt.Scale(zero=False)),
        color=alt.Color("policy:N", scale=alt.Scale(domain=keys, range=[POLICY[k] for k in keys]),
                        legend=None),
        tooltip=[alt.Tooltip("policy:N"), alt.Tooltip("wealth:Q", format=EUR),
                 alt.Tooltip("paid:Q", title="paid in", format=EUR)])  # fmt: skip
    labels = base.mark_text(align="left", dx=10, color=INK).encode(
        x="wealth:Q", text=alt.Text("wealth:Q", format=EUR)
    )
    paid = alt.Chart(d.head(1)).mark_rule(color=INK, strokeDash=[2, 2]).encode(x="paid:Q")
    return alt.layer(paid, pts, labels).properties(height=180)


def worth_chart(d: pd.DataFrame, paid_in: float) -> alt.LayerChart:
    """Everyone's view: one horizontal bar per policy (CE in euros, plain names), a dashed rule
    at the money paid in, and the value printed at each bar's end. d: name, policy, ce."""
    keys = [k for k in POLICY if k in set(d.policy)]
    order = d.sort_values("policy").name.tolist()
    y = alt.Y("name:N", sort=order, title=None, axis=alt.Axis(labelFontSize=14, labelLimit=220))
    x = alt.X(
        "ce:Q",
        title="Sure amount a cautious saver would accept (€)",
        scale=alt.Scale(domain=[0, 1.25 * float(d.ce.max())]),
        axis=alt.Axis(format="~s"),
    )
    col = alt.Color("policy:N", scale=alt.Scale(domain=keys, range=[POLICY[k] for k in keys]),
                    legend=None)  # fmt: skip
    base = alt.Chart(d).encode(y=y)
    bars = base.mark_bar(height=26, cornerRadiusEnd=4).encode(
        x=x,
        color=col,
        tooltip=[
            alt.Tooltip("name:N", title=""),
            alt.Tooltip("ce:Q", title="sure amount (€)", format=EUR),
        ],
    )
    text = base.mark_text(align="left", dx=6, fontSize=14, fontWeight="bold", color=INK).encode(
        x="ce:Q", text=alt.Text("ce:Q", format=",.0f")
    )
    paid = (
        alt.Chart(pd.DataFrame({"paid": [paid_in]}))
        .mark_rule(color=INK, strokeDash=[5, 4], strokeWidth=2)
        .encode(x="paid:Q")
    )
    return alt.layer(bars, paid, text).properties(height=alt.Step(44))


def parts_chart(d: pd.DataFrame) -> alt.LayerChart:
    """Everyone's view: the Shapley parts of one gap as bars from zero, red where a part widens
    the gap and green where it narrows it. d: label (name and amount), delta."""
    d = d.assign(effect=["widens the gap" if v > 0 else "narrows the gap" for v in d.delta])
    y = alt.Y("label:N", sort=d.label.tolist(), title=None,
              axis=alt.Axis(labelFontSize=14, labelLimit=240))  # fmt: skip
    col = alt.Color("effect:N", scale=alt.Scale(domain=["widens the gap", "narrows the gap"],
                                                range=[POLICY["P1"], POLICY["P3"]]),
                    legend=alt.Legend(title=None, orient="top"))  # fmt: skip
    base = alt.Chart(d).encode(y=y)
    bars = base.mark_bar(height=24).encode(
        x=alt.X("delta:Q", title="€", axis=alt.Axis(format="~s")),
        color=col,
        tooltip=[alt.Tooltip("label:N", title=""), alt.Tooltip("delta:Q", title="€", format=EUR)],
    )
    return alt.layer(_zero_x(), bars).properties(height=alt.Step(44))


def _zero_x() -> alt.Chart:
    return alt.Chart(pd.DataFrame({"x": [0.0]})).mark_rule(color=INK).encode(x="x:Q")


def live_holdings_chart(d: pd.DataFrame) -> alt.Chart:
    """Live record: what one policy would hold in the decided month, EUR per asset, largest
    first, with the share in the tooltip. d: asset, eur, share (one policy)."""
    order = d.sort_values("eur", ascending=False).asset.tolist()
    return (
        alt.Chart(d)
        .mark_bar(height=18, cornerRadiusEnd=4, color=ACCENT)
        .encode(
            y=alt.Y("asset:N", sort=order, title=None),
            x=alt.X("eur:Q", title="€ held at the start of the month", axis=alt.Axis(format="~s")),
            tooltip=[
                alt.Tooltip("asset:N"),
                alt.Tooltip("eur:Q", title="€", format=",.2f"),
                alt.Tooltip("share:Q", format=".1%"),
            ],
        )
        .properties(height=alt.Step(24))
    )


def live_paths_chart(d: pd.DataFrame) -> alt.LayerChart:
    """Live record: account value by settled month for each policy (2 px lines, 8 px points),
    and the money paid in so far (dashed). d: month, policy, value, paid."""
    keys = [k for k in POLICY if k in set(d.policy)]
    x = alt.X("month:O", title=None)
    col = alt.Color("policy:N", scale=alt.Scale(domain=keys, range=[POLICY[k] for k in keys]),
                    legend=alt.Legend(title=None, orient="top"))  # fmt: skip
    base = alt.Chart(d).encode(x=x)
    lines = base.mark_line(strokeWidth=2, point=alt.OverlayMarkDef(size=64)).encode(
        y=alt.Y("value:Q", title="Account value at month end (€)", scale=alt.Scale(zero=False)),
        color=col,
        tooltip=[
            alt.Tooltip("month:O"),
            alt.Tooltip("policy:N"),
            alt.Tooltip("value:Q", format=EUR),
            alt.Tooltip("paid:Q", title="paid in", format=EUR),
        ],
    )
    paid = (
        alt.Chart(d.drop_duplicates("month"))
        .mark_line(color=INK, strokeDash=[5, 4], strokeWidth=2)
        .encode(x=x, y="paid:Q")
    )
    return alt.layer(paid, lines).properties(height=280)
