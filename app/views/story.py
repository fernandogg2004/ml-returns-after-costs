"""Everyone's view: the results in plain words, pictures and two charts.

Every number and every verdict below is computed from the committed results at the starting
amount the reader picks; nothing in the copy is typed in by hand."""

from __future__ import annotations

import re

import charts
import pictures as pic
import results as rs
import streamlit as st
import ui

CHOICES = [50.0, 1000.0, 10000.0, 50000.0]
CARD = ("background:#FFFFFF;border:1px solid #D9DFDC;border-radius:12px;padding:16px;"
        "display:flex;flex-direction:column;gap:6px")  # fmt: skip
WAYS = {"P0": "Buys the whole market once, then the same €100 every month. Never sells. "
              "Ignores the forecast.",
        "P1": "Every month, rebuilds the whole portfolio to match the forecast, selling and "
              "buying as needed.",
        "P2": "Never sells. Puts each month's €100 where the forecast points.",
        "P3": "Like the steerer, but sells or buys when a part drifts far from the forecast's "
              "mix."}  # fmt: skip


def html(s: str) -> None:
    st.markdown(s, unsafe_allow_html=True)


def grid(cells: list[str], min_px: int) -> str:
    style = f"display:grid;grid-template-columns:repeat(auto-fit,minmax({min_px}px,1fr));gap:12px"
    return f'<div style="{style}">' + "".join(cells) + "</div>"


def dot(policy: str) -> str:
    c = charts.POLICY[policy]
    return f'<span style="width:14px;height:14px;border-radius:7px;background:{c}"></span>'


def about(x: float) -> str:
    """A euro amount rounded to the nearest hundred, for 'about' sentences."""
    return ui.eur(round(abs(x), -2))


# --- the starting amount -------------------------------------------------------------------
if "story_c0" not in st.session_state:
    st.session_state["story_c0"] = ui.capital() if ui.capital() in CHOICES else 1000.0


def _sync() -> None:
    if st.session_state["story_c0"] is not None:
        st.session_state["c0"] = st.session_state["story_c0"]


TITLE = (
    '<h1 style="margin:0 0 12px;font-size:2.6rem;line-height:1.08">'
    "Can a computer's stock tips help a small saver?</h1>"
    '<p style="margin:0;font-size:1.15rem">We followed an imaginary saver in Spain for ten '
    "years, with and without a computer forecasting which parts of the stock market would do "
    "better next month. Then we added up what fees and taxes took.</p>"
)
html(pic.beside(pic.PIGGY, TITLE))
st.caption("Want the technical details? Open **Under the hood** with the arrow button at the "
           "top left.")  # fmt: skip

st.header("Meet the saver")
st.markdown(
    "Pick how much they start with. Every saver then adds **€100 a month for ten years**, "
    "pays **€1 for every trade**, and pays Spanish tax on any gains they sell."
)
st.segmented_control("Starting amount", CHOICES, format_func=ui.eur, key="story_c0",
                     on_change=_sync)  # fmt: skip
c0 = float(st.session_state["story_c0"] or 1000.0)
paid = rs.paid(c0)
html(grid([f'<div style="{CARD}"><span style="color:#55636A">{k}</span>'
           f'<strong style="font-size:1.8rem">{v}</strong></div>'
           for k, v in (("Starts with", ui.eur(c0)), ("Adds over 10 years", ui.eur(paid - c0)),
                        ("Puts in altogether", ui.eur(paid)))], 180))  # fmt: skip

st.header("Four ways to invest the same money")
html(
    grid(
        [
            f'<div style="{CARD}"><div style="display:flex;align-items:center;gap:10px">'
            f'{dot(p)}<strong style="font-size:1.15rem">{rs.NAMES[p]}</strong></div>'
            f'<span style="color:#3A4A50">{t}</span></div>'
            for p, t in WAYS.items()
        ],
        260,
    )
)
st.caption("The last three use the computer's forecast. A fifth, more complex method is in "
           "Under the hood.")  # fmt: skip

# --- what each way was worth ---------------------------------------------------------------
st.header("What each way was worth after ten years")
st.markdown("Results are uncertain, so we score each way by the **sure amount** a cautious saver "
            "would accept instead of taking their chances. Higher is better. The dashed line is "
            f"the money put in: {ui.eur(paid)}.")  # fmt: skip
ce = rs.ce()
here = ce[ce.c0 == c0].assign(name=lambda d: d.policy.map(rs.NAMES))
st.altair_chart(charts.worth_chart(here, paid), width="stretch")

b = rs.bands()
bb = b[b.c0 == c0].set_index("comparison")
h5, h4 = bb.loc["P3-P1"], bb.loc["P3-P0"]
if h5.lower > 0:
    monthly = (
        pic.CROSS,
        f"**Trading every month lost.** Starting with {ui.eur(c0)}, it ended "
        "clearly behind the patient adjuster: the data leave little room for luck here.",
    )
else:
    monthly = (pic.EVEN, f"**Trading every month scored lower, but not clearly.** Starting with "
               f"{ui.eur(c0)}, the data cannot rule out luck.")  # fmt: skip
side = "below" if h4.delta < 0 else "above"
if h4.lower <= 0 <= h4.upper:
    careful = (pic.EVEN, "**The careful ways ended close to the simple plan, too close to "
               f"call.** The patient adjuster scored {ui.eur(abs(h4.delta))} {side} the simple "
               f"plan, but the uncertainty runs from about {about(h4.lower)} below to "
               f"{about(h4.upper)} above.")  # fmt: skip
else:
    careful = (
        pic.TICK if h4.lower > 0 else pic.CROSS,
        f"**The patient adjuster scored clearly {side} the simple plan** here.",
    )
for icon, text in (monthly, careful):
    bold = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", text)
    html(pic.beside(icon, f'<p style="margin:0">{bold}</p>'))

# --- why -----------------------------------------------------------------------------------
st.header("Why trading every month did worse")
sh = rs.shapley("P3-P1")
sh = sh[sh.c0 == c0]
total = float(sh[sh.part == "total"].delta.iloc[0])
parts = sh[sh.part != "total"].copy()
plain = {"frictionless gap": "Following the forecast itself", "€1 order fee": "€1 trading fees",
         "spread": "Buy-sell price gap", "IRPF tax": "Tax"}  # fmt: skip
parts["label"] = [f"{plain[p]}  ({'+' if v > 0 else '−'}{ui.eur(abs(v))})"
                  for p, v in zip(parts.part, parts.delta, strict=True)]  # fmt: skip
st.markdown(f"Starting with {ui.eur(c0)}, the monthly trader ended about {about(h5.delta)} behind "
            "the patient adjuster. A separate run switched each cost on and off to split that "
            f"gap into its causes (in that run the parts add up to {ui.eur(total)}).")  # fmt: skip
st.altair_chart(charts.parts_chart(parts), width="stretch")
own = float(parts[parts.part == "frictionless gap"].delta.iloc[0])
tax = float(parts[parts.part == "IRPF tax"].delta.iloc[0])
st.markdown(
    f"{'Most' if own > total / 2 else 'Part'} of the gap was there **before any costs**: the "
    "forecasts were too weak to be worth following that closely. The €1 fees and the buy-sell "
    f"price gap made it wider. Tax made it slightly {'smaller' if tax < 0 else 'larger'}."
)

# --- the forecasts -------------------------------------------------------------------------
la = rs.layer_a()
sure = (la["Holm p"] < 0.05).any()
html(pic.beside(pic.FORECAST, (
    '<h2 style="margin:0 0 8px">How good were the forecasts?</h2><p style="margin:0">'
    + ("At least one model showed an edge that passed our test."
       if sure else "A little better than a coin toss, but so little that the difference could "
       "be luck. In 24 years of tests (2000 to 2023), neither the simple model nor the more "
       "complex one showed an edge we could be sure of.") + "</p>")))  # fmt: skip

# --- the holdout ---------------------------------------------------------------------------
st.header("The real-world check: the last three years")
ho = rs.holdout()
ho = ho[ho.c0 == c0]
html(pic.beside(pic.LOCK, (
    "<p style='margin:0'>We kept October 2023 to September 2026 locked away and opened it once, "
    f"at the very end. A saver who started with {ui.eur(c0)} had put in "
    f"{ui.eur(float(ho.paid.iloc[0]))}. They ended with:</p>")))  # fmt: skip
html(grid([f'<div style="{CARD}">{dot(p)}<span style="color:#55636A;line-height:1.25">'
           f'{rs.NAMES[p]}</span><strong style="font-size:1.5rem">{ui.eur(w)}</strong></div>'
           for p, w in zip(ho.policy, ho.wealth, strict=True)], 128))  # fmt: skip
st.caption("This is one three-year stretch. It shows what happened, not what to expect next time.")

# --- meaning -------------------------------------------------------------------------------
st.header("What this means, and what it doesn't")
h5all = b[b.comparison == "P3-P1"].sort_values("c0")
upto = 0.0
for c, lo in zip(h5all.c0, h5all.lower, strict=True):
    if lo <= 0:
        break
    upto = c
st.markdown(f"**It means:** for a small saver paying €1 a trade, rebuilding the portfolio every "
            "month to follow these forecasts cost a lot, for every start up to "
            f"{ui.eur(upto)}.")  # fmt: skip
h4_clear = b[b.hypothesis == "H4"].excludes_zero.any()
st.markdown("**It doesn't mean** that forecasts are useless, or that the simple plan is proven "
            "best." + ("" if h4_clear else " We could not tell the careful ways apart from it "
                       "either way, at any starting amount."))  # fmt: skip
st.caption("This is research, not advice. It does not tell anyone what to invest in.")
