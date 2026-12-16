"""Dashboard smoke test: every page renders without an exception at
several capitals, and no page recommends a policy (§0 rule 4)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

# AppTest runs an asyncio loop, which on Windows needs a local socket pair. Allow sockets but
# only to loopback: any connection to another host still fails (the no-network rule holds).
pytestmark = [pytest.mark.enable_socket, pytest.mark.allow_hosts(["127.0.0.1", "::1"])]

APP = Path(__file__).parents[2] / "app"
sys.path.insert(0, str(APP))
VIEWS = sorted((APP / "views").glob("*.py"))


def text_of(at: AppTest) -> str:
    parts = [m.value for m in at.markdown] + [t.value for t in at.title]
    parts += [s.value for s in at.subheader] + [c.value for c in at.caption]
    parts += [h.value for h in at.header]
    return "\n".join(str(p) for p in parts)


def test_there_are_eight_pages() -> None:
    assert len(VIEWS) == 9  # the story + eight under the hood


@pytest.mark.parametrize("view", VIEWS, ids=[v.stem for v in VIEWS])
@pytest.mark.parametrize("c0", [50.0, 1000.0, 50000.0])
def test_page_renders_and_recommends_nothing(view: Path, c0: float) -> None:
    at = AppTest.from_file(str(view), default_timeout=60)
    at.session_state["c0"] = c0
    at.run()
    assert not at.exception, at.exception
    assert "recommend" not in text_of(at).lower()


def test_answer_page_states_h5_at_the_chosen_capital() -> None:
    at = AppTest.from_file(str(APP / "views/answer.py"), default_timeout=60)
    at.session_state["c0"] = 10000.0
    at.run()
    t = text_of(at)
    assert "€377" in t and "lies above zero" in t  # H5 lower band end at €10k (note)
    at.session_state["c0"] = 50000.0
    at.run()
    assert "contains zero: the data cannot tell the no-trade band (P3)" in text_of(at)


def test_home_builds_navigation() -> None:
    at = AppTest.from_file(str(APP / "Home.py"), default_timeout=60)
    at.run()
    assert not at.exception, at.exception


@pytest.mark.parametrize(
    ("c0", "monthly", "paid"),
    [(50.0, "Trading every month lost.", "€12,050"),
     (10000.0, "Trading every month lost.", "€22,000"),
     (50000.0, "Trading every month scored lower, but not clearly.", "€62,000")],
)  # fmt: skip
def test_story_verdicts_follow_the_bands(c0: float, monthly: str, paid: str) -> None:
    """H5's band excludes 0 up to EUR 10,000 and not at EUR 50,000 (confirmatory note)."""
    at = AppTest.from_file(str(APP / "views/story.py"), default_timeout=60)
    at.session_state["c0"] = c0
    at.run()
    assert not at.exception, at.exception
    t = text_of(at)
    assert monthly in t and paid in t
    assert "too close to call" in t  # H4 contains zero at every capital
    assert "for every start up to €10,000" in t
    assert "apart from it either way, at any starting amount" in t


def test_story_picker_sets_the_shared_capital() -> None:
    at = AppTest.from_file(str(APP / "views/story.py"), default_timeout=60)
    at.run()
    at.session_state["story_c0"] = 10000.0
    at.run()
    assert "€22,000" in text_of(at)
