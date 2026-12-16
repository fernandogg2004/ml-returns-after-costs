"""6(h2) run script (evaluation.md §6.3): resumable per-job files reproduce harness.run."""

from __future__ import annotations

import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from project.evaluation import harness
from project.evaluation.harness import RunState, Setting, run
from project.simulator.engine import Costs
from tests.evaluation.test_harness import SCALE, store

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts" / "phase6"))
import confirmatory_e as ce  # type: ignore[import-not-found]

S = store()
TER = {c: 0.0015 for c in S.daily.columns}
ST = Setting(horizon=5, params={"P3": {"delta": 0.25}}, costs=Costs(1.0, 0.0, 0.001),
             p0_half_spread=0.0002)  # fmt: skip
C0S = [100.0, 2500.0]


@pytest.mark.parametrize("workers", [1, 2])
def test_job_files_reassemble_to_harness_run(tmp_path: Path, workers: int) -> None:
    rs = RunState(S, ST, ce.POLICIES, C0S, TER, SCALE, 2.0)
    jobs = ce.seed_jobs(11, 3, 2, 4)
    ce.run_jobs(rs, jobs[:2], tmp_path, workers)  # an "interrupted" run ...
    ce.run_jobs(rs, jobs, tmp_path, workers)  # ... resumes: only jobs 2 and 3 are computed
    w, bad, digest = ce.assemble(tmp_path, len(jobs))
    ref = run(S, ce.POLICIES, C0S, ST, TER, SCALE, 2.0, seed=11, b=3, m=2, m0=4)
    np.testing.assert_array_equal(w[0], ref["point_wealth"])
    np.testing.assert_array_equal(np.stack(w[1:]), ref["rep_wealth"])
    np.testing.assert_array_equal(np.stack(bad[1:]), ref["rep_violations"])
    assert len(digest) == 16 and digest == ce.assemble(tmp_path, len(jobs))[2]


def test_summarize_differences_and_levels(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ce, "C0S", C0S)
    ref = run(S, ce.POLICIES, C0S, ST, TER, SCALE, 2.0, seed=3, b=4, m=3, m0=5)
    w = [ref["point_wealth"], *ref["rep_wealth"]]
    bad = [ref["point_violations"], *ref["rep_violations"]]
    summ, reps = ce.summarize(w, bad)
    assert reps.shape == (4, 4, 2)
    pt = np.array(summ["ce"])
    for name, (i, j, alpha, hyp, _) in ce.COMPARISONS.items():
        c = summ["comparisons"][name]
        np.testing.assert_allclose(c["delta"], pt[i] - pt[j])
        assert (c["alpha"], c["hypothesis"]) == (alpha, hyp)
        ok = ~np.array(c["excluded"])
        assert (np.array(c["lower"])[ok] <= np.array(c["delta"])[ok]).all()
    assert [v[3] for v in ce.COMPARISONS.values()] == ["H4", "H4", "H5"]
    assert [v[2] for v in ce.COMPARISONS.values()] == [0.025, 0.025, 0.05]


def test_a_failing_job_cancels_the_queue(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The first exception propagates and cancels queued jobs; it once ran all of them silently.

    A thread pool stands in for the process pool so the test can count _replicate calls. To make
    the count independent of thread scheduling, every good job waits at a gate that opens only
    inside shutdown, after the queue has been cancelled: so at most job 0 and one blocked job per
    worker can ever start (the old loop ran all 21)."""
    calls = []
    real = harness._replicate
    gate = threading.Event()

    def counted(job: tuple[np.random.SeedSequence, bool, int]) -> tuple[np.ndarray, np.ndarray]:
        calls.append(job)
        if job[2] != -1:
            assert gate.wait(timeout=60), "the queue was never shut down"
        return real(job)

    class GatedPool(ThreadPoolExecutor):
        def shutdown(self, wait: bool = True, *, cancel_futures: bool = False) -> None:
            super().shutdown(wait=False, cancel_futures=cancel_futures)
            gate.set()  # release the running jobs only after the queue is cancelled
            super().shutdown(wait=wait)

    monkeypatch.setattr(harness, "_replicate", counted)
    monkeypatch.setattr(ce, "ProcessPoolExecutor", GatedPool)
    rs = RunState(S, ST, ce.POLICIES, C0S, TER, SCALE, 2.0)
    jobs = ce.seed_jobs(11, 20, 2, 4)
    jobs[0] = (jobs[0][0], False, -1)  # m = -1: index_paths raises
    with pytest.raises(ValueError):
        ce.run_jobs(rs, jobs, tmp_path, 2)
    assert len(calls) <= 3  # job 0 + at most one blocked job per worker
