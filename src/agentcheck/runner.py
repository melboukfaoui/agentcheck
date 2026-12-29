"""Runs every case of a suite N times, in parallel, and scores each run."""

from __future__ import annotations

import hashlib
import importlib
import subprocess
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

from pydantic import BaseModel, Field

from .assertions import AssertionResult, CheckContext, evaluate
from .stats import pass_hat_k, wilson_interval
from .suite import Case, Suite
from .trace import Trace, Tracer

AgentFn = Callable[[str, Tracer], str]


class TrialResult(BaseModel):
    trial: int
    passed: bool
    assertions: list[AssertionResult]
    trace: Trace


class CaseResult(BaseModel):
    id: str
    input: str = ""
    tags: list[str] = Field(default_factory=list)
    trials: list[TrialResult]

    @property
    def n(self) -> int:
        return len(self.trials)

    @property
    def passes(self) -> int:
        return sum(t.passed for t in self.trials)

    @property
    def pass_rate(self) -> float:
        return self.passes / self.n if self.n else 0.0

    @property
    def flaky(self) -> bool:
        return 0 < self.passes < self.n


class RunResult(BaseModel):
    suite: str
    agent: str
    created_at: str
    git_sha: str | None = None
    trials_per_case: int
    seed: int = 0
    judge: str | None = None
    cases: list[CaseResult]

    @property
    def pass_rate(self) -> float:
        """Mean of per-case pass rates (every case weighs the same)."""
        return sum(c.pass_rate for c in self.cases) / len(self.cases) if self.cases else 0.0

    @property
    def total_passes(self) -> int:
        return sum(c.passes for c in self.cases)

    @property
    def total_trials(self) -> int:
        return sum(c.n for c in self.cases)

    def pass_rate_ci(self) -> tuple[float, float]:
        return wilson_interval(self.total_passes, self.total_trials)

    def pass_hat_k(self, k: int | None = None) -> float:
        k = k or self.trials_per_case
        rates = [pass_hat_k(c.passes, c.n, k) for c in self.cases if c.n >= k]
        return sum(rates) / len(rates) if rates else 0.0

    @property
    def total_cost_usd(self) -> float:
        return sum(t.trace.cost_usd for c in self.cases for t in c.trials)

    def latency_percentile(self, q: float) -> float:
        lat = sorted(t.trace.latency_ms for c in self.cases for t in c.trials)
        if not lat:
            return 0.0
        return lat[min(len(lat) - 1, int(q * len(lat)))]


def load_agent(ref: str) -> AgentFn:
    """Import an agent from 'package.module:function'."""
    module_name, _, attr = ref.partition(":")
    if not attr:
        raise ValueError(f"agent must look like 'module:function', got {ref!r}")
    return getattr(importlib.import_module(module_name), attr)


def _seed(case_id: str, trial: int, run_seed: int = 0) -> int:
    return int(hashlib.sha256(f"{run_seed}:{case_id}:{trial}".encode()).hexdigest()[:8], 16)


def run_trial(
    agent: AgentFn, case: Case, trial: int, judge: object | None, run_seed: int = 0
) -> TrialResult:
    tracer = Tracer(trial=trial, seed=_seed(case.id, trial, run_seed))
    start = time.perf_counter()
    try:
        output, error = str(agent(case.input, tracer)), None
    except Exception as exc:  # agent crashes are failures, recorded with the reason
        output, error = "", f"{type(exc).__name__}: {exc}"
    trace = tracer.finish(output, (time.perf_counter() - start) * 1000, error)

    if error:
        results = [AssertionResult(kind="agent_error", passed=False, detail=error)]
    else:
        ctx = CheckContext(case_input=case.input, judge=judge)
        results = [evaluate(e, trace, ctx) for e in case.expect]
    passed = all(r.passed for r in results if not r.skipped)
    return TrialResult(trial=trial, passed=passed, assertions=results, trace=trace)


def _git_sha() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=2
        )
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def run_suite(
    suite: Suite,
    agent_ref: str,
    trials: int | None = None,
    concurrency: int = 8,
    judge: object | None = None,
    judge_name: str | None = None,
    tags: list[str] | None = None,
    seed: int = 0,
    on_trial: Callable[[str, TrialResult], None] | None = None,
) -> RunResult:
    agent = load_agent(agent_ref)
    n = trials or suite.trials
    cases = [c for c in suite.cases if not tags or set(tags) & set(c.tags)]

    results: dict[str, list[TrialResult]] = {c.id: [] for c in cases}
    jobs = [(case, t) for case in cases for t in range(n)]
    for case_id, res in run_jobs(agent, jobs, judge, concurrency, seed, on_trial):
        results[case_id].append(res)
    return build_run(suite, agent_ref, cases, results, n, seed, judge_name)


def run_jobs(
    agent: AgentFn,
    jobs: list[tuple[Case, int]],
    judge: object | None = None,
    concurrency: int = 8,
    seed: int = 0,
    on_trial: Callable[[str, TrialResult], None] | None = None,
) -> list[tuple[str, TrialResult]]:
    """Run (case, trial index) jobs in a thread pool. Returns results in job order."""

    def work(job: tuple[Case, int]) -> tuple[str, TrialResult]:
        case, t = job
        res = run_trial(agent, case, t, judge, seed)
        if on_trial:
            on_trial(case.id, res)
        return case.id, res

    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        return list(pool.map(work, jobs))


def build_run(
    suite: Suite,
    agent_ref: str,
    cases: list[Case],
    results: dict[str, list[TrialResult]],
    trials_per_case: int,
    seed: int,
    judge_name: str | None,
) -> RunResult:
    return RunResult(
        suite=suite.name,
        agent=agent_ref,
        created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        git_sha=_git_sha(),
        trials_per_case=trials_per_case,
        seed=seed,
        judge=judge_name,
        cases=[
            CaseResult(
                id=c.id,
                input=c.input,
                tags=c.tags,
                trials=sorted(results[c.id], key=lambda r: r.trial),
            )
            for c in cases
        ],
    )
