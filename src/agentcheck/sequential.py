"""Sequential testing: stop paying for trials once a regression is certain.

`compare` needs two full runs. With a real model every trial costs money and time, and a
blatant regression is visible long before the last trial. `sequential_gate` runs the
candidate agent in small batches against a saved baseline and, after each batch (a
"look"), tests every case. As soon as one case is a confirmed regression the verdict is
already "fail", so it stops.

Peeking after every batch inflates false alarms if you reuse the same alpha each time:
with 5 looks at alpha = 0.05 each, the real false-alarm rate can approach 20%. We avoid
that with an alpha-spending function: the total budget `alpha` is split across looks in
the O'Brien-Fleming shape (Lan & DeMets, 1983), which spends almost nothing early, so
only overwhelming evidence stops a run at the first look. Each look's share is split
again across cases (Bonferroni). By the union bound, the chance of *any* false
regression over all looks and cases is at most `alpha`.

Note the asymmetry: proving a regression can happen early, but proving the *absence* of
one needs far more trials than a typical eval budget, so a good change always runs to
`max_trials`. Sequential testing makes bad changes cheap, not good ones.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from statistics import NormalDist

from pydantic import BaseModel

from .runner import RunResult, TrialResult, build_run, load_agent, run_jobs
from .stats import fisher_exact_less
from .suite import Suite

_N = NormalDist()


def obrien_fleming_spent(t: float, alpha: float) -> float:
    """Cumulative alpha spent at information fraction t in (0, 1] (Lan-DeMets OBF form)."""
    if t <= 0:
        return 0.0
    t = min(t, 1.0)
    return 2 - 2 * _N.cdf(_N.inv_cdf(1 - alpha / 2) / math.sqrt(t))


class SeqCase(BaseModel):
    id: str
    regressed: bool
    decided_at: int | None  # head trials when the regression was confirmed
    base_passes: int
    base_n: int
    head_passes: int
    head_n: int
    p_value: float  # one-sided Fisher p at the last look

    @property
    def delta(self) -> float:
        if not self.head_n:
            return 0.0
        return self.head_passes / self.head_n - self.base_passes / self.base_n


class SeqLook(BaseModel):
    look: int
    trials: int  # head trials per case so far
    alpha_this_look: float  # spent at this look, before splitting across cases
    alpha_spent: float  # cumulative
    regressed: int


class SequentialResult(BaseModel):
    head: RunResult
    cases: list[SeqCase]
    looks: list[SeqLook]
    alpha: float
    min_effect: float
    max_trials: int
    batch: int
    unbaselined: list[str]

    @property
    def regressed_cases(self) -> list[SeqCase]:
        return [c for c in self.cases if c.regressed]

    @property
    def failed(self) -> bool:
        return bool(self.regressed_cases)

    @property
    def stopped_early(self) -> bool:
        return bool(self.looks) and self.looks[-1].trials < self.max_trials

    @property
    def trials_used(self) -> int:
        return sum(c.head_n for c in self.cases)

    @property
    def trials_budget(self) -> int:
        return self.max_trials * len(self.cases)


def sequential_gate(
    suite: Suite,
    agent_ref: str,
    baseline: RunResult,
    max_trials: int = 10,
    batch: int = 2,
    alpha: float = 0.05,
    min_effect: float = 0.05,
    judge: object | None = None,
    judge_name: str | None = None,
    concurrency: int = 8,
    seed: int = 0,
    stop_on_regression: bool = True,
    on_trial: Callable[[str, TrialResult], None] | None = None,
) -> SequentialResult:
    """Run `agent_ref` in batches of `batch` trials per case, up to `max_trials`.

    With `stop_on_regression` (the default) the whole gate stops at the first confirmed
    regression. Without it, regressed cases stop and the rest keep running, which costs
    more but reports every regression.
    """
    if batch < 1 or max_trials < 1:
        raise ValueError("batch and max_trials must be >= 1")
    agent = load_agent(agent_ref)
    base = {c.id: c for c in baseline.cases}
    cases = [c for c in suite.cases if c.id in base]
    unbaselined = [c.id for c in suite.cases if c.id not in base]
    m = max(1, len(cases))

    results: dict[str, list[TrialResult]] = {c.id: [] for c in cases}
    decided_at: dict[str, int | None] = {c.id: None for c in cases}
    pvals: dict[str, float] = {c.id: 1.0 for c in cases}
    looks: list[SeqLook] = []
    spent = 0.0
    n = 0

    while n < max_trials:
        pending = [c for c in cases if decided_at[c.id] is None]
        if not pending or (stop_on_regression and len(pending) < len(cases)):
            break
        step = min(batch, max_trials - n)
        jobs = [(c, t) for c in pending for t in range(n, n + step)]
        for case_id, res in run_jobs(agent, jobs, judge, concurrency, seed, on_trial):
            results[case_id].append(res)
        n += step

        new_spent = obrien_fleming_spent(n / max_trials, alpha)
        a_look, spent = new_spent - spent, new_spent
        for c in pending:
            b = base[c.id]
            hp = sum(r.passed for r in results[c.id])
            pvals[c.id] = fisher_exact_less(hp, n, b.passes, b.n)
            if pvals[c.id] < a_look / m and hp / n - b.pass_rate <= -min_effect:
                decided_at[c.id] = n

        looks.append(
            SeqLook(
                look=len(looks) + 1,
                trials=n,
                alpha_this_look=a_look,
                alpha_spent=spent,
                regressed=sum(v is not None for v in decided_at.values()),
            )
        )

    return SequentialResult(
        head=build_run(suite, agent_ref, cases, results, max_trials, seed, judge_name),
        cases=[
            SeqCase(
                id=c.id,
                regressed=decided_at[c.id] is not None,
                decided_at=decided_at[c.id],
                base_passes=base[c.id].passes,
                base_n=base[c.id].n,
                head_passes=sum(r.passed for r in results[c.id]),
                head_n=len(results[c.id]),
                p_value=pvals[c.id],
            )
            for c in cases
        ],
        looks=looks,
        alpha=alpha,
        min_effect=min_effect,
        max_trials=max_trials,
        batch=batch,
        unbaselined=unbaselined,
    )
