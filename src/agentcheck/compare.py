"""Compare a baseline run with a candidate run and decide if anything regressed."""

from __future__ import annotations

from pydantic import BaseModel

from .runner import RunResult
from .stats import bootstrap_delta, fisher_exact_less, holm


class CaseDiff(BaseModel):
    id: str
    base_passes: int
    base_n: int
    head_passes: int
    head_n: int
    p_value: float  # one-sided: head worse than base
    p_adjusted: float  # Holm-corrected across cases
    regressed: bool

    @property
    def base_rate(self) -> float:
        return self.base_passes / self.base_n if self.base_n else 0.0

    @property
    def head_rate(self) -> float:
        return self.head_passes / self.head_n if self.head_n else 0.0

    @property
    def delta(self) -> float:
        return self.head_rate - self.base_rate


class Comparison(BaseModel):
    base_agent: str
    head_agent: str
    alpha: float
    min_effect: float
    delta: float
    ci_low: float
    ci_high: float
    suite_regressed: bool
    cases: list[CaseDiff]
    added: list[str]
    removed: list[str]
    base_cost_usd: float
    head_cost_usd: float

    @property
    def regressed_cases(self) -> list[CaseDiff]:
        return [c for c in self.cases if c.regressed]

    @property
    def failed(self) -> bool:
        return self.suite_regressed or bool(self.regressed_cases)


def compare_runs(
    base: RunResult, head: RunResult, alpha: float = 0.05, min_effect: float = 0.05
) -> Comparison:
    """A regression must be both statistically significant and large enough to matter.

    * suite level: the bootstrap CI of the mean pass-rate change lies entirely below 0,
      and the point estimate is worse than -min_effect
    * case level: Holm-adjusted one-sided Fisher p-value < alpha
    """
    base_by_id = {c.id: c for c in base.cases}
    head_by_id = {c.id: c for c in head.cases}
    shared = [cid for cid in base_by_id if cid in head_by_id]

    pvals = [
        fisher_exact_less(
            head_by_id[cid].passes, head_by_id[cid].n, base_by_id[cid].passes, base_by_id[cid].n
        )
        for cid in shared
    ]
    adjusted = holm(pvals) if pvals else []

    diffs = []
    for cid, p, p_adj in zip(shared, pvals, adjusted, strict=True):
        b, h = base_by_id[cid], head_by_id[cid]
        diffs.append(
            CaseDiff(
                id=cid,
                base_passes=b.passes,
                base_n=b.n,
                head_passes=h.passes,
                head_n=h.n,
                p_value=p,
                p_adjusted=p_adj,
                regressed=p_adj < alpha and (h.pass_rate - b.pass_rate) <= -min_effect,
            )
        )

    delta, lo, hi = bootstrap_delta(
        [base_by_id[c].pass_rate for c in shared],
        [head_by_id[c].pass_rate for c in shared],
        alpha=alpha,
    )
    return Comparison(
        base_agent=base.agent,
        head_agent=head.agent,
        alpha=alpha,
        min_effect=min_effect,
        delta=delta,
        ci_low=lo,
        ci_high=hi,
        suite_regressed=hi < 0 and delta <= -min_effect,
        cases=diffs,
        added=[c for c in head_by_id if c not in base_by_id],
        removed=[c for c in base_by_id if c not in head_by_id],
        base_cost_usd=base.total_cost_usd,
        head_cost_usd=head.total_cost_usd,
    )
