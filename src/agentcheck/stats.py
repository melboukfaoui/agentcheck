"""Statistics for deciding whether a change to an agent is real or noise.

LLM agents are stochastic: the same input can pass on one run and fail on the next.
Comparing one run against another is therefore a hypothesis test, not a diff.

  * wilson_interval  - confidence interval for a pass rate (good at small n and near 0/1)
  * fisher_exact_less - per-case test: did the pass rate drop?
  * holm             - corrects for testing many cases at once
  * bootstrap_delta  - suite-level CI on the change in mean pass rate, resampling cases
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = successes / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def fisher_exact_less(head_pass: int, head_n: int, base_pass: int, base_n: int) -> float:
    """One-sided Fisher exact test. H1: head's pass rate is lower than base's.

    Conditions on the total number of passes and returns P(head passes <= observed)
    under the hypergeometric null of "no difference".
    """
    total_pass = head_pass + base_pass
    total_n = head_n + base_n
    if total_n == 0:
        return 1.0
    denom = math.comb(total_n, total_pass)
    lo = max(0, total_pass - base_n)
    p = 0.0
    for k in range(lo, head_pass + 1):
        p += math.comb(head_n, k) * math.comb(base_n, total_pass - k) / denom
    return min(1.0, p)


def holm(pvalues: Sequence[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values (controls family-wise error rate)."""
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted


def bootstrap_delta(
    base_rates: Sequence[float],
    head_rates: Sequence[float],
    iters: int = 10_000,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """Paired bootstrap over cases. Returns (mean delta, CI low, CI high) for head - base.

    Cases are the unit of resampling because trials within a case are correlated.
    """
    if len(base_rates) != len(head_rates):
        raise ValueError("base and head must cover the same cases")
    diffs = [h - b for b, h in zip(base_rates, head_rates, strict=True)]
    n = len(diffs)
    if n == 0:
        return (0.0, 0.0, 0.0)
    rng = random.Random(seed)
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(iters))
    lo = means[int(alpha / 2 * iters)]
    hi = means[min(iters - 1, int((1 - alpha / 2) * iters))]
    return (sum(diffs) / n, lo, hi)


def pass_hat_k(successes: int, n: int, k: int) -> float:
    """Unbiased estimate of P(all k independent trials pass), a.k.a. pass^k.

    Reliability metric: an agent that passes 80% of the time has pass^5 of only ~0.33.
    """
    if k > n:
        raise ValueError("k must be <= n")
    return math.comb(successes, k) / math.comb(n, k)
