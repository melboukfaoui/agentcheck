import math
import random

import pytest

from agentcheck.stats import bootstrap_delta, fisher_exact_less, holm, pass_hat_k, wilson_interval


def test_wilson_contains_point_estimate_and_stays_in_bounds():
    lo, hi = wilson_interval(9, 10)
    assert 0 <= lo < 0.9 < hi <= 1
    lo, hi = wilson_interval(0, 5)
    assert lo == 0 and 0 < hi < 1


def test_fisher_matches_hand_computed_value():
    # head 0/5, base 5/5: only one table this extreme -> p = 1 / C(10, 5)
    assert fisher_exact_less(0, 5, 5, 5) == pytest.approx(1 / math.comb(10, 5))


def test_fisher_is_one_sided():
    assert fisher_exact_less(5, 5, 0, 5) == pytest.approx(1.0)  # head better: no evidence
    assert fisher_exact_less(5, 10, 5, 10) > 0.5


def test_holm_is_monotone_and_never_below_raw():
    raw = [0.01, 0.04, 0.03, 0.5]
    adj = holm(raw)
    assert adj == pytest.approx([0.04, 0.09, 0.09, 0.5])
    assert all(a >= r for a, r in zip(adj, raw, strict=True))


def test_bootstrap_ci_brackets_mean():
    base = [1.0, 0.9, 1.0, 0.8, 1.0]
    head = [0.5, 0.6, 0.4, 0.5, 0.6]
    delta, lo, hi = bootstrap_delta(base, head)
    assert lo <= delta <= hi < 0


def test_pass_hat_k():
    assert pass_hat_k(10, 10, 5) == 1.0
    assert pass_hat_k(4, 10, 5) == 0.0
    assert pass_hat_k(8, 10, 1) == pytest.approx(0.8)


def test_fisher_false_positive_rate_is_controlled():
    """Under the null (same true pass rate), we should flag a drop at most ~alpha of the time."""
    rng = random.Random(42)
    n, p, alpha, sims = 10, 0.7, 0.05, 2000
    hits = 0
    for _ in range(sims):
        a = sum(rng.random() < p for _ in range(n))
        b = sum(rng.random() < p for _ in range(n))
        hits += fisher_exact_less(a, n, b, n) < alpha
    assert hits / sims <= alpha  # Fisher is conservative, so this holds comfortably
