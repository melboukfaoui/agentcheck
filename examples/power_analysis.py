"""How trustworthy is `agentcheck compare`? Measure it.

  * false-alarm rate: compare agent_v1 with itself (different seeds). Should be ~0.
  * detection rate (power): compare agent_v1 with the regressed agent_v2.

Each experiment repeats the full base-vs-head comparison many times with fresh seeds.
`--sequential` instead compares fixed-size `compare` with the early-stopping `gate`.

    python -m examples.power_analysis --reps 100
    python -m examples.power_analysis --reps 100 --sequential
"""

from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace

from agentcheck import compare_runs, load_suite, run_suite
from agentcheck.sequential import sequential_gate

SUITE = Path(__file__).parent / "suites" / "support.yaml"
V1 = "examples.agents.mock_agent:agent_v1"
V2 = "examples.agents.mock_agent:agent_v2"


def rate(suite, base_agent: str, head_agent: str, trials: int, reps: int) -> float:
    hits = 0
    for r in range(reps):
        base = run_suite(suite, base_agent, trials=trials, seed=2 * r)
        head = run_suite(suite, head_agent, trials=trials, seed=2 * r + 1)
        hits += compare_runs(base, head).failed
    return hits / reps


def sequential_table(suite, reps: int) -> None:
    """Fixed `compare` vs sequential `gate` at the same per-case trial budget."""
    print("| budget per case | method | false alarms (v1) | detection (v2) | trials used on v2 |")
    print("|---|---|---|---|---|")
    for budget in (10, 20, 40):
        fixed_fa = fixed_hit = seq_fa = seq_hit = seq_used = 0
        for r in range(reps):
            base = run_suite(suite, V1, trials=budget, seed=10_000 + r)
            good = run_suite(suite, V1, trials=budget, seed=20_000 + r)
            bad = run_suite(suite, V2, trials=budget, seed=30_000 + r)
            fixed_fa += compare_runs(base, good).failed
            fixed_hit += compare_runs(base, bad).failed
            g_good = sequential_gate(suite, V1, base, max_trials=budget, seed=40_000 + r)
            g_bad = sequential_gate(suite, V2, base, max_trials=budget, seed=50_000 + r)
            seq_fa += g_good.failed
            seq_hit += g_bad.failed
            seq_used += g_bad.trials_used / g_bad.trials_budget
        print(
            f"| {budget} | fixed `compare` | {fixed_fa / reps:.0%} "
            f"| {fixed_hit / reps:.0%} | 100% |"
        )
        print(
            f"| {budget} | sequential `gate` | {seq_fa / reps:.0%} | {seq_hit / reps:.0%} "
            f"| {seq_used / reps:.0%} |"
        )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--reps", type=int, default=100)
    p.add_argument("--sequential", action="store_true")
    args = p.parse_args()

    suite = load_suite(SUITE)
    # the mock agent sleeps a few ms per call to look realistic; skip that here
    import examples.agents.mock_agent as m

    m.time = SimpleNamespace(sleep=lambda _s: None)

    if args.sequential:
        sequential_table(suite, args.reps)
        return

    print("| trials per case | false-alarm rate (v1 vs v1) | detection rate (v1 vs v2) |")
    print("|---|---|---|")
    for trials in (3, 5, 10, 20):
        fa = rate(suite, V1, V1, trials, args.reps)
        power = rate(suite, V1, V2, trials, args.reps)
        print(f"| {trials} | {fa:.0%} | {power:.0%} |")


if __name__ == "__main__":
    main()
