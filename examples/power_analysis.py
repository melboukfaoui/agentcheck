"""How trustworthy is `agentcheck compare`? Measure it.

  * false-alarm rate: compare agent_v1 with itself (different seeds). Should be ~0.
  * detection rate (power): compare agent_v1 with the regressed agent_v2.

Each experiment repeats the full base-vs-head comparison many times with fresh seeds.

    python -m examples.power_analysis --reps 100
"""

from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace

from agentcheck import compare_runs, load_suite, run_suite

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


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--reps", type=int, default=100)
    args = p.parse_args()

    suite = load_suite(SUITE)
    # the mock agent sleeps a few ms per call to look realistic; skip that here
    import examples.agents.mock_agent as m

    m.time = SimpleNamespace(sleep=lambda _s: None)

    print("| trials per case | false-alarm rate (v1 vs v1) | detection rate (v1 vs v2) |")
    print("|---|---|---|")
    for trials in (3, 5, 10, 20):
        fa = rate(suite, V1, V1, trials, args.reps)
        power = rate(suite, V1, V2, trials, args.reps)
        print(f"| {trials} | {fa:.0%} | {power:.0%} |")


if __name__ == "__main__":
    main()
