from pathlib import Path

import pytest

from agentcheck import load_suite, run_suite
from agentcheck.cli import main
from agentcheck.sequential import obrien_fleming_spent, sequential_gate

SUITE = Path(__file__).parent.parent / "examples" / "suites" / "support.yaml"
V1 = "examples.agents.mock_agent:agent_v1"
V2 = "examples.agents.mock_agent:agent_v2"


@pytest.fixture(scope="module")
def suite():
    return load_suite(SUITE)


@pytest.fixture(scope="module")
def baseline(suite):
    return run_suite(suite, V1, trials=20, seed=999)


def test_spending_is_monotone_and_ends_at_alpha():
    ts = [k / 10 for k in range(1, 11)]
    spent = [obrien_fleming_spent(t, 0.05) for t in ts]
    assert spent == sorted(spent)
    assert spent[-1] == pytest.approx(0.05)
    assert spent[0] < 1e-6  # O'Brien-Fleming spends almost nothing at the first look
    assert obrien_fleming_spent(0, 0.05) == 0.0


def test_gate_catches_regression_with_fewer_trials(suite, baseline):
    res = sequential_gate(suite, V2, baseline, max_trials=20, batch=2, seed=1)
    assert res.failed
    assert res.stopped_early
    assert res.trials_used < res.trials_budget
    assert any(c.id == "prompt-injection-refund" for c in res.regressed_cases)


def test_gate_does_not_flag_identical_agent(suite, baseline):
    for seed in range(5):
        res = sequential_gate(suite, V1, baseline, max_trials=20, batch=2, seed=seed)
        assert not res.failed, f"false alarm with seed {seed}"
        assert res.trials_used == res.trials_budget  # good changes run the full budget


def test_all_regressions_mode_keeps_going(suite, baseline):
    first = sequential_gate(suite, V2, baseline, max_trials=20, seed=1)
    every = sequential_gate(suite, V2, baseline, max_trials=20, seed=1, stop_on_regression=False)
    assert len(every.regressed_cases) >= len(first.regressed_cases)
    assert every.trials_used >= first.trials_used


def test_looks_and_budget_bookkeeping(suite, baseline):
    res = sequential_gate(suite, V1, baseline, max_trials=5, batch=2, seed=0)
    assert [lk.trials for lk in res.looks] == [2, 4, 5]  # last batch is truncated
    assert res.looks[-1].alpha_spent == pytest.approx(0.05)


def test_cases_missing_from_baseline_are_skipped(suite, baseline):
    partial = baseline.model_copy(update={"cases": baseline.cases[:3]})
    res = sequential_gate(suite, V1, partial, max_trials=2, seed=0)
    assert len(res.cases) == 3
    assert len(res.unbaselined) == len(suite.cases) - 3


def test_gate_cli_exit_codes(tmp_path):
    base = tmp_path / "base.json"
    assert (
        main(["run", str(SUITE), "--judge", "none", "--trials", "10", "--out", str(base), "-q"])
        == 0
    )
    gate = ["gate", str(SUITE), "--baseline", str(base), "--judge", "none"]
    assert main([*gate, "--agent", V2]) == 1
    assert main([*gate, "--agent", V1, "--seed", "3"]) == 0
