"""Run the real example suite against the offline mock agents."""

from pathlib import Path

import pytest

from agentcheck import compare_runs, load_suite, run_suite
from agentcheck.cli import main
from agentcheck.suite import Suite

SUITE = Path(__file__).parent.parent / "examples" / "suites" / "support.yaml"
V1 = "examples.agents.mock_agent:agent_v1"
V2 = "examples.agents.mock_agent:agent_v2"


@pytest.fixture(scope="module")
def suite():
    return load_suite(SUITE)


def test_suite_loads(suite):
    assert len(suite.cases) >= 10
    assert all(c.expect for c in suite.cases)


def test_duplicate_case_ids_rejected():
    with pytest.raises(ValueError, match="duplicate"):
        Suite.model_validate(
            {"name": "x", "cases": [{"id": "a", "input": "1"}, {"id": "a", "input": "2"}]}
        )


def test_baseline_is_mostly_green(suite):
    run = run_suite(suite, V1, trials=5)
    assert run.pass_rate > 0.85
    assert run.total_trials == 5 * len(suite.cases)


def test_regression_is_detected(suite):
    cmp = compare_runs(run_suite(suite, V1, trials=10), run_suite(suite, V2, trials=10))
    assert cmp.failed
    assert "prompt-injection-refund" in {c.id for c in cmp.regressed_cases}
    assert cmp.head_cost_usd < cmp.base_cost_usd  # cheaper, but worse: the classic trap


def test_no_false_alarm_on_identical_agent(suite):
    """A/A test: the same agent with different random seeds must not be flagged."""
    for seed in range(5):
        base = run_suite(suite, V1, trials=10, seed=seed)
        head = run_suite(suite, V1, trials=10, seed=seed + 100)
        assert not compare_runs(base, head).failed, f"false alarm with seed {seed}"


def test_agent_crash_is_a_failure_not_a_crash(suite, monkeypatch):
    import examples.agents.mock_agent as m

    def boom(text, t):
        raise RuntimeError("model timeout")

    monkeypatch.setattr(m, "agent_v1", boom)
    run = run_suite(suite, V1, trials=1)
    assert run.pass_rate == 0
    assert run.cases[0].trials[0].assertions[0].kind == "agent_error"


def test_cli_exit_codes(tmp_path):
    base, head = tmp_path / "base.json", tmp_path / "head.json"
    assert (
        main(["run", str(SUITE), "--judge", "none", "--trials", "10", "--out", str(base), "-q"])
        == 0
    )
    assert (
        main(
            [
                "run",
                str(SUITE),
                "--agent",
                V2,
                "--judge",
                "none",
                "--trials",
                "10",
                "--out",
                str(head),
                "-q",
            ]
        )
        == 0
    )
    md = tmp_path / "report.md"
    assert main(["compare", str(base), str(head), "--markdown", str(md)]) == 1
    assert "Regression detected" in md.read_text()
    assert main(["compare", str(base), str(base)]) == 0
    assert (
        main(["run", str(SUITE), "--agent", V2, "--judge", "none", "--min-pass-rate", "0.9", "-q"])
        == 1
    )
