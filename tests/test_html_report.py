from pathlib import Path

from agentcheck import load_suite, run_suite
from agentcheck.cli import main
from agentcheck.html_report import render_html
from agentcheck.trace import Trace

SUITE = Path(__file__).parent.parent / "examples" / "suites" / "support.yaml"
V1 = "examples.agents.mock_agent:agent_v1"
V2 = "examples.agents.mock_agent:agent_v2"


def test_report_contains_cases_traces_and_metrics():
    run = run_suite(load_suite(SUITE), V2, trials=3)
    html = render_html(run)
    assert html.startswith("<!DOCTYPE html>")
    for c in run.cases:
        assert f'id="case-{c.id}"' in html
    assert "lookup_order" in html  # tool calls are rendered
    assert "Pass rate" in html and "pass^3" in html


def test_report_marks_regressions_against_baseline():
    suite = load_suite(SUITE)
    html = render_html(run_suite(suite, V2, trials=10), run_suite(suite, V1, trials=10))
    assert "Regression detected" in html
    assert "regressed</span>" in html


def test_agent_output_is_escaped():
    run = run_suite(load_suite(SUITE), V1, trials=1)
    evil = "<script>alert(1)</script>"
    run.cases[0].trials[0].trace = Trace(output=evil)
    html = render_html(run)
    assert evil not in html
    assert "&lt;script&gt;" in html


def test_cli_report_and_run_html(tmp_path):
    res, out, out2 = tmp_path / "r.json", tmp_path / "r.html", tmp_path / "run.html"
    argv = ["run", str(SUITE), "--judge", "none", "--trials", "2", "-q"]
    assert main([*argv, "--out", str(res), "--html", str(out2)]) == 0
    assert main(["report", str(res), "--html", str(out), "--baseline", str(res)]) == 0
    assert "No significant regression" in out.read_text()
    assert out2.read_text().startswith("<!DOCTYPE html>")
