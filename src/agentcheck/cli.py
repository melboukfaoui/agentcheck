"""Command line: `agentcheck run`, `compare`, `gate` and `report`."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from .compare import compare_runs
from .report import comparison_markdown, comparison_summary, gate_summary, run_summary
from .runner import RunResult, run_suite
from .suite import load_suite


def _make_judge(name: str):
    if name == "none":
        return None, None
    try:
        from .judge import ClaudeJudge
    except ImportError:  # pragma: no cover
        sys.exit("llm_judge needs the anthropic SDK: pip install 'agentcheck[claude]'")
    return ClaudeJudge(model=name), name


def cmd_run(args: argparse.Namespace) -> int:
    suite = load_suite(args.suite)
    agent = args.agent or suite.agent
    if not agent:
        sys.exit("no agent given: pass --agent module:function or set `agent:` in the suite")
    judge, judge_name = _make_judge(args.judge)

    sys.path.insert(0, os.getcwd())  # so `examples.agents...` resolves from the repo root
    done = 0
    total = len(suite.cases) * (args.trials or suite.trials)

    def progress(case_id: str, _res) -> None:
        nonlocal done
        done += 1
        if sys.stderr.isatty():
            print(f"\r  running {done}/{total}", end="", file=sys.stderr, flush=True)

    result = run_suite(
        suite,
        agent,
        trials=args.trials,
        concurrency=args.concurrency,
        judge=judge,
        judge_name=judge_name,
        tags=args.tag,
        seed=args.seed,
        on_trial=progress,
    )
    if sys.stderr.isatty():
        print("\r" + " " * 30 + "\r", end="", file=sys.stderr)

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(result.model_dump_json(indent=2))
    print(run_summary(result, show_failures=not args.quiet))
    if args.out:
        print(f"\n  results written to {args.out}")
    if args.html:
        _write_html(args.html, result)

    if args.min_pass_rate is not None and result.pass_rate < args.min_pass_rate:
        print(f"\n  pass rate below required {args.min_pass_rate:.0%}", file=sys.stderr)
        return 1
    return 0


def _load_run(path: str) -> RunResult:
    return RunResult.model_validate(json.loads(Path(path).read_text()))


def _write_html(path: str, run: RunResult, baseline: RunResult | None = None) -> None:
    from .html_report import render_html

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(render_html(run, baseline))
    print(f"  HTML report written to {path}")


def cmd_report(args: argparse.Namespace) -> int:
    baseline = _load_run(args.baseline) if args.baseline else None
    _write_html(args.html, _load_run(args.results), baseline)
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    cmp = compare_runs(
        _load_run(args.base), _load_run(args.head), alpha=args.alpha, min_effect=args.min_effect
    )
    print(comparison_summary(cmp))
    if args.markdown:
        Path(args.markdown).write_text(comparison_markdown(cmp))
        print(f"\n  markdown report written to {args.markdown}")
    return 1 if cmp.failed else 0


def cmd_gate(args: argparse.Namespace) -> int:
    from .sequential import sequential_gate

    suite = load_suite(args.suite)
    agent = args.agent or suite.agent
    if not agent:
        sys.exit("no agent given: pass --agent module:function or set `agent:` in the suite")
    baseline = _load_run(args.baseline)
    judge, judge_name = _make_judge(args.judge)
    sys.path.insert(0, os.getcwd())

    result = sequential_gate(
        suite,
        agent,
        baseline,
        max_trials=args.max_trials or baseline.trials_per_case,
        batch=args.batch,
        alpha=args.alpha,
        min_effect=args.min_effect,
        judge=judge,
        judge_name=judge_name,
        concurrency=args.concurrency,
        seed=args.seed,
        stop_on_regression=not args.all_regressions,
    )
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(result.head.model_dump_json(indent=2))
    print(gate_summary(result))
    if args.out:
        print(f"\n  candidate results written to {args.out}")
    return 1 if result.failed else 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="agentcheck", description="Statistically rigorous regression tests for LLM agents."
    )
    sub = p.add_subparsers(dest="command", required=True)

    r = sub.add_parser("run", help="run an eval suite against an agent")
    r.add_argument("suite", help="path to a suite YAML file")
    r.add_argument("--agent", help="agent to test, as module:function (overrides the suite)")
    r.add_argument("--trials", type=int, help="runs per case (overrides the suite)")
    r.add_argument("--concurrency", type=int, default=8)
    r.add_argument("--tag", action="append", help="only run cases with this tag (repeatable)")
    r.add_argument(
        "--judge",
        default="claude-opus-5-5",
        help="model for llm_judge checks, or 'none' to skip them (default: claude-opus-5-5)",
    )
    r.add_argument("--seed", type=int, default=0, help="seed passed to agents via the tracer")
    r.add_argument("--out", help="write full JSON results here")
    r.add_argument("--html", help="also write a self-contained HTML report with traces")
    r.add_argument("--min-pass-rate", type=float, help="exit 1 if pass rate is below this (0-1)")
    r.add_argument("-q", "--quiet", action="store_true", help="hide the failure list")
    r.set_defaults(func=cmd_run)

    c = sub.add_parser("compare", help="compare two result files and flag regressions")
    c.add_argument("base", help="baseline results JSON (e.g. from main)")
    c.add_argument("head", help="candidate results JSON (e.g. from your branch)")
    c.add_argument("--alpha", type=float, default=0.05, help="significance level")
    c.add_argument(
        "--min-effect", type=float, default=0.05, help="ignore drops smaller than this (0-1)"
    )
    c.add_argument("--markdown", help="also write a Markdown report (for PR comments)")
    c.set_defaults(func=cmd_compare)

    g = sub.add_parser(
        "gate",
        help="run a candidate against a baseline file, stopping early on a clear regression",
    )
    g.add_argument("suite", help="path to a suite YAML file")
    g.add_argument("--baseline", required=True, help="baseline results JSON from `run`")
    g.add_argument("--agent", help="candidate agent as module:function (overrides the suite)")
    g.add_argument(
        "--max-trials", type=int, help="trial budget per case (default: same as the baseline)"
    )
    g.add_argument("--batch", type=int, default=2, help="trials per case between looks")
    g.add_argument("--alpha", type=float, default=0.05, help="total false-alarm budget")
    g.add_argument("--min-effect", type=float, default=0.05)
    g.add_argument("--concurrency", type=int, default=8)
    g.add_argument("--judge", default="claude-opus-5-5", help="llm_judge model, or 'none'")
    g.add_argument("--seed", type=int, default=0)
    g.add_argument(
        "--all-regressions",
        action="store_true",
        help="keep running after the first regression to find every regressed case",
    )
    g.add_argument("--out", help="write the candidate's JSON results here")
    g.set_defaults(func=cmd_gate)

    h = sub.add_parser("report", help="render a results file as an HTML report with traces")
    h.add_argument("results", help="results JSON from `run` or `gate`")
    h.add_argument("--html", default="report.html", help="output path (default: report.html)")
    h.add_argument("--baseline", help="optional baseline results JSON to compare against")
    h.set_defaults(func=cmd_report)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
