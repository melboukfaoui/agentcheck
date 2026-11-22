"""Human-readable output: terminal tables and Markdown (for PR comments)."""

from __future__ import annotations

import sys

from .compare import Comparison
from .runner import RunResult

_COLOR = sys.stdout.isatty()


def _c(text: str, code: str) -> str:
    return f"\033[{code}m{text}\033[0m" if _COLOR else text


def green(t: str) -> str:
    return _c(t, "32")


def red(t: str) -> str:
    return _c(t, "31")


def yellow(t: str) -> str:
    return _c(t, "33")


def bold(t: str) -> str:
    return _c(t, "1")


def _pct(x: float) -> str:
    return f"{100 * x:5.1f}%"


def _signed_pct(x: float) -> str:
    return f"{100 * x:+.1f}%"


def run_summary(run: RunResult, show_failures: bool = True) -> str:
    lines = [bold(f"agentcheck · {run.suite} · {run.agent}"), ""]
    width = max([len(c.id) for c in run.cases] + [4])
    lines.append(f"  {'case':<{width}}  pass    rate   p50 latency")
    for c in run.cases:
        lat = sorted(t.trace.latency_ms for t in c.trials)
        p50 = lat[len(lat) // 2] if lat else 0.0
        status = f"{c.passes}/{c.n}"
        if c.passes == c.n:
            status = green(f"{status:<5}")
        elif c.passes == 0:
            status = red(f"{status:<5}")
        else:
            status = yellow(f"{status:<5}")
        flag = yellow("  flaky") if c.flaky else ""
        lines.append(f"  {c.id:<{width}}  {status}  {_pct(c.pass_rate)}  {p50:8.0f}ms{flag}")

    lo, hi = run.pass_rate_ci()
    k = run.trials_per_case
    ci = f"{_pct(lo).strip()}-{_pct(hi).strip()}"
    p50, p95 = run.latency_percentile(0.5), run.latency_percentile(0.95)
    lines += [
        "",
        f"  pass rate   {_pct(run.pass_rate).strip()}  (95% CI {ci},"
        f" {run.total_passes}/{run.total_trials} trials)",
        f"  pass^{k:<6} {_pct(run.pass_hat_k()).strip()}  (chance all {k} trials of a case pass)",
        f"  flaky cases {sum(c.flaky for c in run.cases)}/{len(run.cases)}",
        f"  latency     p50 {p50:.0f}ms · p95 {p95:.0f}ms",
        f"  cost        ${run.total_cost_usd:.4f}",
    ]

    if show_failures:
        failures = []
        for c in run.cases:
            for t in c.trials:
                for a in t.assertions:
                    if not a.passed and not a.skipped:
                        failures.append(f"  {red('✗')} {c.id} #{t.trial} [{a.kind}] {a.detail}")
        if failures:
            lines += ["", bold("Failures"), *failures[:25]]
            if len(failures) > 25:
                lines.append(f"  … and {len(failures) - 25} more (see the JSON results)")
    return "\n".join(lines)


def comparison_summary(cmp: Comparison) -> str:
    verdict = red("REGRESSION") if cmp.failed else green("OK")
    lines = [
        bold(f"agentcheck compare · {verdict}"),
        f"  base  {cmp.base_agent}",
        f"  head  {cmp.head_agent}",
        "",
        f"  mean pass-rate change {_signed_pct(cmp.delta)}"
        f"  (95% bootstrap CI {_signed_pct(cmp.ci_low)} to {_signed_pct(cmp.ci_high)})",
        f"  cost ${cmp.base_cost_usd:.4f} -> ${cmp.head_cost_usd:.4f}",
        "",
    ]
    width = max([len(c.id) for c in cmp.cases] + [4])
    lines.append(f"  {'case':<{width}}   base    head   change   p (Holm)")
    for c in sorted(cmp.cases, key=lambda d: d.delta):
        mark = red("  ▼ regressed") if c.regressed else ""
        lines.append(
            f"  {c.id:<{width}}  {_pct(c.base_rate)}  {_pct(c.head_rate)}"
            f"  {_signed_pct(c.delta):>7}   {c.p_adjusted:.3f}{mark}"
        )
    if cmp.added:
        lines.append(f"\n  new cases (not compared): {', '.join(cmp.added)}")
    if cmp.removed:
        lines.append(f"  removed cases: {', '.join(cmp.removed)}")
    return "\n".join(lines)


def comparison_markdown(cmp: Comparison) -> str:
    icon = "🔴 **Regression detected**" if cmp.failed else "🟢 **No significant regression**"
    rows = [
        f"| `{c.id}` | {c.base_passes}/{c.base_n} | {c.head_passes}/{c.head_n} | "
        f"{_signed_pct(c.delta)} | {c.p_adjusted:.3f} | {'▼' if c.regressed else ''} |"
        for c in sorted(cmp.cases, key=lambda d: d.delta)
    ]
    return "\n".join(
        [
            "## agentcheck",
            "",
            icon,
            "",
            f"Mean pass-rate change: **{_signed_pct(cmp.delta)}** "
            f"(95% CI {_signed_pct(cmp.ci_low)} to {_signed_pct(cmp.ci_high)}) · "
            f"cost ${cmp.base_cost_usd:.4f} → ${cmp.head_cost_usd:.4f}",
            "",
            "| case | base | head | change | p (Holm) | |",
            "|---|---|---|---|---|---|",
            *rows,
            "",
            f"<sub>One-sided Fisher exact test per case, Holm-corrected; α = {cmp.alpha}, "
            f"minimum effect {_signed_pct(-cmp.min_effect)}.</sub>",
        ]
    )


def gate_summary(res) -> str:
    """Terminal output for `agentcheck gate` (takes a sequential.SequentialResult)."""
    verdict = red("REGRESSION") if res.failed else green("OK")
    saved = 1 - res.trials_used / res.trials_budget if res.trials_budget else 0.0
    lines = [
        bold(f"agentcheck gate · {verdict}"),
        f"  candidate {res.head.agent}",
        f"  trials used {res.trials_used}/{res.trials_budget}"
        f" ({_pct(saved).strip()} saved)" + ("  · stopped early" if res.stopped_early else ""),
        "",
        "  look  trials/case  alpha this look  regressed",
    ]
    for lk in res.looks:
        lines.append(
            f"  {lk.look:>4}  {lk.trials:>11}  {lk.alpha_this_look:>15.5f}  {lk.regressed:>9}"
        )
    if res.regressed_cases:
        lines += ["", bold("Regressed")]
        for c in res.regressed_cases:
            lines.append(
                f"  {red('▼')} {c.id}: {c.base_passes}/{c.base_n} -> {c.head_passes}/{c.head_n}"
                f"  (p={c.p_value:.2g}, confirmed after {c.decided_at} trials)"
            )
    if res.unbaselined:
        lines.append(f"\n  not in baseline, skipped: {', '.join(res.unbaselined)}")
    return "\n".join(lines)
