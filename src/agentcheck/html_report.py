"""Self-contained HTML report with a trace viewer.

One file, no JavaScript, no external assets: open it in a browser, attach it to a CI run,
or upload it as a build artifact. Every string that came from the agent is HTML-escaped,
because agent output is untrusted input.
"""

from __future__ import annotations

import json
from html import escape

from .compare import Comparison, compare_runs
from .runner import CaseResult, RunResult, TrialResult

CSS = """
:root{--bg:#f7f7f5;--card:#fff;--ink:#1c1c1a;--muted:#6b6b66;--line:#e4e4df;
--pass:#1f8a4c;--pass-bg:#e3f3e9;--fail:#c2362b;--fail-bg:#fbe6e4;--warn:#a86a00;
--warn-bg:#fdf1d8;--accent:#3b5bdb;--code:#f1f1ee}
@media (prefers-color-scheme:dark){:root{--bg:#141413;--card:#1e1e1c;--ink:#ececE8;
--muted:#9a9a93;--line:#33332f;--pass:#4cc382;--pass-bg:#173326;--fail:#ef6b60;
--fail-bg:#3a1c19;--warn:#e7b04a;--warn-bg:#3a2d12;--accent:#8ea2ff;--code:#262623}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);
font:14px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Inter,sans-serif}
main{max-width:1080px;margin:0 auto;padding:32px 16px 64px}
h1{font-size:22px;margin:0 0 4px}h2{font-size:16px;margin:32px 0 12px}
.sub{color:var(--muted);font-size:13px}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;margin-top:20px}
.tile{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px}
.tile .k{color:var(--muted);font-size:12px}.tile .v{font-size:22px;font-weight:600;margin-top:2px}
.tile .n{color:var(--muted);font-size:12px}
.banner{margin-top:20px;border-radius:10px;padding:14px 16px;font-weight:600}
.banner.bad{background:var(--fail-bg);color:var(--fail)}
.banner.ok{background:var(--pass-bg);color:var(--pass)}
.banner .n{font-weight:400;color:var(--ink);margin-left:8px}
table{width:100%;border-collapse:collapse;background:var(--card);border:1px solid var(--line);
border-radius:10px;overflow:hidden}
th,td{text-align:left;padding:9px 12px;border-bottom:1px solid var(--line);vertical-align:middle}
th{font-size:12px;color:var(--muted);font-weight:500}tr:last-child td{border-bottom:0}
.dots{display:flex;gap:3px;flex-wrap:wrap}
.dot{width:10px;height:10px;border-radius:2px;background:var(--pass)}.dot.f{background:var(--fail)}
.pill{display:inline-block;font-size:11px;padding:1px 7px;border-radius:99px;margin-left:6px}
.pill.flaky{background:var(--warn-bg);color:var(--warn)}
.pill.reg{background:var(--fail-bg);color:var(--fail)}
.tag{color:var(--muted);font-size:12px}
details.case{background:var(--card);border:1px solid var(--line);border-radius:10px;
margin-bottom:8px}
details.case>summary{padding:12px 14px;cursor:pointer;font-weight:600;list-style:none}
details.case>summary::-webkit-details-marker{display:none}
details.case>summary::before{content:"▸ ";color:var(--muted)}
details.case[open]>summary::before{content:"▾ "}
.body{padding:0 14px 14px}
.input{background:var(--code);border-radius:8px;padding:10px 12px;margin-bottom:12px}
details.trial{border-top:1px solid var(--line);padding:8px 0}
details.trial>summary{cursor:pointer}
.ok{color:var(--pass)}.bad{color:var(--fail)}.muted{color:var(--muted)}
.steps{margin:10px 0 0;padding:0;list-style:none;border-left:2px solid var(--line)}
.steps li{margin:0 0 10px;padding-left:14px;position:relative}
.steps li::before{content:"";position:absolute;left:-6px;top:6px;width:10px;height:10px;
border-radius:50%;background:var(--accent)}
.steps li.err::before{background:var(--fail)}
pre{background:var(--code);border-radius:8px;padding:8px 10px;margin:4px 0 0;white-space:pre-wrap;
word-break:break-word;font:12px/1.45 ui-monospace,SFMono-Regular,Menlo,monospace}
.checks{margin:10px 0 0;padding:0;list-style:none}.checks li{margin:2px 0}
a{color:var(--accent);text-decoration:none}a:hover{text-decoration:underline}
code{font:12px ui-monospace,SFMono-Regular,Menlo,monospace}
footer{margin-top:40px;color:var(--muted);font-size:12px}
"""


def _pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def _json(x: object) -> str:
    return escape(json.dumps(x, indent=2, default=str, ensure_ascii=False))


def _tile(k: str, v: str, n: str = "") -> str:
    note = f'<div class="n">{escape(n)}</div>' if n else ""
    return f'<div class="tile"><div class="k">{escape(k)}</div><div class="v">{v}</div>{note}</div>'


def _trial(t: TrialResult) -> str:
    tr = t.trace
    status = '<span class="ok">✓ pass</span>' if t.passed else '<span class="bad">✗ fail</span>'
    n_calls = len(tr.tool_calls)
    calls = f"{n_calls} tool call{'' if n_calls == 1 else 's'}"
    meta = f"{tr.latency_ms:.0f} ms · {calls} · ${tr.cost_usd:.4f}"
    steps = "".join(
        f'<li class="{"err" if c.error else ""}"><code>{escape(c.name)}</code>'
        f' <span class="muted">{c.latency_ms:.1f} ms</span>'
        f"<pre>args   {_json(c.args)}\nresult {_json(c.output)}</pre>"
        + (f'<div class="bad">{escape(c.error)}</div>' if c.error else "")
        + "</li>"
        for c in tr.tool_calls
    )
    steps = f'<ol class="steps">{steps}</ol>' if steps else '<p class="muted">No tool calls.</p>'
    checks = "".join(
        f"<li>{'<span class=muted>–</span>' if a.skipped else ('✓' if a.passed else '✗')} "
        f'<code>{escape(a.kind)}</code> <span class="{"muted" if a.passed else "bad"}">'
        f"{escape(a.detail)}</span></li>"
        for a in t.assertions
    )
    error = f'<p class="bad">Agent error: {escape(tr.error)}</p>' if tr.error else ""
    return (
        f'<details class="trial"{"" if t.passed else " open"}>'
        f'<summary>Trial {t.trial} · {status} <span class="muted">· {meta}</span></summary>'
        f"{error}{steps}<div class='muted'>Final answer</div><pre>{escape(tr.output)}</pre>"
        f'<ul class="checks">{checks}</ul></details>'
    )


def _case_detail(c: CaseResult) -> str:
    failed = [t for t in c.trials if not t.passed]
    shown = failed + [t for t in c.trials if t.passed][:1]  # all failures + one passing example
    hidden = c.n - len(shown)
    more = f'<p class="muted">{hidden} more passing trials omitted.</p>' if hidden > 0 else ""
    return (
        f'<details class="case" id="case-{escape(c.id)}"{" open" if failed else ""}>'
        f"<summary>{escape(c.id)} <span class='muted'>· {c.passes}/{c.n} passed</span></summary>"
        f'<div class="body"><div class="input"><span class="muted">User</span><br>'
        f"{escape(c.input)}</div>{''.join(_trial(t) for t in shown)}{more}</div></details>"
    )


def render_html(run: RunResult, baseline: RunResult | None = None) -> str:
    cmp: Comparison | None = compare_runs(baseline, run) if baseline else None
    regressed = {d.id for d in cmp.regressed_cases} if cmp else set()
    lo, hi = run.pass_rate_ci()
    k = run.trials_per_case

    tiles = "".join(
        [
            _tile("Pass rate", _pct(run.pass_rate), f"95% CI {_pct(lo)}–{_pct(hi)}"),
            _tile(f"pass^{k}", _pct(run.pass_hat_k()), f"all {k} trials of a case pass"),
            _tile("Flaky cases", f"{sum(c.flaky for c in run.cases)}/{len(run.cases)}"),
            _tile(
                "Latency p50 / p95",
                f"{run.latency_percentile(0.5):.0f} ms",
                f"p95 {run.latency_percentile(0.95):.0f} ms",
            ),
            _tile("Cost", f"${run.total_cost_usd:.4f}", f"{run.total_trials} trials"),
        ]
    )

    banner = ""
    if cmp:
        cls, word = (
            ("bad", "Regression detected") if cmp.failed else ("ok", "No significant regression")
        )
        banner = (
            f'<div class="banner {cls}">{word}<span class="n">vs <code>{escape(cmp.base_agent)}'
            f"</code> · mean change {100 * cmp.delta:+.1f}% (95% CI {100 * cmp.ci_low:+.1f}% to "
            f"{100 * cmp.ci_high:+.1f}%)</span></div>"
        )

    base_by_id = {c.id: c for c in baseline.cases} if baseline else {}
    rows = []
    for c in sorted(run.cases, key=lambda c: (c.id not in regressed, c.pass_rate)):
        dots = "".join(f'<span class="dot{"" if t.passed else " f"}"></span>' for t in c.trials)
        pills = ('<span class="pill reg">regressed</span>' if c.id in regressed else "") + (
            '<span class="pill flaky">flaky</span>' if c.flaky else ""
        )
        base_cell = ""
        if baseline:
            b = base_by_id.get(c.id)
            base_cell = f"<td>{_pct(b.pass_rate) if b else '—'}</td>"
        tags = " ".join(escape(t) for t in c.tags)
        rows.append(
            f'<tr><td><a href="#case-{escape(c.id)}">{escape(c.id)}</a>{pills}'
            f'<div class="tag">{tags}</div></td><td><div class="dots">{dots}</div></td>'
            f"{base_cell}<td>{_pct(c.pass_rate)}</td></tr>"
        )
    base_head = "<th>Baseline</th>" if baseline else ""

    meta = " · ".join(
        x
        for x in [
            f"agent <code>{escape(run.agent)}</code>",
            escape(run.created_at),
            f"commit {escape(run.git_sha)}" if run.git_sha else "",
            f"judge {escape(run.judge)}" if run.judge else "LLM judge off",
        ]
        if x
    )
    title = f"agentcheck · {escape(run.suite)}"
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title><style>{CSS}</style></head>
<body><main>
<h1>{title}</h1><div class="sub">{meta}</div>
{banner}<div class="tiles">{tiles}</div>
<h2>Cases</h2>
<table><thead><tr><th>Case</th><th>Trials</th>{base_head}<th>Pass rate</th></tr></thead>
<tbody>{"".join(rows)}</tbody></table>
<h2>Traces</h2>
{"".join(_case_detail(c) for c in sorted(run.cases, key=lambda c: c.pass_rate))}
<footer>Generated by agentcheck. Failing trials are expanded; each shows the agent's tool calls
in order, its final answer, and every check.</footer>
</main></body></html>
"""
