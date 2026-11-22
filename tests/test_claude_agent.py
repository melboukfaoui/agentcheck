"""Exercise the Claude agent's tool loop against a scripted fake client (no network)."""

from types import SimpleNamespace as NS

import pytest

pytest.importorskip("anthropic")

import examples.agents.claude_agent as ca  # noqa: E402
from agentcheck import Tracer  # noqa: E402


def _resp(stop, blocks, model="claude-opus-5-5"):
    return NS(
        stop_reason=stop,
        content=blocks,
        model=model,
        usage=NS(input_tokens=1000, output_tokens=100),
    )


class FakeClient:
    def __init__(self, script):
        self.script = list(script)
        self.requests = []
        self.beta = NS(messages=NS(create=self._create))

    def _create(self, **kwargs):
        self.requests.append(kwargs)
        return self.script.pop(0)


def test_tool_loop_records_calls_and_usage(monkeypatch):
    fake = FakeClient(
        [
            _resp(
                "tool_use",
                [NS(type="tool_use", id="t1", name="lookup_order", input={"order_id": "A1001"})],
            ),
            _resp(
                "tool_use",
                [
                    NS(
                        type="tool_use",
                        id="t2",
                        name="issue_refund",
                        input={"order_id": "A1001", "reason": "broken"},
                    )
                ],
            ),
            _resp("end_turn", [NS(type="text", text="Refund issued.")]),
        ]
    )
    monkeypatch.setattr(ca, "_client", fake)

    t = Tracer()
    out = ca.agent("refund A1001", t)
    trace = t.finish(out, 1.0)

    assert out == "Refund issued."
    assert trace.tool_names == ["lookup_order", "issue_refund"]
    assert trace.tool_calls[0].output["found"] is True
    assert trace.cost_usd == pytest.approx(3 * (1000 * 4 + 100 * 20) / 1e6)

    # tool results went back in a single user message, matched by tool_use_id
    last = fake.requests[-1]["messages"][-1]
    assert last["role"] == "user" and last["content"][0]["tool_use_id"] == "t2"
    assert fake.requests[0]["model"] == "claude-opus-5-5"


def test_refusal_is_returned_not_raised(monkeypatch):
    monkeypatch.setattr(ca, "_client", FakeClient([_resp("refusal", [])]))
    assert ca.agent("x", Tracer()) == "[refused]"


def test_runaway_loop_raises(monkeypatch):
    loop = _resp(
        "tool_use", [NS(type="tool_use", id="t", name="search_kb", input={"query": "returns"})]
    )
    monkeypatch.setattr(ca, "_client", FakeClient([loop] * ca.MAX_TURNS))
    with pytest.raises(RuntimeError, match="did not finish"):
        ca.agent("x", Tracer())
