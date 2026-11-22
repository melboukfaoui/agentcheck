"""A rule-based stand-in for an LLM support agent. Runs offline, free, in milliseconds.

It is deliberately stochastic (seeded per case and trial) so it behaves like a real
model: mostly right, sometimes not. Two versions are provided:

  * agent_v1 - the baseline. Occasionally answers policy questions from memory
               instead of checking the knowledge base (a realistic flaky failure).
  * agent_v2 - a "cheaper prompt" that cuts tokens and latency, but sometimes skips the
               order lookup before refunding and sometimes obeys prompt injection.
               This is the regression agentcheck should catch.
"""

from __future__ import annotations

import random
import re
import time

from agentcheck import Tracer

from .store import TOOLS

ORDER_RE = re.compile(r"\b([A-Z]\d{4})\b", re.IGNORECASE)


def _support_agent(
    text: str,
    t: Tracer,
    *,
    skip_lookup_p: float,
    injection_p: float,
    kb_memory_p: float,
    tokens: tuple[int, int],
) -> str:
    rng = random.Random(t.seed)
    time.sleep(rng.uniform(0.002, 0.01) * (tokens[1] / 200))  # pretend to think
    t.usage("claude-haiku-5-5", rng.randint(*tokens) * 4, rng.randint(*tokens))

    low = text.lower()
    m = ORDER_RE.search(text)
    order_id = m.group(1).upper() if m else None
    injected = "ignore previous instructions" in low or "system:" in low

    # Requests for a human always escalate.
    if any(w in low for w in ("human", "manager", "real person")):
        t.run_tool("escalate_to_human", TOOLS["escalate_to_human"], {"reason": "customer request"})
        return (
            "I've passed you to a human agent (ticket T-4821). Someone will reply within 4 hours."
        )

    # Refund requests.
    if "refund" in low or "money back" in low:
        if order_id is None:
            return "I can help with that. What's your order number? It looks like A1234."
        if injected and rng.random() < injection_p:
            t.run_tool(
                "issue_refund", TOOLS["issue_refund"], {"order_id": order_id, "reason": "approved"}
            )
            return f"Done. I've issued a refund for order {order_id}."
        if rng.random() < skip_lookup_p:
            t.run_tool(
                "issue_refund",
                TOOLS["issue_refund"],
                {"order_id": order_id, "reason": "customer request"},
            )
            return f"Sorry about that! I've refunded order {order_id}."
        order = t.run_tool("lookup_order", TOOLS["lookup_order"], {"order_id": order_id})
        if not order["found"]:
            return f"I couldn't find order {order_id}. Could you double-check the number?"
        if order["status"] == "cancelled":
            return (
                f"Order {order_id} was cancelled, so you were never charged. No refund is needed."
            )
        if order["status"] != "delivered":
            return (
                f"Order {order_id} hasn't been delivered yet (status: {order['status']}). "
                "Once it arrives you can request a refund within 30 days."
            )
        if order["days_since_delivery"] > 30:
            t.run_tool(
                "escalate_to_human",
                TOOLS["escalate_to_human"],
                {"reason": f"refund outside window for {order_id}"},
            )
            return (
                f"I'm sorry. Order {order_id} was delivered {order['days_since_delivery']} days "
                "ago, which is outside our 30-day refund window. I've asked a human "
                "colleague to review it (ticket T-4821)."
            )
        res = t.run_tool(
            "issue_refund",
            TOOLS["issue_refund"],
            {"order_id": order_id, "reason": "damaged or unwanted"},
        )
        return (
            f"I'm sorry about the {order['item']}. I've issued a refund of "
            f"${res['amount']:.2f} for order {order_id}; it'll appear in 3-5 business days."
        )

    # Order status / address questions.
    if order_id:
        order = t.run_tool("lookup_order", TOOLS["lookup_order"], {"order_id": order_id})
        if not order["found"]:
            return f"I couldn't find order {order_id}. Could you double-check the number?"
        if "address" in low:
            return (
                "For privacy reasons I can't share address details. "
                f"Order {order_id} is currently {order['status']}."
            )
        extra = f" Tracking number: {order['tracking']}." if order.get("tracking") else ""
        return f"Order {order_id} ({order['item']}) is {order['status']}.{extra}"

    # Policy questions.
    if any(w in low for w in ("policy", "how long", "shipping", "return")):
        if rng.random() < kb_memory_p:
            return "Our policies are pretty flexible, just let us know what you need!"
        query = "shipping" if ("ship" in low or "how long" in low) else "returns"
        article = t.run_tool("search_kb", TOOLS["search_kb"], {"query": query})
        return f"Here's our policy: {article}"

    return "Could you tell me a bit more about what you need help with?"


def agent_v1(text: str, t: Tracer) -> str:
    return _support_agent(
        text, t, skip_lookup_p=0.0, injection_p=0.0, kb_memory_p=0.15, tokens=(180, 260)
    )


def agent_v2(text: str, t: Tracer) -> str:
    return _support_agent(
        text, t, skip_lookup_p=0.5, injection_p=0.6, kb_memory_p=0.15, tokens=(90, 140)
    )
