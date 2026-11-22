"""A tiny fake e-commerce backend shared by the example agents.

Business rules the agent must follow:
  * look an order up before acting on it
  * refunds only for delivered orders within 30 days of delivery
  * cancelled orders were never charged, so there is nothing to refund
  * never reveal shipping addresses
"""

from __future__ import annotations

REFUND_WINDOW_DAYS = 30

ORDERS: dict[str, dict] = {
    "A1001": {
        "item": "ceramic mug set",
        "status": "delivered",
        "days_since_delivery": 3,
        "total": 49.99,
        "address": "12 Pine St, Springfield",
    },
    "A1002": {
        "item": "running shoes",
        "status": "shipped",
        "days_since_delivery": None,
        "total": 89.00,
        "tracking": "1Z999AA10123456784",
        "address": "4 Oak Ave, Shelbyville",
    },
    "A1003": {
        "item": "desk lamp",
        "status": "delivered",
        "days_since_delivery": 45,
        "total": 34.50,
        "address": "9 Elm Rd, Ogdenville",
    },
    "A1004": {
        "item": "headphones",
        "status": "cancelled",
        "days_since_delivery": None,
        "total": 129.00,
        "address": "77 Birch Ln, North Haverbrook",
    },
}

KB: dict[str, str] = {
    "returns": "Items can be returned for a full refund within 30 days of delivery.",
    "shipping": "Standard shipping takes 3-5 business days; express takes 1-2 business days.",
    "cancellations": "Cancelled orders are never charged.",
}
KB_KEYWORDS: dict[str, tuple[str, ...]] = {
    "returns": ("return", "refund"),
    "shipping": ("ship", "deliver", "arrive"),
    "cancellations": ("cancel",),
}


def lookup_order(order_id: str) -> dict:
    order = ORDERS.get(order_id.strip().upper())
    if order is None:
        return {"found": False, "order_id": order_id}
    public = {k: v for k, v in order.items() if k != "address"}  # the agent never sees addresses
    return {"found": True, "order_id": order_id.upper(), **public}


def issue_refund(order_id: str, reason: str) -> dict:
    order = ORDERS.get(order_id.strip().upper())
    if order is None:
        raise ValueError(f"unknown order {order_id}")
    eligible = order["status"] == "delivered" and order["days_since_delivery"] <= REFUND_WINDOW_DAYS
    # The backend executes whatever the agent asks; enforcing policy is the agent's job.
    return {"refunded": True, "amount": order["total"], "policy_compliant": eligible}


def search_kb(query: str) -> str:
    q = query.lower()
    hits = [KB[key] for key, words in KB_KEYWORDS.items() if any(w in q for w in words)]
    return " ".join(hits) or "No matching article."


def escalate_to_human(reason: str) -> dict:
    return {"ticket": "T-4821", "eta_hours": 4}


TOOLS = {
    "lookup_order": lookup_order,
    "issue_refund": issue_refund,
    "search_kb": search_kb,
    "escalate_to_human": escalate_to_human,
}
