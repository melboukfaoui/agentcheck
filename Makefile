.PHONY: install test lint demo

install:
	pip install -e ".[dev]"

test:
	pytest -q

lint:
	ruff check . && ruff format --check .

# Offline demo: baseline vs. a "cheaper" agent with a hidden regression.
demo:
	agentcheck run examples/suites/support.yaml --judge none --out results/base.json -q
	agentcheck run examples/suites/support.yaml --agent examples.agents.mock_agent:agent_v2 \
		--judge none --out results/head.json -q
	-agentcheck compare results/base.json results/head.json --markdown results/report.md
	agentcheck report results/head.json --baseline results/base.json --html results/report.html
