"""agentcheck: statistically rigorous regression testing for LLM agents."""

from .assertions import AssertionResult, check
from .compare import Comparison, compare_runs
from .runner import RunResult, load_agent, run_suite
from .sequential import SequentialResult, sequential_gate
from .suite import Case, Suite, load_suite
from .trace import Trace, Tracer

__all__ = [
    "AssertionResult",
    "Case",
    "Comparison",
    "RunResult",
    "SequentialResult",
    "Suite",
    "Trace",
    "Tracer",
    "check",
    "compare_runs",
    "load_agent",
    "load_suite",
    "run_suite",
    "sequential_gate",
]
__version__ = "0.1.0"
