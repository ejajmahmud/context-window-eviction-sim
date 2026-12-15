"""Context Window Eviction Sim: multi-turn agent context eviction & folding benchmark."""
from .core import (
    VALID_POLICIES,
    ContextTurn,
    EvictionSimulatorError,
    PolicySimulationResult,
    benchmark_policies,
    fold_tool_output,
    simulate_eviction,
)

__version__ = "0.1.0"
__all__ = [
    "VALID_POLICIES",
    "ContextTurn",
    "EvictionSimulatorError",
    "PolicySimulationResult",
    "benchmark_policies",
    "fold_tool_output",
    "simulate_eviction",
]
