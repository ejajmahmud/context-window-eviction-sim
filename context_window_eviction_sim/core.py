"""Core multi-turn context window eviction and tool-output folding simulator."""
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple


VALID_POLICIES: Tuple[str, ...] = (
    "fifo",
    "lru",
    "salience",
    "pin_system_first",
    "tool_output_folding",
)


class EvictionSimulatorError(ValueError):
    """Raised on invalid simulator configuration or malformed turn inputs."""


@dataclass(frozen=True)
class ContextTurn:
    """Represents one conversational or tool turn in an agent trace."""

    turn_id: str
    role: str
    content: str
    tokens: int
    salience: float = 0.5
    pinned: bool = False
    critical_facts: Tuple[str, ...] = ()
    referenced_turns: Tuple[str, ...] = ()
    tool_name: Optional[str] = None

    def __post_init__(self) -> None:
        if not self.turn_id:
            raise EvictionSimulatorError("turn_id must be non-empty.")
        if self.tokens < 0:
            raise EvictionSimulatorError(f"Turn '{self.turn_id}' has negative tokens: {self.tokens}.")
        if not (0.0 <= self.salience <= 1.0):
            raise EvictionSimulatorError(f"Turn '{self.turn_id}' salience must be in [0.0, 1.0].")


@dataclass
class _ActiveTurn:
    """Mutable working entry during step-by-step eviction simulation."""

    turn: ContextTurn
    order_index: int
    current_tokens: int
    last_access_step: int
    folded: bool = False
    folded_content: str = ""

    @property
    def is_protected(self) -> bool:
        return self.turn.pinned or self.turn.role == "system"


@dataclass(frozen=True)
class PolicySimulationResult:
    """Outcome metrics for simulating a single context eviction policy."""

    policy: str
    max_tokens: int
    total_ingested_tokens: int
    final_tokens: int
    peak_tokens: int
    budget_compliant: bool
    retained_turn_ids: Tuple[str, ...]
    evicted_turn_ids: Tuple[str, ...]
    folded_turn_ids: Tuple[str, ...]
    total_critical_facts: int
    retained_critical_facts: int
    critical_fact_retention: float
    compression_ratio: float
    avg_retained_salience: float

    def to_dict(self) -> Dict[str, object]:
        return {
            "policy": self.policy,
            "max_tokens": self.max_tokens,
            "total_ingested_tokens": self.total_ingested_tokens,
            "final_tokens": self.final_tokens,
            "peak_tokens": self.peak_tokens,
            "budget_compliant": self.budget_compliant,
            "retained_turn_ids": list(self.retained_turn_ids),
            "evicted_turn_ids": list(self.evicted_turn_ids),
            "folded_turn_ids": list(self.folded_turn_ids),
            "total_critical_facts": self.total_critical_facts,
            "retained_critical_facts": self.retained_critical_facts,
            "critical_fact_retention": round(self.critical_fact_retention, 4),
            "compression_ratio": round(self.compression_ratio, 4),
            "avg_retained_salience": round(self.avg_retained_salience, 4),
        }


def fold_tool_output(turn: ContextTurn, target_tokens: int = 48) -> Tuple[str, int]:
    """Compress verbose tool output into a compact stub preserving key lines and facts."""
    if turn.tokens <= target_tokens:
        return turn.content, turn.tokens
    lines = [ln.strip() for ln in turn.content.splitlines() if ln.strip()]
    head = lines[0][:80] if lines else ""
    tail = lines[-1][:80] if len(lines) > 1 else ""
    facts = ",".join(turn.critical_facts) if turn.critical_facts else "none"
    label = turn.tool_name or "tool"
    summary = f"[folded:{label} lines={len(lines)} facts={facts} head={head!r} tail={tail!r}]"
    new_tokens = min(turn.tokens, max(12, target_tokens))
    return summary, new_tokens


def _select_eviction_candidate(
    window: List[_ActiveTurn],
    policy: str,
    current_step: int,
    protect_pinned: bool,
) -> Optional[_ActiveTurn]:
    """Pick the next turn to evict according to the active policy."""
    candidates = [item for item in window if not (protect_pinned and item.is_protected)]
    if not candidates:
        candidates = list(window)
    if not candidates:
        return None

    if policy == "fifo":
        return min(candidates, key=lambda x: x.order_index)
    if policy == "lru":
        return min(candidates, key=lambda x: (x.last_access_step, x.order_index))
    if policy in ("salience", "tool_output_folding"):
        def salience_score(item: _ActiveTurn) -> Tuple[float, int]:
            recency_bonus = 0.25 / (1.0 + max(0, current_step - item.last_access_step))
            fact_bonus = 0.20 * len(item.turn.critical_facts)
            role_bonus = 0.15 if item.turn.role in ("system", "user") else 0.0
            score = item.turn.salience + recency_bonus + fact_bonus + role_bonus
            return (score, item.order_index)

        return min(candidates, key=salience_score)
    if policy == "pin_system_first":
        non_fact = [c for c in candidates if not c.turn.critical_facts]
        pool = non_fact if non_fact else candidates
        return min(pool, key=lambda x: (x.turn.salience, x.order_index))
    raise EvictionSimulatorError(f"Unsupported policy '{policy}'.")


def simulate_eviction(
    turns: Sequence[ContextTurn],
    max_tokens: int,
    policy: str = "salience",
    fold_threshold_tokens: int = 240,
    fold_target_tokens: int = 48,
) -> PolicySimulationResult:
    """Simulate incremental turn ingestion under a given eviction policy and token cap."""
    if max_tokens <= 0:
        raise EvictionSimulatorError("max_tokens must be positive.")
    if policy not in VALID_POLICIES:
        raise EvictionSimulatorError(f"Invalid policy '{policy}'. Choose from {VALID_POLICIES}.")
    if fold_threshold_tokens < 1 or fold_target_tokens < 1:
        raise EvictionSimulatorError("fold_threshold_tokens and fold_target_tokens must be >= 1.")

    seen_ids: Set[str] = set()
    for t in turns:
        if t.turn_id in seen_ids:
            raise EvictionSimulatorError(f"Duplicate turn_id '{t.turn_id}'.")
        seen_ids.add(t.turn_id)

    window: List[_ActiveTurn] = []
    evicted_ids: List[str] = []
    folded_ids: List[str] = []
    total_ingested_tokens = 0
    peak_tokens = 0
    all_facts: Set[str] = set()

    for step, turn in enumerate(turns):
        all_facts.update(turn.critical_facts)
        total_ingested_tokens += turn.tokens

        # Update LRU access timestamps for any earlier turns explicitly referenced.
        if turn.referenced_turns:
            ref_set = set(turn.referenced_turns)
            for item in window:
                if item.turn.turn_id in ref_set:
                    item.last_access_step = step

        entry = _ActiveTurn(
            turn=turn,
            order_index=step,
            current_tokens=turn.tokens,
            last_access_step=step,
        )
        window.append(entry)

        current_total = sum(x.current_tokens for x in window)
        if current_total > max_tokens and policy == "tool_output_folding":
            # Fold verbose non-protected tool outputs oldest-first before dropping turns.
            for item in window:
                if current_total <= max_tokens:
                    break
                if (
                    item.turn.role == "tool"
                    and not item.folded
                    and not item.is_protected
                    and item.current_tokens > fold_threshold_tokens
                ):
                    summary, new_tok = fold_tool_output(item.turn, target_tokens=fold_target_tokens)
                    if new_tok < item.current_tokens:
                        current_total -= item.current_tokens - new_tok
                        item.current_tokens = new_tok
                        item.folded = True
                        item.folded_content = summary
                        folded_ids.append(item.turn.turn_id)

        protect_pinned = policy != "fifo"
        while current_total > max_tokens and window:
            candidate = _select_eviction_candidate(
                window,
                policy=policy,
                current_step=step,
                protect_pinned=protect_pinned,
            )
            if candidate is None:
                break
            window.remove(candidate)
            current_total -= candidate.current_tokens
            evicted_ids.append(candidate.turn.turn_id)

        peak_tokens = max(peak_tokens, current_total)

    final_tokens = sum(x.current_tokens for x in window)
    retained_facts: Set[str] = set()
    for item in window:
        retained_facts.update(item.turn.critical_facts)

    total_facts_count = len(all_facts)
    retained_facts_count = len(retained_facts)
    fact_retention = (retained_facts_count / total_facts_count) if total_facts_count > 0 else 1.0
    compression_ratio = (total_ingested_tokens / final_tokens) if final_tokens > 0 else 1.0
    avg_salience = (sum(x.turn.salience for x in window) / len(window)) if window else 0.0

    return PolicySimulationResult(
        policy=policy,
        max_tokens=max_tokens,
        total_ingested_tokens=total_ingested_tokens,
        final_tokens=final_tokens,
        peak_tokens=peak_tokens,
        budget_compliant=(final_tokens <= max_tokens and peak_tokens <= max_tokens),
        retained_turn_ids=tuple(x.turn.turn_id for x in window),
        evicted_turn_ids=tuple(evicted_ids),
        folded_turn_ids=tuple(folded_ids),
        total_critical_facts=total_facts_count,
        retained_critical_facts=retained_facts_count,
        critical_fact_retention=fact_retention,
        compression_ratio=compression_ratio,
        avg_retained_salience=avg_salience,
    )


def benchmark_policies(
    turns: Sequence[ContextTurn],
    max_tokens: int,
    policies: Iterable[str] = VALID_POLICIES,
    fold_threshold_tokens: int = 240,
    fold_target_tokens: int = 48,
) -> Dict[str, PolicySimulationResult]:
    """Run and compare multiple eviction policies against the identical trace."""
    results: Dict[str, PolicySimulationResult] = {}
    for policy in policies:
        results[policy] = simulate_eviction(
            turns=turns,
            max_tokens=max_tokens,
            policy=policy,
            fold_threshold_tokens=fold_threshold_tokens,
            fold_target_tokens=fold_target_tokens,
        )
    return results
