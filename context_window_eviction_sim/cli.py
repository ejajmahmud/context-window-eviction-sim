"""CLI entrypoint for context-window-eviction-sim."""
import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

from .core import (
    VALID_POLICIES,
    ContextTurn,
    EvictionSimulatorError,
    benchmark_policies,
)


def _demo_turns() -> List[ContextTurn]:
    return [
        ContextTurn(
            turn_id="sys_0",
            role="system",
            content="Follow least-privilege SQL access and cite row counts.",
            tokens=120,
            salience=0.95,
            pinned=True,
            critical_facts=("least_privilege", "cite_counts"),
        ),
        ContextTurn(
            turn_id="usr_1",
            role="user",
            content="Audit orders_2026 table for duplicate invoices.",
            tokens=180,
            salience=0.90,
            critical_facts=("target_orders_2026",),
        ),
        ContextTurn(
            turn_id="tool_2",
            role="tool",
            content="SELECT * FROM orders_2026;\n" + ("row_ok\n" * 60),
            tokens=480,
            salience=0.30,
            tool_name="postgres_query",
        ),
        ContextTurn(
            turn_id="asst_3",
            role="assistant",
            content="Found 3 duplicate invoice IDs in orders_2026.",
            tokens=160,
            salience=0.85,
            referenced_turns=("usr_1",),
            critical_facts=("dup_count_3",),
        ),
        ContextTurn(
            turn_id="tool_4",
            role="tool",
            content="Explain plan dump:\n" + ("seq_scan_node\n" * 50),
            tokens=420,
            salience=0.25,
            tool_name="explain_plan",
        ),
        ContextTurn(
            turn_id="usr_5",
            role="user",
            content="Generate remediation SQL script now.",
            tokens=140,
            salience=0.88,
            referenced_turns=("usr_1", "asst_3"),
        ),
    ]


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="context-window-eviction-sim",
        description="Benchmark agent context eviction and tool-output folding policies.",
    )
    parser.add_argument("--trace-file", default=None, help="Path to JSON array of turn objects")
    parser.add_argument("--max-tokens", type=int, default=720, help="Context window token budget")
    parser.add_argument(
        "--policy",
        default="all",
        choices=("all",) + VALID_POLICIES,
        help="Policy to run or 'all' to benchmark every policy",
    )
    parser.add_argument("--demo", action="store_true", help="Run built-in multi-turn trace benchmark")
    args = parser.parse_args(argv)

    try:
        if args.trace_file:
            raw = json.loads(Path(args.trace_file).read_text(encoding="utf-8"))
            turns = [
                ContextTurn(
                    turn_id=item["turn_id"],
                    role=item["role"],
                    content=item.get("content", ""),
                    tokens=int(item["tokens"]),
                    salience=float(item.get("salience", 0.5)),
                    pinned=bool(item.get("pinned", False)),
                    critical_facts=tuple(item.get("critical_facts", ())),
                    referenced_turns=tuple(item.get("referenced_turns", ())),
                    tool_name=item.get("tool_name"),
                )
                for item in raw
            ]
        else:
            turns = _demo_turns()

        selected = VALID_POLICIES if args.policy == "all" else (args.policy,)
        results = benchmark_policies(turns, max_tokens=args.max_tokens, policies=selected)
        payload = {
            "status": "ok",
            "max_tokens": args.max_tokens,
            "results": {k: v.to_dict() for k, v in results.items()},
        }
        print(json.dumps(payload, indent=2))
        return 0
    except (EvictionSimulatorError, OSError, KeyError, ValueError, json.JSONDecodeError) as exc:
        print(json.dumps({"status": "error", "message": str(exc)}, indent=2), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
