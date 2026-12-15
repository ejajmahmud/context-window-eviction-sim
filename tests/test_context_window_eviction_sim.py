"""Unit tests for context_window_eviction_sim."""
import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout

from context_window_eviction_sim import (
    ContextTurn,
    EvictionSimulatorError,
    benchmark_policies,
    simulate_eviction,
)
from context_window_eviction_sim.cli import main


class TestContextWindowEvictionSim(unittest.TestCase):
    def setUp(self) -> None:
        self.turns = [
            ContextTurn("sys", "system", "System rules", tokens=100, salience=0.9, pinned=True, critical_facts=("f_sys",)),
            ContextTurn("u1", "user", "First goal", tokens=150, salience=0.9, critical_facts=("f_goal",)),
            ContextTurn("t1", "tool", "header\n" + ("noise\n" * 40), tokens=400, salience=0.2, tool_name="grep"),
            ContextTurn("a1", "assistant", "Found issue", tokens=150, salience=0.8, referenced_turns=("u1",), critical_facts=("f_res",)),
            ContextTurn("u2", "user", "Patch now", tokens=150, salience=0.85, referenced_turns=("u1",)),
        ]

    def test_tool_folding_preserves_more_facts_than_fifo(self) -> None:
        res_fifo = simulate_eviction(self.turns, max_tokens=560, policy="fifo")
        res_fold = simulate_eviction(self.turns, max_tokens=560, policy="tool_output_folding")
        self.assertTrue(res_fifo.budget_compliant)
        self.assertTrue(res_fold.budget_compliant)
        self.assertIn("t1", res_fold.folded_turn_ids)
        self.assertGreaterEqual(res_fold.critical_fact_retention, res_fifo.critical_fact_retention)
        self.assertIn("sys", res_fold.retained_turn_ids)

    def test_lru_refreshes_referenced_turns(self) -> None:
        lru_turns = [
            ContextTurn("sys", "system", "Rules", tokens=100, salience=0.9, pinned=True),
            ContextTurn("u1", "user", "Goal", tokens=150, salience=0.8),
            ContextTurn("t1", "tool", "Old tool output", tokens=250, salience=0.4),
            ContextTurn("a1", "assistant", "Using goal", tokens=150, salience=0.8, referenced_turns=("u1",)),
        ]
        res_lru = simulate_eviction(lru_turns, max_tokens=560, policy="lru")
        self.assertIn("u1", res_lru.retained_turn_ids)
        self.assertIn("t1", res_lru.evicted_turn_ids)

    def test_benchmark_all_policies_and_errors(self) -> None:
        report = benchmark_policies(self.turns, max_tokens=560)
        self.assertEqual(len(report), 5)
        for res in report.values():
            self.assertTrue(res.budget_compliant)

        with self.assertRaises(EvictionSimulatorError):
            simulate_eviction(self.turns, max_tokens=0, policy="fifo")
        with self.assertRaises(EvictionSimulatorError):
            simulate_eviction(self.turns, max_tokens=500, policy="unknown")
        with self.assertRaises(EvictionSimulatorError):
            ContextTurn("bad", "user", "x", tokens=-5)

    def test_cli_demo_and_error(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = main(["--demo"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["status"], "ok")
        self.assertIn("tool_output_folding", data["results"])

        err = io.StringIO()
        with redirect_stderr(err):
            bad_rc = main(["--demo", "--max-tokens", "0"])
        self.assertEqual(bad_rc, 1)


if __name__ == "__main__":
    unittest.main()
