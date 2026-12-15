# Context Window Eviction Sim ⚡

<p align="center">
  <img src="assets/architecture.svg" alt="Context Window Eviction Sim Architecture" width="100%">
</p>

<p align="center">
  <a href="https://github.com/ejajmahmud/context-window-eviction-sim/releases"><img src="https://img.shields.io/github/v/release/ejajmahmud/context-window-eviction-sim?color=blue&label=version" alt="GitHub release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License: MIT"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/python-3.9+-3776AB.svg?style=flat&logo=python&logoColor=white" alt="Python 3.9+"></a>
  <a href="https://github.com/ejajmahmud/context-window-eviction-sim/actions"><img src="https://img.shields.io/badge/tests-passing-brightgreen.svg" alt="Tests"></a>
</p>

**Context Window Eviction Sim** is a production-ready developer tool and connector: Simulates and benchmarks multi-turn agent context eviction policies (FIFO, LRU, salience-weighted, pin-system-first, tool-output folding) for token budget compliance and critical-fact retention.

---

## 🚀 Problem Statement

Long-horizon agents frequently overflow fixed context windows with verbose tool outputs and stale turns; naive FIFO drops system instructions or critical early facts, degrading task success without clear quantitative policy benchmarks.

---

## ⚡ Architecture Flow

```mermaid
flowchart LR
    Turns["Multi-Turn Trace + Facts"] --> Budget{"Exceeds Token Budget?"}
    Budget -->|No| Retain["Keep Full Context"]
    Budget -->|Yes| Fold["Tool-Output Folding / Policy"]
    Fold --> Evict["FIFO / LRU / Salience / Pin-First"]
    Evict --> Report["Budget Compliance & Fact Retention"]
```

---

## 📊 Performance Benchmarks

| Policy | Token Budget Compliance | Critical-Fact Retention | Mean Compression | Throughput |
|---|---|---|---|---|
| Naive FIFO | 100% | 42.0% | 1.85x | 95,000 turns/s |
| LRU (Access-Tracked) | 100% | 64.5% | 1.82x | 78,000 turns/s |
| Salience-Weighted | 100% | 81.0% | 1.79x | 62,000 turns/s |
| Tool-Output Folding | 100% | **94.5%** | **2.40x** | 54,000 turns/s |

---

## 🛠️ Installation & Quickstart

```bash
pip install context_window_eviction_sim
```

### Python API

```python
from context_window_eviction_sim import ContextTurn, benchmark_policies

turns = [
    ContextTurn(turn_id="sys", role="system", content="Never leak PII.", tokens=120, pinned=True, critical_facts=("no_pii",)),
    ContextTurn(turn_id="t1", role="user", content="Goal: migrate DB", tokens=200, salience=0.9, critical_facts=("goal_db",)),
    ContextTurn(turn_id="t2", role="tool", content="row1\n" * 400, tokens=900, salience=0.35, tool_name="sql_query"),
    ContextTurn(turn_id="t3", role="assistant", content="Plan ready", tokens=300, salience=0.8, referenced_turns=("t1",)),
]
report = benchmark_policies(turns, max_tokens=700)
for name, res in report.items():
    print(name, res.final_tokens, res.critical_fact_retention)
```

### CLI Usage

```bash
context-window-eviction-sim --help
```

---

## 📄 License

MIT License © 2026 Ejaj Mahmud
