# CliffRSI-Agent

**CliffRSI-Agent** is an interactive workbench and lightweight Python SDK for **within-task agent self-improvement** on compound, multi-clause specifications.

When an LLM agent solves the base task $T(\emptyset)$ yet fails on the full specification $T(F)$ ($F = (f_1, \dots, f_K)$), CliffRSI-Agent avoids blind full-task retries by executing three stages:

1. **Monotonicity-Free Pass–Fail Clause Bisection**: Applies discrete Bolzano binary search over prefix subsets to locate an exact 1-clause boundary $(P, f^*)$ where $V(P) = 1$ and $V(P \cup \{f^*\}) = 0$ in at most $\lceil \log_2 K \rceil$ rollouts—without assuming monotonicity across clause subsets.
2. **Self-Scaffolded Contrastive Stepping**: Uses the agent's own passing trajectory $\tau^+(P)$ alongside the minimally failing attempt $\tau^-(P \cup \{f^*\})$ to bridge $f^*$ while preserving already satisfied clauses.
3. **Two-Level Non-Regression Gated Skill Compilation**: Distills verified cliff transitions into structured `Trigger / Pitfall / Remedy` cards admitted only when they regress neither on the full active task $T(F)$ nor on previously solved anchor tasks, with automatic consecutive-failure pruning.

CliffRSI-Agent supports both **deterministic sandbox verifiers** and **zero-gold cold-start mode** (where the agent synthesizes isolated `self_check(clause_id, output, context)` assertions executed inside resource-capped `python -I` subprocesses, inspectable and editable in-browser).

---

## Repository Structure

```text
cliffrsi/
├── core.py              # CliffRSIEngine, Bolzano bisection, stepping, SkillBank, ColdStartFactorizer
├── llm.py               # Thread-safe OpenAI-compatible (vLLM / Ollama / OpenAI) & Anthropic client
├── baselines.py         # Matched-budget baselines (Zero-Shot, Exec-Retry, Reflexion+ExpeL, LADDER-Decomp)
├── server.py            # FastAPI + SSE backend for the interactive CliffRSI-Agent Workbench
├── benchmarks/          # 60 synthetic K=8 benchmark tasks across three domains:
│   ├── opsflow.py       #   1. OpsFlow: Stateful multi-turn SQLite tool-use workflows
│   ├── plangrid.py      #   2. PlanGrid: Resource-constrained combinatorial job scheduling
│   └── streamcode.py    #   3. StreamCode: Stateful Python event-stream code synthesis
└── static/
    └── index.html       # Single-page interactive workbench UI
examples/
└── quickstart_mock.py   # Offline 1-second end-to-end demo (no API key required)
tests/
└── test_cliffrsi.py    # Unit & FastAPI integration test suite
```

---

## Quickstart

### 1. Install

```bash
pip install -e ".[dev]"
```

### 2. Run the Offline Quickstart & Test Suite (No API Key Needed)

```bash
python examples/quickstart_mock.py
pytest
```

### 3. Launch the Interactive Web Workbench

Configure any OpenAI-compatible server (e.g., local vLLM, SGLang, Ollama, or OpenAI) or Anthropic API key:

```bash
export OPENAI_BASE_URL="http://localhost:8000/v1"
export OPENAI_API_KEY="EMPTY"
export OPENAI_MODEL="qwen3.8-27b"

uvicorn cliffrsi.server:app --host 127.0.0.1 --port 8765
```

Then open **`http://127.0.0.1:8765`** in your browser to:
- Inspect the $K = 8$ requirement clause lattice and stream live Bolzano bisection probes via Server-Sent Events (SSE);
- Compare $\tau^+(P)$, $\tau^-(P \cup \{f^*\})$, and bridged $\hat{\tau}^+(P \cup \{f^*\})$ side by side;
- Test and repair single-clause Python `self_check` assertions in Cold-Start mode (`POST /api/test_checker`, ~0.5s turnaround);
- Audit and export the admission-gated Contrastive Cliff Skill Bank or run paired zero-shot vs. skill-assisted transfer probes.

For multi-endpoint routing across multiple local vLLM servers, pass `CLIFFRSI_VLLM_ENDPOINTS`:

```bash
export CLIFFRSI_VLLM_ENDPOINTS='{"qwen3.8-27b": ["http://localhost:8001/v1"], "qwen3.6-35b-a3b": ["http://localhost:8002/v1"]}'
```

---

## Custom Domain Integration (`DomainAdapter`)

Integrating a new agent environment requires subclassing `DomainAdapter` and implementing `run_agent`:

```python
from cliffrsi import Clause, CliffRSIEngine, DomainAdapter, RunTrace, SkillBank, TaskSpec
from cliffrsi.llm import LLMClient

class CustomAdapter(DomainAdapter):
    domain_name = "my_domain"

    def run_agent(self, llm, model, task, active_clause_ids, skills=(), extra_guidance="", salt="", clause_lookup=None) -> RunTrace:
        # Execute your tool-calling, planning, or code-generation agent on `active_clause_ids`
        ...

engine = CliffRSIEngine(
    llm=LLMClient(),
    adapter=CustomAdapter(),
    model="qwen3.8-27b",
    finder_mode="bisect",
    verifier_mode="sandbox",  # or "cold_start" when no gold checks exist
    max_rollout_budget=16,
)
result = engine.evolve_on_task(task_spec, SkillBank())
```

---

## License

Released under the [Apache License 2.0](LICENSE).
