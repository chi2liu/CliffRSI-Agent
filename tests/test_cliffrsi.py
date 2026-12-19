"""Automated unit and API integration tests for CliffRSI-Agent."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from fastapi.testclient import TestClient

from cliffrsi import (
    Clause,
    CliffSkill,
    CliffRSIEngine,
    DomainAdapter,
    RunTrace,
    SkillBank,
    TaskSpec,
)
from cliffrsi.benchmarks import (
    build_opsflow_tasks,
    build_plangrid_tasks,
    build_streamcode_tasks,
)
from cliffrsi.core import _parse_sandboxed_clauses, _run_sandboxed_self_check
from cliffrsi.llm import LLMClient, LLMResponse
from cliffrsi.server import app


class _StubLLM(LLMClient):
    def __init__(self) -> None:
        tmp = Path(tempfile.mkdtemp()) / "stub.sqlite"
        super().__init__(cache_path=tmp, use_cache=False)

    def complete(
        self,
        model: str,
        messages: List[Dict[str, Any]],
        system: str = "",
        temperature: float = 0.0,
        max_tokens: int = 2048,
        salt: str = "",
        bypass_cache: bool = False,
    ) -> LLMResponse:
        return LLMResponse(
            text=json.dumps(
                {
                    "trigger": "Non-monotonic clause boundary",
                    "pitfall": "Violating coupled constraint C5 without C7 compensation",
                    "remedy": "Satisfy C5 together with C1..C4 before adding remaining clauses",
                    "keywords": ["coupled", "constraint", "boundary"],
                }
            ),
            thinking="",
            input_tokens=32,
            output_tokens=32,
            latency_s=0.001,
            cached=False,
            model=model,
        )


class _NonMonotonicAdapter(DomainAdapter):
    """Synthetic non-monotonic pass indicator:
    - Base (empty) passes (1)
    - Full K=8 fails (0) unless extra_guidance or skill is supplied
    - Prefix up to C3 passes, adding C4 temporarily FAILS (0), adding C5 RECOVERS (1), adding C6 FAILS (0)!
    Verifies Bolzano bisection still pinpoints an exact 1-clause 1 -> 0 cliff in <= ceil(log2 8) = 3 probes.
    """

    domain_name = "non_monotonic_test"

    def run_agent(
        self,
        llm: LLMClient,
        model: str,
        task: TaskSpec,
        active_clause_ids: Sequence[str],
        skills: Sequence[CliffSkill] = (),
        extra_guidance: str = "",
        salt: str = "",
        clause_lookup: Optional[Dict[str, Tuple[str, Callable[[Any, Dict[str, Any]], Tuple[bool, str]]]]] = None,
    ) -> RunTrace:
        s = set(active_clause_ids)
        repaired = bool(extra_guidance) or len(skills) > 0
        if repaired:
            passed = True
        elif not s:
            passed = True
        elif "C6" in s:
            passed = False
        elif "C4" in s and "C5" not in s:
            passed = False
        else:
            passed = True

        failed = [] if passed else [cid for cid in active_clause_ids if cid in {"C4", "C6"}]
        return RunTrace(
            active_clauses=list(active_clause_ids),
            passed=passed,
            gold_passed=passed,
            failed_clauses=failed,
            gold_failed_clauses=failed,
            feedback="OK" if passed else f"Failed {failed}",
            steps=[],
            final_output={"ok": passed},
            raw_response=json.dumps({"ok": passed}),
        )


class CliffRSICoreTests(unittest.TestCase):
    def test_synthetic_benchmarks_have_60_tasks_with_8_clauses(self) -> None:
        ops_tr, ops_te = build_opsflow_tasks()
        plan_tr, plan_te = build_plangrid_tasks()
        sc_tr, sc_te = build_streamcode_tasks()
        all_tasks = ops_tr + ops_te + plan_tr + plan_te + sc_tr + sc_te
        self.assertEqual(len(all_tasks), 60)
        for tk in all_tasks:
            self.assertEqual(len(tk.clauses), 8)

    def test_bolzano_bisection_handles_non_monotonic_indicator_within_log2_probes(self) -> None:
        clauses = [
            Clause(f"C{i}", "test", f"Clause {i}", f"Constraint C{i} coupled boundary", lambda o, _: (bool(o.get("ok")), "err"))
            for i in range(1, 9)
        ]
        tk = TaskSpec(
            task_id="nm_01",
            domain="non_monotonic_test",
            split="train",
            title="Non-monotonic test",
            core_prompt="Test coupled constraint boundary.",
            clauses=clauses,
            context_data={},
        )
        engine = CliffRSIEngine(
            llm=_StubLLM(),
            adapter=_NonMonotonicAdapter(),
            model="stub",
            finder_mode="bisect",
            verifier_mode="sandbox",
            max_rollout_budget=16,
        )
        bank = SkillBank()
        res = engine.evolve_on_task(tk, bank)
        self.assertFalse(res.initial_gold_passed)
        self.assertTrue(res.final_gold_passed)
        self.assertGreaterEqual(len(res.cliffs_found), 1)
        for cliff in res.cliffs_found:
            self.assertLessEqual(len(cliff.probes), 3)

    def test_isolated_sandbox_worker_executes_checks_and_blocks_unsafe_imports(self) -> None:
        valid_code = (
            'CLAUSES = [("C1", "Value must be positive")]\n'
            "def self_check(clause_id, output, context):\n"
            '    if clause_id == "C1":\n'
            '        return (output.get("val", 0) > 0, "checked")\n'
            '    return (True, "ok")\n'
        )
        ok_parse, parsed = _parse_sandboxed_clauses(valid_code)
        self.assertTrue(ok_parse)
        self.assertEqual(parsed, [("C1", "Value must be positive")])

        ok_pass, _ = _run_sandboxed_self_check(valid_code, "C1", {"val": 5}, {})
        ok_fail, _ = _run_sandboxed_self_check(valid_code, "C1", {"val": -1}, {})
        self.assertTrue(ok_pass)
        self.assertFalse(ok_fail)

        unsafe_code = (
            "import os\n"
            "def self_check(clause_id, output, context):\n"
            "    return (True, os.getcwd())\n"
        )
        ok_unsafe, msg_unsafe = _run_sandboxed_self_check(unsafe_code, "C1", {}, {})
        self.assertFalse(ok_unsafe)
        self.assertIn("Blocked import", msg_unsafe)

    def test_workbench_fastapi_endpoints(self) -> None:
        client = TestClient(app)
        r_index = client.get("/")
        self.assertEqual(r_index.status_code, 200)
        self.assertIn("CliffRSI-Agent", r_index.text)

        r_cat = client.get("/api/catalog")
        self.assertEqual(r_cat.status_code, 200)
        cat = r_cat.json()
        self.assertEqual(set(cat["domains"].keys()), {"opsflow", "plangrid", "streamcode"})

        r_chk = client.post(
            "/api/test_checker",
            json={
                "domain": "plangrid",
                "task_id": "plan_train_01",
                "checker_code": (
                    'CLAUSES = [("C1", "Job J1 starts at 0")]\n'
                    "def self_check(clause_id, output, context):\n"
                    '    sched = output.get("schedule", output)\n'
                    '    return (sched.get("J1") == 0, "J1 check")\n'
                ),
                "candidate_output": {
                    "schedule": {f"J{i}": 0 for i in range(1, 7)},
                    "active_clauses": ["C1"],
                },
                "active_clauses": ["C1"],
            },
        )
        self.assertEqual(r_chk.status_code, 200)
        chk_data = r_chk.json()
        self.assertIn("C1", chk_data["passed_clauses"])

        r_rst = client.post("/api/reset_session", json={})
        self.assertEqual(r_rst.status_code, 200)
        self.assertEqual(r_rst.json()["status"], "ok")


if __name__ == "__main__":
    unittest.main()
