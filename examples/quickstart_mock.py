"""Offline quickstart demo of CliffRSI-Agent using a deterministic mock LLM.

Demonstrates:
  1. Monotonicity-free Bolzano clause bisection (<= ceil(log2 K) = 3 probes for K = 8)
  2. Self-scaffolded contrastive stepping across a 1-clause interaction cliff
  3. Two-level non-regression skill gating and zero-shot transfer to a held-out task

Run without any external API keys:
    python examples/quickstart_mock.py
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from cliffrsi import Clause, CliffSkill, CliffRSIEngine, DomainAdapter, RunTrace, SkillBank, TaskSpec
from cliffrsi.llm import LLMClient, LLMResponse


class MockLLMClient(LLMClient):
    """Deterministic offline LLM stub for demonstrating skill distillation."""

    def __init__(self) -> None:
        tmp = Path(tempfile.mkdtemp()) / "mock_cache.sqlite"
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
        prompt = "\n".join(str(m.get("content", "")) for m in messages)
        if "pitfall" in prompt.lower() or "remedy" in prompt.lower() or "trigger" in prompt.lower():
            payload = json.dumps(
                {
                    "trigger": "When both restocking fee deduction and prorated tax cap are active",
                    "pitfall": "Computing the tax cap before subtracting the restocking fee inflates net payout",
                    "remedy": "Deduct the restocking fee from subtotal first, then apply the 8% prorated tax cap",
                    "keywords": ["restocking", "prorated", "tax", "deduct", "payout"],
                }
            )
            return LLMResponse(
                text=payload,
                thinking="",
                input_tokens=120,
                output_tokens=64,
                latency_s=0.001,
                cached=False,
                model=model,
            )
        return LLMResponse(
            text='{"status": "ok"}',
            thinking="",
            input_tokens=64,
            output_tokens=16,
            latency_s=0.001,
            cached=False,
            model=model,
        )


class ToySettlementAdapter(DomainAdapter):
    """Minimal custom DomainAdapter with an 8-clause interaction cliff between C2 and C6."""

    domain_name = "toy_settlement"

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
        active = set(active_clause_ids)
        has_remedy = bool(extra_guidance) or any("restocking" in " ".join(s.keywords).lower() for s in skills)

        subtotal = int(task.context_data["subtotal"])
        fee = int(round(subtotal * 0.10)) if "C2" in active else 0
        if "C6" in active:
            # Without contrastive scaffold or compiled skill, the base policy applies tax cap BEFORE fee deduction
            if "C2" in active and not has_remedy:
                tax = int(round(subtotal * 0.08))
            else:
                tax = int(round((subtotal - fee) * 0.08))
        else:
            tax = 0

        out: Dict[str, Any] = {
            "net_subtotal": subtotal - fee,
            "tax_cents": tax,
            "total_payout": (subtotal - fee) + tax,
            "audit_tag": "AUDITED" if "C1" in active else "RAW",
            "currency": "USD" if "C3" in active else "DEFAULT",
            "rounded": True if "C4" in active else False,
            "ledger_locked": True if "C5" in active else False,
            "receipt_emitted": True if "C7" in active else False,
            "idempotent_key": f"idem-{task.task_id}" if "C8" in active else "",
        }

        failed: List[str] = []
        reasons: List[str] = []
        for c in task.clauses:
            if c.clause_id in active:
                ok, msg = c.gold_check(out, task.context_data)
                if not ok:
                    failed.append(c.clause_id)
                    reasons.append(f"{c.clause_id}: {msg}")

        passed = len(failed) == 0
        return RunTrace(
            active_clauses=list(active_clause_ids),
            passed=passed,
            gold_passed=passed,
            failed_clauses=list(failed),
            gold_failed_clauses=list(failed),
            feedback="; ".join(reasons) if reasons else "ALL_ACTIVE_CLAUSES_PASSED",
            steps=[{"step": 1, "output": out}],
            final_output=out,
            raw_response=json.dumps(out),
            llm_calls=1,
            input_tokens=80,
            output_tokens=40,
            latency_s=0.001,
        )


def _make_task(task_id: str, split: str, subtotal: int) -> TaskSpec:
    clauses = [
        Clause("C1", "audit", "Audit Tag", "Set audit_tag to AUDITED.", lambda o, _: (o["audit_tag"] == "AUDITED", "audit_tag")),
        Clause("C2", "fee", "Restocking Fee", "Deduct a 10% restocking fee from subtotal.", lambda o, ctx: (o["net_subtotal"] == round(ctx["subtotal"] * 0.90), "net_subtotal")),
        Clause("C3", "fx", "USD Currency", "Normalize currency field to USD.", lambda o, _: (o["currency"] == "USD", "currency")),
        Clause("C4", "round", "Integer Rounding", "Mark integer cent rounding flag.", lambda o, _: (o["rounded"] is True, "rounded")),
        Clause("C5", "lock", "Ledger Lock", "Acquire ledger lock flag before payout.", lambda o, _: (o["ledger_locked"] is True, "ledger_locked")),
        Clause(
            "C6",
            "tax",
            "Prorated Tax Cap",
            "Apply an 8% prorated tax cap on post-restocking net subtotal.",
            lambda o, _: (o["tax_cents"] == round(o["net_subtotal"] * 0.08), "tax must use post-fee net_subtotal"),
        ),
        Clause("C7", "receipt", "Emit Receipt", "Set receipt_emitted flag to True.", lambda o, _: (o["receipt_emitted"] is True, "receipt")),
        Clause("C8", "idem", "Idempotency Key", "Populate idempotent_key with task id.", lambda o, ctx: (o["idempotent_key"] == f"idem-{ctx['task_id']}", "idempotent_key")),
    ]
    return TaskSpec(
        task_id=task_id,
        domain="toy_settlement",
        split=split,
        title=f"Settlement Order ({task_id})",
        core_prompt="Compute settlement payout with restocking fee and prorated tax cap.",
        clauses=clauses,
        context_data={"task_id": task_id, "subtotal": subtotal},
        interaction_pairs=[("C2", "C6")],
    )


def main() -> None:
    llm = MockLLMClient()
    adapter = ToySettlementAdapter()
    bank = SkillBank()

    train_task = _make_task("train_01", "train", subtotal=10000)
    heldout_task = _make_task("test_01", "test", subtotal=25000)

    engine = CliffRSIEngine(
        llm=llm,
        adapter=adapter,
        model="mock-open-model",
        finder_mode="bisect",
        verifier_mode="sandbox",
        max_rollout_budget=16,
    )
    res = engine.evolve_on_task(train_task, bank)

    print(f"[Train Task] Initial full-task pass: {res.initial_gold_passed}")
    for idx, cliff in enumerate(res.cliffs_found, 1):
        print(
            f"  Cliff #{idx}: P={cliff.passing_base} -> f*={cliff.cliff_clause_id} "
            f"(bisection probes={len(cliff.probes)}, bridged={cliff.bridged})"
        )
    print(f"[Train Task] Final full-task pass:   {res.final_gold_passed} (rollouts={res.total_rollouts})")
    print(f"[Skill Bank] Admitted skills:        {len(bank.skills)}")

    all_ids = [c.clause_id for c in heldout_task.clauses]
    zs_before = adapter.run_agent(llm, "mock-open-model", heldout_task, all_ids, skills=())
    retrieved = bank.retrieve(heldout_task, all_ids)
    zs_after = adapter.run_agent(llm, "mock-open-model", heldout_task, all_ids, skills=retrieved)
    print(f"[Held-Out]   Zero-shot w/o skill:    {zs_before.gold_passed}")
    print(f"[Held-Out]   Zero-shot w/ skill:     {zs_after.gold_passed}")


if __name__ == "__main__":
    main()
