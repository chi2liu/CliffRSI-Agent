"""FastAPI backend for the interactive CliffRSI-Agent Workbench (COLING 2027 System Demonstrations).

Exposes endpoints for:
  - Inspecting all 60 tasks across OpsFlow, PlanGrid, and StreamCode
  - Replaying real cached evolution trajectories, bisection probes, and compiled skills
  - Running live CliffRSI-Agent evolution (Sandbox or Cold-Start mode, Bisect / Linear / Single-Clause)
  - Editing a Cold-Start Python `check_Ck` assertion in-browser and re-running evolution (1-clause HITL repair)
  - Evaluating zero-shot vs. Contrastive Cliff Skill transfer (same-model or cross-model)
"""

from __future__ import annotations

import copy
import json
import os
import queue
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cliffrsi.baselines import evaluate_zero_shot
from cliffrsi.benchmarks import (
    OpsFlowAdapter,
    PlanGridAdapter,
    StreamCodeAdapter,
    build_opsflow_tasks,
    build_plangrid_tasks,
    build_streamcode_tasks,
)
from cliffrsi.core import (
    CliffSkill,
    CliffRSIEngine,
    ColdStartFactorizer,
    DomainAdapter,
    SkillBank,
    TaskSpec,
    _parse_sandboxed_clauses,
    _run_sandboxed_self_check,
)
from cliffrsi.llm import LLMClient

STATIC_DIR = Path(__file__).resolve().parent / "static"
RESULTS_DIR = ROOT / "experiments" / "results"
CELLS_DIR = RESULTS_DIR / "cells"

app = FastAPI(title="CliffRSI-Agent Interactive Workbench", version="1.0.0")
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

_LLM = LLMClient(min_interval_s=0.0, timeout_s=120.0, max_retries=6)


def _load_registry() -> Dict[str, Dict[str, Any]]:
    ops_tr, ops_te = build_opsflow_tasks()
    plan_tr, plan_te = build_plangrid_tasks()
    sc_tr, sc_te = build_streamcode_tasks()
    return {
        "opsflow": {
            "label": "OpsFlow (Stateful DB Tool-Use)",
            "adapter": OpsFlowAdapter(),
            "train": {t.task_id: t for t in ops_tr},
            "test": {t.task_id: t for t in ops_te},
        },
        "plangrid": {
            "label": "PlanGrid (Combinatorial Scheduling)",
            "adapter": PlanGridAdapter(),
            "train": {t.task_id: t for t in plan_tr},
            "test": {t.task_id: t for t in plan_te},
        },
        "streamcode": {
            "label": "StreamCode (Python Event-Stream Synthesis)",
            "adapter": StreamCodeAdapter(),
            "train": {t.task_id: t for t in sc_tr},
            "test": {t.task_id: t for t in sc_te},
        },
    }


REGISTRY = _load_registry()
_SESSION_LOCK = threading.RLock()
_SESSION_STATE: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
_SESSION_EPOCH: Dict[Tuple[str, str, str], int] = {}
_BUCKET_LOCKS: Dict[Tuple[str, str, str], threading.Lock] = {}


def _get_bucket_lock(key: Tuple[str, str, str]) -> threading.Lock:
    with _SESSION_LOCK:
        if key not in _BUCKET_LOCKS:
            _BUCKET_LOCKS[key] = threading.Lock()
        return _BUCKET_LOCKS[key]


def _get_session_bucket(model: str, domain: str, verifier_mode: str) -> Tuple[Tuple[str, str, str], Dict[str, Any], int]:
    key = (model.lower(), domain, verifier_mode)
    with _SESSION_LOCK:
        if key not in _SESSION_STATE:
            _SESSION_STATE[key] = {"bank": SkillBank(), "anchors": []}
        epoch = _SESSION_EPOCH.get(key, 0)
        return key, _SESSION_STATE[key], epoch


class LiveEvolveRequest(BaseModel):
    domain: str
    task_id: str
    model: str = "qwen3.8-27b"
    finder_mode: str = "bisect"
    verifier_mode: str = "sandbox"
    max_rollout_budget: int = 16
    enable_non_regression_gate: bool = True
    use_trajectory_scaffold: bool = True
    override_checker_code: Optional[str] = None
    persist_session: bool = True


class SessionResetRequest(BaseModel):
    domain: Optional[str] = None
    model: Optional[str] = None
    verifier_mode: Optional[str] = None


class CheckerTestRequest(BaseModel):
    domain: str
    task_id: str
    checker_code: str
    candidate_output: Any = None
    active_clauses: Optional[List[str]] = None


class SkillTransferRequest(BaseModel):
    domain: str
    task_id: str
    target_model: str = "inkling-2-mini"
    skills: List[Dict[str, Any]] = []


@app.get("/", response_class=HTMLResponse)
def index() -> Any:
    html_path = STATIC_DIR / "index.html"
    if not html_path.exists():
        raise HTTPException(status_code=404, detail="Workbench frontend not found.")
    return FileResponse(str(html_path))


@app.get("/api/catalog")
def get_catalog() -> Dict[str, Any]:
    domains_meta: Dict[str, Any] = {}
    for dom, info in REGISTRY.items():
        domains_meta[dom] = {
            "label": info["label"],
            "train_tasks": [
                {
                    "task_id": t.task_id,
                    "title": t.title,
                    "base_prompt": t.core_prompt,
                    "clauses": [
                        {
                            "clause_id": c.clause_id,
                            "family": c.tag,
                            "title": c.title,
                            "description": c.text,
                        }
                        for c in t.clauses
                    ],
                }
                for t in info["train"].values()
            ],
            "test_tasks": [
                {
                    "task_id": t.task_id,
                    "title": t.title,
                    "base_prompt": t.core_prompt,
                    "clauses": [
                        {
                            "clause_id": c.clause_id,
                            "family": c.tag,
                            "title": c.title,
                            "description": c.text,
                        }
                        for c in t.clauses
                    ],
                }
                for t in info["test"].values()
            ],
        }

    available_cells: List[Dict[str, Any]] = []
    if CELLS_DIR.exists():
        for p in sorted(CELLS_DIR.glob("*.json")):
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
                if d.get("status") == "completed":
                    available_cells.append(
                        {
                            "file": p.name,
                            "model": d["model"],
                            "domain": d["domain"],
                            "method": d["method"],
                            "metrics": d["metrics"],
                        }
                    )
            except Exception:
                continue

    summary_data = None
    if (RESULTS_DIR / "summary.json").exists():
        try:
            summary_data = json.loads((RESULTS_DIR / "summary.json").read_text(encoding="utf-8"))
        except Exception:
            summary_data = None

    env_models = [m.strip() for m in os.environ.get("CLIFFRSI_MODELS", "").split(",") if m.strip()]
    default_models = env_models or ["qwen3.8-27b", "qwen3.6-35b-a3b", "inkling-2-mini"]
    single_oai_model = os.environ.get("OPENAI_MODEL", "").strip()
    if single_oai_model and single_oai_model not in default_models:
        default_models = [single_oai_model] + default_models

    return {
        "models": default_models,
        "domains": domains_meta,
        "available_cells": available_cells,
        "summary": summary_data,
    }


@app.get("/api/replay")
def get_replay(model: str, domain: str, method: str, task_id: Optional[str] = None) -> Dict[str, Any]:
    safe_model = model.replace("/", "_")
    cell_path = CELLS_DIR / f"{safe_model}__{domain}__{method}.json"
    if not cell_path.exists():
        raise HTTPException(status_code=404, detail=f"Cell {cell_path.name} not found yet.")
    payload = json.loads(cell_path.read_text(encoding="utf-8"))
    if task_id:
        for r in payload.get("train_results", []) + payload.get("test_results", []):
            if r["task_id"] == task_id:
                dom_info = REGISTRY.get(domain, {})
                tk: Optional[TaskSpec] = dom_info.get("train", {}).get(task_id) or dom_info.get("test", {}).get(task_id)
                task_meta = None
                if tk is not None:
                    task_meta = {
                        "task_id": tk.task_id,
                        "title": tk.title,
                        "base_prompt": tk.core_prompt,
                        "clauses": [
                            {
                                "clause_id": c.clause_id,
                                "family": c.tag,
                                "title": c.title,
                                "description": c.text,
                            }
                            for c in tk.clauses
                        ],
                    }
                return {
                    "cell_metrics": payload["metrics"],
                    "skill_bank": payload.get("skill_bank", []),
                    "task_meta": task_meta,
                    "result": r,
                }
        raise HTTPException(status_code=404, detail=f"Task {task_id} not found in {cell_path.name}")
    return payload


@app.post("/api/reset_session")
def reset_session(req: SessionResetRequest) -> Dict[str, Any]:
    with _SESSION_LOCK:
        if not req.domain and not req.model and not req.verifier_mode:
            all_keys = set(_SESSION_STATE.keys()) | set(_SESSION_EPOCH.keys())
            cleared = len(_SESSION_STATE)
            for k in all_keys:
                _SESSION_EPOCH[k] = _SESSION_EPOCH.get(k, 0) + 1
            _SESSION_STATE.clear()
            return {"status": "ok", "cleared_buckets": cleared}
        target_model = req.model.lower() if req.model else None
        candidate_keys = set(_SESSION_STATE.keys()) | set(_BUCKET_LOCKS.keys())
        keys_to_bump = [
            k
            for k in candidate_keys
            if (target_model is None or k[0] == target_model)
            and (req.domain is None or k[1] == req.domain)
            and (req.verifier_mode is None or k[2] == req.verifier_mode)
        ]
        cleared = 0
        for k in keys_to_bump:
            _SESSION_EPOCH[k] = _SESSION_EPOCH.get(k, 0) + 1
            if k in _SESSION_STATE:
                _SESSION_STATE.pop(k, None)
                cleared += 1
    return {"status": "ok", "cleared_buckets": cleared}


def _execute_live_run(
    req: LiveEvolveRequest,
    tk: TaskSpec,
    adapter: DomainAdapter,
    on_event: Optional[Any] = None,
) -> Dict[str, Any]:
    norm_model = req.model.lower()
    key = (norm_model, req.domain, req.verifier_mode)
    bucket_lock = _get_bucket_lock(key) if req.persist_session else None

    def _run_core(start_epoch: int, bank: SkillBank, anchors: List[Tuple[TaskSpec, List[str], str]]) -> Dict[str, Any]:
        eng = CliffRSIEngine(
            llm=_LLM,
            adapter=adapter,
            model=norm_model,
            finder_mode=req.finder_mode,
            verifier_mode=req.verifier_mode,
            enable_non_regression_gate=req.enable_non_regression_gate,
            use_trajectory_scaffold=req.use_trajectory_scaffold,
            max_rollout_budget=req.max_rollout_budget,
        )
        t_wall = time.perf_counter()
        res = eng.evolve_on_task(
            tk,
            bank,
            override_checker_code=req.override_checker_code or "",
            anchor_specs=anchors,
            on_event=on_event,
        )
        wall_s = round(time.perf_counter() - t_wall, 2)
        session_persisted = False
        if req.persist_session:
            with _SESSION_LOCK:
                if _SESSION_EPOCH.get(key, 0) == start_epoch and key in _SESSION_STATE:
                    live_bucket = _SESSION_STATE[key]
                    live_bucket["bank"] = copy.deepcopy(bank)
                    if res.initial_self_passed or res.final_self_passed:
                        existing_ids = {a[0].task_id for a in live_bucket["anchors"]}
                        if tk.task_id not in existing_ids:
                            live_bucket["anchors"].append(
                                (tk, [c.clause_id for c in tk.clauses], res.synthesized_checker_code or "")
                            )
                    session_persisted = True
        res_dict = res.to_dict()
        res_dict["wall_clock_s"] = wall_s
        res_dict["anchor_count"] = len(anchors)
        res_dict["session_persisted"] = session_persisted
        return {
            "task_meta": {
                "task_id": tk.task_id,
                "title": tk.title,
                "base_prompt": tk.core_prompt,
                "clauses": [
                    {
                        "clause_id": c.clause_id,
                        "family": c.tag,
                        "title": c.title,
                        "description": c.text,
                    }
                    for c in tk.clauses
                ],
            },
            "result": res_dict,
            "skill_bank": [s.__dict__ for s in bank.skills],
        }

    if bucket_lock is not None:
        with bucket_lock:
            _, bucket, start_epoch = _get_session_bucket(norm_model, req.domain, req.verifier_mode)
            with _SESSION_LOCK:
                working_bank = copy.deepcopy(bucket["bank"])
                anchors = [a for a in bucket["anchors"] if a[0].task_id != tk.task_id][-2:]
            return _run_core(start_epoch, working_bank, anchors)
    return _run_core(0, SkillBank(), [])


@app.post("/api/evolve")
def run_live_evolve(req: LiveEvolveRequest) -> Dict[str, Any]:
    if req.domain not in REGISTRY:
        raise HTTPException(status_code=400, detail=f"Unknown domain: {req.domain}")
    dom_info = REGISTRY[req.domain]
    tk: Optional[TaskSpec] = dom_info["train"].get(req.task_id) or dom_info["test"].get(req.task_id)
    if tk is None:
        raise HTTPException(status_code=404, detail=f"Unknown task_id: {req.task_id}")
    return _execute_live_run(req, tk, dom_info["adapter"])


@app.post("/api/evolve_stream")
def run_live_evolve_stream(req: LiveEvolveRequest) -> StreamingResponse:
    if req.domain not in REGISTRY:
        raise HTTPException(status_code=400, detail=f"Unknown domain: {req.domain}")
    dom_info = REGISTRY[req.domain]
    tk: Optional[TaskSpec] = dom_info["train"].get(req.task_id) or dom_info["test"].get(req.task_id)
    if tk is None:
        raise HTTPException(status_code=404, detail=f"Unknown task_id: {req.task_id}")
    adapter: DomainAdapter = dom_info["adapter"]

    ev_q: "queue.Queue[Optional[Dict[str, Any]]]" = queue.Queue()

    def _worker() -> None:
        try:
            done_payload = _execute_live_run(req, tk, adapter, on_event=lambda ev: ev_q.put(ev))
            ev_q.put({"type": "complete", **done_payload})
        except Exception as exc:
            ev_q.put({"type": "error", "detail": str(exc)})
        finally:
            ev_q.put(None)

    threading.Thread(target=_worker, daemon=True).start()

    def _event_gen() -> Iterator[str]:
        while True:
            item = ev_q.get()
            if item is None:
                break
            yield f"data: {json.dumps(item)}\n\n"

    return StreamingResponse(_event_gen(), media_type="text/event-stream")


@app.post("/api/test_checker")
def run_isolated_checker_test(req: CheckerTestRequest) -> Dict[str, Any]:
    if req.domain not in REGISTRY:
        raise HTTPException(status_code=400, detail=f"Unknown domain: {req.domain}")
    dom_info = REGISTRY[req.domain]
    tk: Optional[TaskSpec] = dom_info["train"].get(req.task_id) or dom_info["test"].get(req.task_id)
    if tk is None:
        raise HTTPException(status_code=404, detail=f"Unknown task_id: {req.task_id}")

    t0 = time.perf_counter()
    DEADLINE_SEC = 2.5
    deadline = t0 + DEADLINE_SEC
    ok_parse, parsed_clauses = _parse_sandboxed_clauses(req.checker_code, timeout_s=0.8)
    if not ok_parse and req.checker_code.strip():
        return {
            "task_id": tk.task_id,
            "passed_clauses": [],
            "failed_clauses": ["SYNTAX"],
            "details": {"SYNTAX": "Invalid or disallowed imports/syntax in checker module."},
            "timed_out": False,
            "deadline_exceeded": False,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }

    clause_list = [cid for cid, _ in parsed_clauses if cid != "BASE"] if parsed_clauses else [c.clause_id for c in tk.clauses]
    if req.active_clauses is not None:
        eff_active = list(req.active_clauses)
    elif isinstance(req.candidate_output, dict) and isinstance(req.candidate_output.get("active_clauses"), list):
        eff_active = list(req.candidate_output["active_clauses"])
    else:
        eff_active = list(clause_list)

    clean_out = DomainAdapter._sanitize_coldstart_output(req.candidate_output, eff_active)
    passed_ids: List[str] = []
    failed_ids: List[str] = []
    details: Dict[str, str] = {}
    timed_out = False
    deadline_exceeded = False

    ok_struct, msg_struct = DomainAdapter._structural_base_check(req.candidate_output, tk)
    if not ok_struct:
        failed_ids.append("BASE")
        details["BASE"] = msg_struct
    elif tk.domain == "plangrid" or not eff_active:
        rem = deadline - time.perf_counter()
        if rem <= 0.05:
            timed_out = True
            deadline_exceeded = True
            failed_ids.append("BASE")
            details["BASE"] = "request-deadline-exceeded:2.5s"
        else:
            eff_to = min(1.0, rem)
            ok_b, msg_b = _run_sandboxed_self_check(req.checker_code, "BASE", clean_out, tk.context_data, timeout_s=eff_to)
            if "timeout" in msg_b:
                timed_out = True
                if eff_to < 1.0 or (deadline - time.perf_counter()) <= 0.05:
                    deadline_exceeded = True
            details["BASE"] = msg_b
            (passed_ids if ok_b else failed_ids).append("BASE")
    else:
        passed_ids.append("BASE")
        details["BASE"] = "structural-base-ok"

    for cid in clause_list:
        rem = deadline - time.perf_counter()
        if rem <= 0.05:
            timed_out = True
            deadline_exceeded = True
            failed_ids.append(cid)
            details[cid] = "request-deadline-exceeded:2.5s"
            continue
        eff_to = min(1.0, rem)
        ok, msg = _run_sandboxed_self_check(
            req.checker_code, cid, clean_out, tk.context_data, timeout_s=eff_to
        )
        if "timeout" in msg:
            timed_out = True
            if eff_to < 1.0 or (deadline - time.perf_counter()) <= 0.05:
                deadline_exceeded = True
        details[cid] = msg
        if ok:
            passed_ids.append(cid)
        else:
            failed_ids.append(cid)

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    return {
        "task_id": tk.task_id,
        "passed_clauses": passed_ids,
        "failed_clauses": failed_ids,
        "details": details,
        "timed_out": timed_out,
        "deadline_exceeded": deadline_exceeded,
        "latency_ms": latency_ms,
    }


@app.post("/api/transfer_test")
def run_skill_transfer_probe(req: SkillTransferRequest) -> Dict[str, Any]:
    if req.domain not in REGISTRY:
        raise HTTPException(status_code=400, detail=f"Unknown domain: {req.domain}")
    dom_info = REGISTRY[req.domain]
    tk: Optional[TaskSpec] = dom_info["test"].get(req.task_id) or dom_info["train"].get(req.task_id)
    if tk is None:
        raise HTTPException(status_code=404, detail=f"Unknown task_id: {req.task_id}")
    adapter: DomainAdapter = dom_info["adapter"]

    zs_res = evaluate_zero_shot(_LLM, adapter, req.target_model, tk, skills=(), method_name="zero_shot")
    skill_objs = [CliffSkill(**sd) for sd in req.skills]
    bank = SkillBank(skill_objs)
    retrieved = bank.retrieve(tk, [c.clause_id for c in tk.clauses])
    tr_res = evaluate_zero_shot(_LLM, adapter, req.target_model, tk, skills=retrieved, method_name="cliffrsi_transfer")
    return {
        "zero_shot": zs_res.to_dict(),
        "with_skills": tr_res.to_dict(),
        "retrieved_skills": [s.__dict__ for s in retrieved],
    }


def main() -> None:
    import uvicorn

    host = os.environ.get("CLIFFRSI_HOST", "127.0.0.1")
    port = int(os.environ.get("CLIFFRSI_PORT", "8765"))
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    main()
