"""Core CliffRSI-Agent engine: Bolzano Cliff Bisection, Self-Scaffolded Stepping, Skill Compilation, and Cold-Start Factorization."""

from __future__ import annotations

import copy
import json
import math
import secrets
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from cliffrsi.llm import LLMClient, extract_json_object, extract_python_code


@dataclass
class Clause:
    clause_id: str
    tag: str
    title: str
    text: str
    # Deterministic environment/gold check: (agent_output, task_context) -> (passed, diagnostic_reason)
    gold_check: Callable[[Any, Dict[str, Any]], Tuple[bool, str]]


@dataclass
class TaskSpec:
    task_id: str
    domain: str  # "opsflow" | "plangrid" | "streamcode"
    split: str   # "train" | "test"
    title: str
    core_prompt: str
    clauses: List[Clause]
    context_data: Dict[str, Any]
    interaction_pairs: List[Tuple[str, str]] = field(default_factory=list)

    def render_prompt(
        self,
        active_clause_ids: Optional[Sequence[str]] = None,
        clause_lookup: Optional[Dict[str, Tuple[str, Callable[[Any, Dict[str, Any]], bool]]]] = None,
    ) -> str:
        if clause_lookup is not None:
            ids = list(active_clause_ids) if active_clause_ids is not None else [
                k for k in clause_lookup.keys() if k != "BASE"
            ]
            bullet_items = [
                f"- [{cid}] {clause_lookup[cid][0]}"
                for cid in ids
                if cid in clause_lookup and cid != "BASE"
            ]
            if not bullet_items:
                return f"{self.core_prompt.strip()}\n\nAdditional Policy/Constraint Clauses: None (base requirements only)."
            return (
                f"{self.core_prompt.strip()}\n\n"
                "Active Policy & Constraint Clauses (ALL must be satisfied):\n"
                + "\n".join(bullet_items)
            )

        if active_clause_ids is None:
            selected = self.clauses
        else:
            active_set = set(active_clause_ids)
            selected = [c for c in self.clauses if c.clause_id in active_set]

        if not selected:
            return f"{self.core_prompt.strip()}\n\nAdditional Policy/Constraint Clauses: None (base requirements only)."

        bullet_lines = "\n".join(f"- [{c.clause_id}] {c.text}" for c in selected)
        return f"{self.core_prompt.strip()}\n\nActive Policy & Constraint Clauses (ALL must be satisfied):\n{bullet_lines}"


@dataclass
class CliffSkill:
    skill_id: str
    domain: str
    source_task_id: str
    cliff_clause_id: str
    trigger: str
    pitfall: str
    remedy: str
    keywords: List[str] = field(default_factory=list)
    verified_non_regression: bool = True
    anchor_checked: bool = False

    def format_for_prompt(self) -> str:
        return (
            f"[Skill {self.skill_id} | Trigger: {self.trigger}]\n"
            f"  - Common Trap: {self.pitfall}\n"
            f"  - Verified Remedy: {self.remedy}"
        )


@dataclass
class RunTrace:
    active_clauses: List[str]
    passed: bool
    gold_passed: bool
    failed_clauses: List[str]
    gold_failed_clauses: List[str]
    feedback: str
    steps: List[Dict[str, Any]]
    final_output: Any
    raw_response: str
    llm_calls: int = 1
    input_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0

    def compact_summary(self, max_chars: int = 2800) -> str:
        if isinstance(self.final_output, dict):
            if "code" in self.final_output and self.final_output["code"]:
                body = f"```python\n{str(self.final_output['code']).strip()}\n```\nVerifier: {self.feedback}"
                return body[:max_chars] + ("\n...[truncated]" if len(body) > max_chars else "")
            if "final_db" in self.final_output:
                write_lines = []
                for idx, st in enumerate(self.steps, 1):
                    act = str(st.get("action", ""))
                    if any(act.startswith(rd) for rd in ("get_account_profile", "get_order_lines", "get_tax_and_promo_ledger", "list_hub_inventory")):
                        continue
                    obs = str(st.get("observation", ""))[:180]
                    write_lines.append(f"Step {idx}: {act} -> {obs}")
                notes = "\n".join(
                    ln.strip() for ln in self.raw_response.splitlines()
                    if ln.strip() and not ln.strip().startswith(("```", "{", "}", "\"tools\""))
                )[:900]
                db_str = json.dumps(self.final_output["final_db"], ensure_ascii=True)
                body = (f"Notes:\n{notes}\n" if notes else "") + "Mutations:\n" + "\n".join(write_lines) + f"\nFinal DB: {db_str}\nVerifier: {self.feedback}"
                return body[:max_chars] + ("\n...[truncated]" if len(body) > max_chars else "")
            if "schedule" in self.final_output or any(str(k).startswith("J") for k in self.final_output.keys()):
                notes = "\n".join(
                    ln.strip() for ln in self.raw_response.splitlines()
                    if ln.strip() and not ln.strip().startswith(("```", "{", "}"))
                )[:900]
                sched_str = json.dumps(self.final_output, ensure_ascii=True)
                body = (f"Notes:\n{notes}\n" if notes else "") + f"Schedule: {sched_str}\nVerifier: {self.feedback}"
                return body[:max_chars] + ("\n...[truncated]" if len(body) > max_chars else "")

        if self.steps:
            lines = []
            for idx, st in enumerate(self.steps, 1):
                act = st.get("action", "")
                obs = str(st.get("observation", ""))[:220]
                lines.append(f"Step {idx}: {act} -> {obs}")
            body = "\n".join(lines)
        else:
            body = self.raw_response
        if len(body) > max_chars:
            body = body[:max_chars] + "\n...[truncated]"
        return body


@dataclass
class BisectionProbe:
    probe_index: int
    tested_clauses: List[str]
    passed: bool
    gold_passed: bool
    feedback: str
    action_taken: str


@dataclass
class CliffRecord:
    cliff_index: int
    passing_base: List[str]
    cliff_clause_id: str
    cliff_clause_text: str
    probes: List[BisectionProbe]
    divergence_step: int
    divergence_summary: str
    bridged: bool
    bridge_attempts: int
    gold_cliff_genuine: bool
    distilled_skill: Optional[CliffSkill]
    trace_pos_summary: str
    trace_neg_summary: str
    trace_bridged_summary: str


@dataclass
class EvolutionResult:
    task_id: str
    domain: str
    method: str
    model: str
    initial_gold_passed: bool
    final_gold_passed: bool
    final_self_passed: bool
    total_rollouts: int
    total_llm_calls: int
    total_input_tokens: int
    total_output_tokens: int
    total_latency_s: float
    cliffs_found: List[CliffRecord]
    skills_compiled: List[CliffSkill]
    final_trace: RunTrace
    synthesized_checker_code: str = ""
    initial_self_passed: bool = False
    base_passed: Optional[bool] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class DomainAdapter:
    """Interface implemented by OpsFlow, PlanGrid, and StreamCode."""

    domain_name: str = "base"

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
        raise NotImplementedError

    @staticmethod
    def _structural_base_check(output: Any, task: TaskSpec) -> Tuple[bool, str]:
        """Task-agnostic output schema/syntax check with zero gold answer access."""
        if not isinstance(output, dict):
            return False, "Agent output must be a dictionary."
        if task.domain == "opsflow":
            st = output.get("final_db")
            if not isinstance(st, dict):
                return False, "Missing final_db state dictionary."
            if st.get("refund_issued_cents") is None or st.get("rescheduled_hub") is None or st.get("submitted_summary") is None:
                return False, "Must call issue_refund, reschedule_shipment, and submit_resolution."
            return True, "ok"
        if task.domain == "plangrid":
            sched = output.get("schedule", output)
            spec = task.context_data.get("spec", {})
            jobs = [j["id"] for j in spec.get("jobs", [])]
            horizon = int(spec.get("horizon", 8))
            if not isinstance(sched, dict):
                return False, "Schedule must be a JSON object."
            for jid in jobs:
                val = sched.get(jid)
                if not isinstance(val, int) or isinstance(val, bool):
                    return False, f"Missing or non-integer start slot for {jid}."
                dur = int(spec.get("job_map", {}).get(jid, {}).get("dur", 1))
                if val < 0 or val + dur > horizon:
                    return False, f"Job {jid} interval [{val}, {val + dur}) outside [0, {horizon}]."
            return True, "ok"
        if task.domain == "streamcode":
            code = str(output.get("code", "")).strip()
            if not code or "def process_stream" not in code:
                return False, "Missing `def process_stream(events, cfg)` implementation."
            if "compile_error" in output:
                return False, str(output["compile_error"])
            return True, "ok"
        return True, "ok"

    @staticmethod
    def _sanitize_coldstart_output(output: Any, active_clause_ids: Sequence[str]) -> Any:
        """Strip any benchmark gold/suite fields before passing output to Cold-Start checks."""
        if not isinstance(output, dict):
            return output
        blocked = {"expected_map", "suite_results", "suite_errors"}
        clean = {k: v for k, v in output.items() if k not in blocked and not str(k).startswith("_")}
        clean["active_clauses"] = list(active_clause_ids)
        return clean

    @staticmethod
    def evaluate_clauses(
        output: Any,
        task: TaskSpec,
        active_clause_ids: Sequence[str],
        custom_checks: Optional[Dict[str, Callable[[Any, Dict[str, Any]], Tuple[bool, str]]]] = None,
    ) -> Tuple[bool, List[str], str]:
        if custom_checks is not None:
            ok_struct, msg_struct = DomainAdapter._structural_base_check(output, task)
            if not ok_struct:
                return False, ["BASE"], f"[BASE] {msg_struct}"
            clean_out = DomainAdapter._sanitize_coldstart_output(output, active_clause_ids)
            clean_ctx = {k: v for k, v in task.context_data.items() if not str(k).startswith("_")}
            if not active_clause_ids:
                if "BASE" in custom_checks:
                    ok_b, msg_b = custom_checks["BASE"](clean_out, clean_ctx)
                    if not ok_b:
                        return False, ["BASE"], f"[BASE] {msg_b}"
                return True, [], "Baseline Cold-Start check satisfied."
            # For PlanGrid, baseline precedence edges in core_prompt apply alongside active clauses
            if task.domain == "plangrid" and "BASE" in custom_checks:
                ok_b, msg_b = custom_checks["BASE"](clean_out, clean_ctx)
                if not ok_b:
                    return False, ["BASE"], f"[BASE] {msg_b}"
            failed_cs: List[str] = []
            msgs_cs: List[str] = []
            for cid in active_clause_ids:
                if cid in custom_checks:
                    ok, msg = custom_checks[cid](clean_out, clean_ctx)
                else:
                    ok, msg = False, f"Missing synthesized check for {cid}"
                if not ok:
                    failed_cs.append(cid)
                    msgs_cs.append(f"[{cid}] {msg}")
            return len(failed_cs) == 0, failed_cs, "; ".join(msgs_cs) if msgs_cs else "All active Cold-Start clauses satisfied."

        # Sandbox mode: deterministic environment/unit checks
        base_fn = task.context_data.get("_base_check")
        if callable(base_fn):
            ok_base, msg_base = base_fn(output, task.context_data)
            if not ok_base:
                return False, ["BASE"], f"[BASE] {msg_base}"

        failed: List[str] = []
        msgs: List[str] = []
        clause_map = {c.clause_id: c for c in task.clauses}
        for cid in active_clause_ids:
            if cid in clause_map:
                ok, msg = clause_map[cid].gold_check(output, task.context_data)
            else:
                ok, msg = True, "ok"
            if not ok:
                failed.append(cid)
                msgs.append(f"[{cid}] {msg}")
        return len(failed) == 0, failed, "; ".join(msgs) if msgs else "All active clauses satisfied."


def compute_trajectory_divergence(trace_pos: RunTrace, trace_neg: RunTrace) -> Tuple[int, str]:
    """Identify the earliest semantic step or code line where failing trace diverges from passing scaffold."""
    if isinstance(trace_pos.final_output, dict) and "code" in trace_pos.final_output and isinstance(trace_neg.final_output, dict) and "code" in trace_neg.final_output:
        lp = [ln.strip() for ln in str(trace_pos.final_output["code"]).splitlines() if ln.strip() and not ln.strip().startswith("#")]
        ln_neg = [ln.strip() for ln in str(trace_neg.final_output["code"]).splitlines() if ln.strip() and not ln.strip().startswith("#")]
        for i in range(min(len(lp), len(ln_neg))):
            if lp[i].replace('"', "'") != ln_neg[i].replace('"', "'"):
                return i + 1, f"Code line {i+1}: passing `{lp[i][:85]}` vs failing `{ln_neg[i][:85]}`."
        if len(lp) != len(ln_neg):
            idx = min(len(lp), len(ln_neg)) + 1
            extra = ln_neg[idx - 1] if len(ln_neg) >= idx else "omitted block"
            return idx, f"Code line {idx}: `{extra[:90]}` ({trace_neg.feedback[:110]})."

    if trace_pos.steps and trace_neg.steps:
        limit = min(len(trace_pos.steps), len(trace_neg.steps))
        for i in range(limit):
            a_pos = trace_pos.steps[i].get("action", "")
            a_neg = trace_neg.steps[i].get("action", "")
            if a_pos.replace('"', "'") != a_neg.replace('"', "'"):
                return i + 1, f"Step {i+1}: passing trace executed `{a_pos[:90]}`, whereas failing trace executed `{a_neg[:90]}`."
        if len(trace_pos.steps) != len(trace_neg.steps):
            idx = limit + 1
            extra = trace_neg.steps[limit].get("action", "") if len(trace_neg.steps) > limit else "terminated early"
            return idx, f"Step {idx}: trace length diverged ({len(trace_pos.steps)} vs {len(trace_neg.steps)} steps; `{extra[:90]}`)."
    lines_p = [ln.strip() for ln in trace_pos.raw_response.splitlines() if ln.strip()]
    lines_n = [ln.strip() for ln in trace_neg.raw_response.splitlines() if ln.strip()]
    for i in range(min(len(lines_p), len(lines_n))):
        if lines_p[i] != lines_n[i]:
            return i + 1, f"Line {i+1}: `{lines_p[i][:75]}` vs `{lines_n[i][:75]}`"
    return 1, f"Output differed under active cliff check ({trace_neg.feedback[:120]})."


class SkillBank:
    """Stores verified Contrastive Cliff Skills and retrieves relevant skills for unseen tasks."""

    def __init__(self, skills: Optional[List[CliffSkill]] = None) -> None:
        self.skills: List[CliffSkill] = list(skills or [])
        self._fail_streaks: Dict[str, int] = {}

    def add(self, skill: CliffSkill) -> None:
        self.skills.append(skill)
        self._fail_streaks[skill.skill_id] = 0

    def record_task_outcome(
        self,
        used_skills: Sequence[CliffSkill],
        passed: bool,
        max_streak: int = 2,
    ) -> None:
        if not used_skills:
            return
        if passed:
            for sk in used_skills:
                self._fail_streaks[sk.skill_id] = 0
            return
        evict_ids = set()
        for sk in used_skills:
            cnt = self._fail_streaks.get(sk.skill_id, 0) + 1
            self._fail_streaks[sk.skill_id] = cnt
            if cnt >= max_streak:
                evict_ids.add(sk.skill_id)
        if evict_ids:
            self.skills = [s for s in self.skills if s.skill_id not in evict_ids]

    def retrieve(self, task: TaskSpec, active_clause_ids: Optional[Sequence[str]] = None, top_k: int = 4) -> List[CliffSkill]:
        domain_skills = [s for s in self.skills if s.domain == task.domain and s.verified_non_regression]
        if not domain_skills:
            return []
        prompt_lower = task.render_prompt(active_clause_ids).lower()
        scored: List[Tuple[float, int, CliffSkill]] = []
        for idx, sk in enumerate(domain_skills):
            score = 0.0
            for kw in sk.keywords:
                kw_l = kw.lower().strip()
                if len(kw_l) >= 3 and kw_l in prompt_lower:
                    score += 2.0
            for tok in sk.trigger.lower().replace(",", " ").replace("/", " ").split():
                if len(tok) >= 4 and tok in prompt_lower:
                    score += 0.6
            if score > 0:
                scored.append((score, -idx, sk))
        scored.sort(reverse=True)
        return [item[2] for item in scored[:top_k]]


_SANDBOX_CHECK_RUNNER = r"""
import bisect, builtins, collections, copy, dataclasses, functools, heapq, io, itertools, json, math, re, sys, types, typing
try:
    import resource
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
    resource.setrlimit(resource.RLIMIT_CPU, (3, 3))
except Exception:
    pass

_real_stdout = sys.stdout
_json_dumps = json.dumps
_json_loads = json.loads
_raw_stdin = sys.stdin.read()
sys.stdout = io.StringIO()
sys.stderr = io.StringIO()

PRELOADED_MODULES = {
    "math": math,
    "json": json,
    "copy": copy,
    "re": re,
    "collections": collections,
    "itertools": itertools,
    "functools": functools,
    "typing": typing,
    "dataclasses": dataclasses,
    "heapq": heapq,
    "bisect": bisect,
    "io": types.SimpleNamespace(StringIO=io.StringIO),
}

def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    root = str(name).split(".")[0]
    if root not in PRELOADED_MODULES:
        raise ImportError(f"Blocked import in worker check: {name}")
    return PRELOADED_MODULES[root]

SAFE_BUILTINS = {
    k: getattr(builtins, k)
    for k in (
        "abs", "all", "any", "AssertionError", "AttributeError", "bool",
        "callable", "chr", "dict", "divmod", "enumerate", "Exception",
        "exec", "filter", "float", "frozenset", "hasattr", "IndexError", "int",
        "isinstance", "issubclass", "iter", "KeyError", "len", "list", "map",
        "max", "min", "NameError", "next", "object", "ord", "pow", "print",
        "range", "repr", "reversed", "round", "RuntimeError", "set", "slice",
        "sorted", "StopIteration", "str", "tuple", "type", "TypeError",
        "ValueError", "sum", "zip", "ZeroDivisionError", "True", "False", "None",
    )
    if hasattr(builtins, k)
}
SAFE_BUILTINS["__import__"] = _safe_import

payload = _json_loads(_raw_stdin)
_nonce = str(payload.pop("nonce", ""))
ns = {
    "__builtins__": SAFE_BUILTINS,
    "math": math,
    "json": json,
    "copy": copy,
    "re": re,
    "collections": collections,
}
_verdict = {"ok": False, "passed": False, "msg": "uninitialized"}
try:
    exec(payload["code"], ns, ns)
    if payload["mode"] == "parse_clauses":
        raw = []
        if isinstance(ns.get("CLAUSES"), list):
            for it in ns["CLAUSES"]:
                if isinstance(it, (list, tuple)) and len(it) >= 2:
                    raw.append([str(it[0]).strip(), str(it[1]).strip()])
                elif isinstance(it, dict):
                    raw.append([str(it.get("clause_id", "")).strip(), str(it.get("text", "")).strip()])
        _verdict = {"ok": callable(ns.get("self_check")), "clauses": raw}
    else:
        fn = ns.get("self_check")
        if not callable(fn):
            _verdict = {"passed": False, "msg": "self_check_not_callable"}
        else:
            r = fn(payload["clause_id"], payload["output"], payload["context"])
            if isinstance(r, (list, tuple)) and len(r) == 2:
                _verdict = {"passed": bool(r[0]) if isinstance(r[0], (bool, int)) else False, "msg": str(r[1])}
            elif isinstance(r, bool):
                _verdict = {"passed": r, "msg": "self-check result"}
            else:
                _verdict = {"passed": False, "msg": "invalid-return-type"}
except BaseException as exc:
    _verdict = {"ok": False, "passed": False, "msg": f"self-check-exception:{type(exc).__name__}:{exc}"}

_real_stdout.write(f"\n__CLIFFRSI_{_nonce}__:" + _json_dumps(_verdict) + "\n")
_real_stdout.flush()
"""


def _run_sandboxed_self_check(
    code_str: str,
    clause_id: str,
    output: Any,
    context: Dict[str, Any],
    timeout_s: float = 3.0,
) -> Tuple[bool, str]:
    clean_ctx = {k: v for k, v in context.items() if not str(k).startswith("_")}
    if isinstance(output, dict):
        clean_out: Any = {k: v for k, v in output.items() if k not in {"expected_map", "suite_results", "suite_errors"} and not str(k).startswith("_")}
    else:
        clean_out = output
    nonce = secrets.token_hex(16)
    sentinel = f"__CLIFFRSI_{nonce}__:"
    req_json = json.dumps(
        {
            "nonce": nonce,
            "mode": "check",
            "code": code_str,
            "clause_id": clause_id,
            "output": clean_out,
            "context": clean_ctx,
        },
        default=str,
    )
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", _SANDBOX_CHECK_RUNNER],
            input=req_json,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            cwd=tempfile.gettempdir(),
            env={"PYTHONIOENCODING": "utf-8"},
        )
        if proc.returncode != 0:
            return False, f"self-check-nonzero-exit:{proc.returncode}"
        matched = [ln[len(sentinel):] for ln in proc.stdout.splitlines() if ln.startswith(sentinel)]
        if len(matched) != 1:
            return False, "self-check-missing-verdict-frame"
        res = json.loads(matched[0])
        return res.get("passed") is True, str(res.get("msg", "self-check"))
    except subprocess.TimeoutExpired:
        return False, f"self-check-timeout:{timeout_s}s"
    except Exception as exc:
        return False, f"self-check-runner-error:{exc}"


def _parse_sandboxed_clauses(code_str: str, timeout_s: float = 3.0) -> Tuple[bool, List[Tuple[str, str]]]:
    nonce = secrets.token_hex(16)
    sentinel = f"__CLIFFRSI_{nonce}__:"
    req_json = json.dumps({"nonce": nonce, "mode": "parse_clauses", "code": code_str})
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", _SANDBOX_CHECK_RUNNER],
            input=req_json,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            cwd=tempfile.gettempdir(),
            env={"PYTHONIOENCODING": "utf-8"},
        )
        if proc.returncode != 0:
            return False, []
        matched = [ln[len(sentinel):] for ln in proc.stdout.splitlines() if ln.startswith(sentinel)]
        if len(matched) != 1:
            return False, []
        res = json.loads(matched[0])
        clauses = [(str(c[0]), str(c[1])) for c in res.get("clauses", []) if len(c) >= 2]
        return res.get("ok") is True, clauses
    except Exception:
        return False, []


class ColdStartFactorizer:
    """Decomposes a raw natural-language task into core prompt + atomic clauses + executable Python checks."""

    @staticmethod
    def factorize(
        llm: LLMClient,
        model: str,
        task: TaskSpec,
        override_checker_code: str = "",
    ) -> Tuple[List[Tuple[str, str]], Dict[str, Callable[[Any, Dict[str, Any]], Tuple[bool, str]]], LLMResponseSummary, str]:
        full_prompt = task.render_prompt([c.clause_id for c in task.clauses])
        schema_hint = json.dumps(
            {k: v for k, v in task.context_data.items() if not k.startswith("_")},
            indent=2,
            default=str,
        )[:2200]

        if override_checker_code.strip():
            ok_ov, parsed_ov = _parse_sandboxed_clauses(override_checker_code)
            c_list_ov = [it for it in (parsed_ov if parsed_ov else [(c.clause_id, c.text) for c in task.clauses]) if it[0] != "BASE"]
            c_map_ov: Dict[str, Callable[[Any, Dict[str, Any]], Tuple[bool, str]]] = {}
            for cid in ["BASE"] + [c_id for c_id, _ in c_list_ov]:
                def _mk_ov(c_id: str) -> Callable[[Any, Dict[str, Any]], Tuple[bool, str]]:
                    def _chk(out: Any, ctx: Dict[str, Any]) -> Tuple[bool, str]:
                        if not ok_ov:
                            return False, "override-check-invalid-module"
                        return _run_sandboxed_self_check(override_checker_code, c_id, out, ctx)
                    return _chk
                c_map_ov[cid] = _mk_ov(cid)
            return c_list_ov, c_map_ov, LLMResponseSummary(0, 0, 0, 0.0), override_checker_code

        sys_prompt = (
            "You decompose complex agent specifications into atomic testable clauses and write deterministic Python checks. "
            "Output ONE clean self-contained ```python ... ``` module defining `CLAUSES` and `self_check(clause_id, output, context)`."
        )
        user_prompt = f"""Given the following task specification and input context, extract each requirement clause (keeping IDs C1..C8) into `CLAUSES` and write a deterministic Python function `self_check(clause_id, output, context)` returning `(passed: bool, message: str)` that checks `"BASE"` (the baseline core workflow when no extra clauses apply) as well as each individual `clause_id` (`"C1"`..`"C8"`).

Task Specification:
{full_prompt}

Task Domain: {task.domain}
Context Data Preview:
{schema_hint}

Exact Output Schema by Domain:
- If domain == "opsflow": `output` is `{{"final_db": {{"refund_issued_cents": int, "voucher_issued_cents": int, "rescheduled_hub": str, "compliance_ticket": str|None, "refund_calls": int, "submitted_summary": dict}}, "tool_log": list, "active_clauses": list}}`, and `context` has `context["scenario"]`. For `clause_id == "BASE"`, verify the Baseline Rule when `active_clauses == []`; for `"C1"`..`"C8"`, compute expected values honoring ONLY `output.get("active_clauses", [clause_id])`!
- If domain == "plangrid": `output` is `{{"schedule": {{"J1": int, ..., "J7": int}}, "active_clauses": list}}` (or top-level job->slot dict), and `context` has `context["spec"]`. For `clause_id == "BASE"`, verify horizon bounds and `spec["precedence"]` edges.
- If domain == "streamcode": `output` is `{{"code": "<python code defining process_stream(events, cfg)>", "active_clauses": list}}`, and `context` has `context["cfg"]`. Inside `self_check`, `exec(output["code"], ns, ns)` and test `ns["process_stream"]` on a small targeted event list exercising `"BASE"` (when `clause_id == "BASE"`) or `clause_id` alone.
- Worker Environment Rule: Do NOT import `sys`, `os`, `subprocess`, or `traceback` (they are blocked in the isolated worker); only `math`, `json`, `copy`, `re`, `collections`, `itertools`, `functools`, `typing`, `dataclasses`, `heapq`, `bisect`, and `io` (`StringIO`) are available.

Output ONLY a single ```python ... ``` block with exact structure:
```python
CLAUSES = [
    ("C1", "<concise requirement text for C1>"),
    # ... through C8
]

def self_check(clause_id, output, context):
    # deterministic check for "BASE" and "C1".."C8" returning (bool, str)
    return True, "ok"
```"""
        resp = llm.complete(
            model=model,
            system=sys_prompt,
            messages=[{"role": "user", "content": user_prompt}],
            temperature=0.0,
            max_tokens=5600,
            salt="cs_v3_zerogold",
        )
        summary = LLMResponseSummary(1, resp.input_tokens, resp.output_tokens, resp.latency_s)
        try:
            code_str = extract_python_code(resp.text)
            if "def self_check" not in code_str:
                parsed = extract_json_object(resp.text)
                raw_clauses = [(str(it.get("clause_id", "")).strip(), str(it.get("text", "")).strip()) for it in parsed.get("clauses", [])]
                code_str = parsed.get("python_checker", "")
            else:
                raw_clauses = []
            ok_fn, sandbox_clauses = _parse_sandboxed_clauses(code_str)
            if not raw_clauses and sandbox_clauses:
                raw_clauses = sandbox_clauses
            if not raw_clauses:
                raw_clauses = [(c.clause_id, c.text) for c in task.clauses]

            clause_list: List[Tuple[str, str]] = []
            check_map: Dict[str, Callable[[Any, Dict[str, Any]], Tuple[bool, str]]] = {}
            for cid, txt in raw_clauses:
                if not cid or not txt or cid == "BASE":
                    continue
                clause_list.append((cid, txt))
            if ok_fn:
                for cid in ["BASE"] + [c_id for c_id, _ in clause_list]:
                    def _make_chk(c_id: str) -> Callable[[Any, Dict[str, Any]], Tuple[bool, str]]:
                        def _chk(out: Any, ctx: Dict[str, Any]) -> Tuple[bool, str]:
                            return _run_sandboxed_self_check(code_str, c_id, out, ctx)
                        return _chk
                    check_map[cid] = _make_chk(cid)
            if clause_list and ok_fn:
                return clause_list, check_map, summary, code_str
        except Exception:
            pass

        fallback_clauses = [(c.clause_id, c.text) for c in task.clauses]
        fallback_checks = {cid: (lambda out, ctx: (False, "fallback-check-unusable")) for cid in ["BASE"] + [c.clause_id for c in task.clauses]}
        return fallback_clauses, fallback_checks, summary, "# fallback checker (fail-closed)\ndef self_check(clause_id, output, context):\n    return False, 'fallback-check-unusable'"


@dataclass
class LLMResponseSummary:
    calls: int = 0
    in_tokens: int = 0
    out_tokens: int = 0
    latency_s: float = 0.0


class CliffRSIEngine:
    """Main CliffRSI-Agent self-improvement loop supporting Bisect, Linear, and Cold-Start modes."""

    def __init__(
        self,
        llm: LLMClient,
        adapter: DomainAdapter,
        model: str,
        finder_mode: str = "bisect",       # "bisect" | "linear" | "single_clause"
        verifier_mode: str = "sandbox",    # "sandbox" | "cold_start"
        enable_non_regression_gate: bool = True,
        use_trajectory_scaffold: bool = True,
        max_rollout_budget: int = 16,
        max_bridge_attempts: int = 3,
    ) -> None:
        self.llm = llm
        self.adapter = adapter
        self.model = model
        self.finder_mode = finder_mode
        self.verifier_mode = verifier_mode
        self.enable_non_regression_gate = enable_non_regression_gate
        self.use_trajectory_scaffold = use_trajectory_scaffold
        self.max_rollout_budget = max_rollout_budget
        self.max_bridge_attempts = max_bridge_attempts

    def evolve_on_task(
        self,
        task: TaskSpec,
        skill_bank: SkillBank,
        override_checker_code: str = "",
        anchor_specs: Sequence[Tuple[TaskSpec, Sequence[str], str]] = (),
        on_event: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> EvolutionResult:
        rollouts = 0
        llm_calls = 0
        in_tok = 0
        out_tok = 0
        latency = 0.0
        cliffs_found: List[CliffRecord] = []
        new_skills: List[CliffSkill] = []

        def _emit(ev_type: str, **payload: Any) -> None:
            if on_event is not None:
                on_event({"type": ev_type, "rollouts": rollouts, "latency_s": round(latency, 2), **payload})

        def _account_trace(tr: RunTrace) -> None:
            nonlocal rollouts, llm_calls, in_tok, out_tok, latency
            rollouts += 1
            llm_calls += tr.llm_calls
            in_tok += tr.input_tokens
            out_tok += tr.output_tokens
            latency += tr.latency_s

        def _account_resp(in_t: int, out_t: int, lat: float, calls: int = 1) -> None:
            nonlocal llm_calls, in_tok, out_tok, latency
            llm_calls += calls
            in_tok += in_t
            out_tok += out_t
            latency += lat

        custom_lookup: Optional[Dict[str, Tuple[str, Callable[[Any, Dict[str, Any]], Tuple[bool, str]]]]] = None
        synth_code = ""
        if self.verifier_mode == "cold_start":
            c_list, c_checks, f_sum, synth_code = ColdStartFactorizer.factorize(self.llm, self.model, task, override_checker_code)
            _account_resp(f_sum.in_tokens, f_sum.out_tokens, f_sum.latency_s, f_sum.calls)
            custom_lookup = {cid: (txt, c_checks[cid]) for cid, txt in c_list if cid in c_checks}
            if "BASE" in c_checks:
                custom_lookup["BASE"] = ("Baseline core workflow", c_checks["BASE"])
            all_clause_ids = [cid for cid, _ in c_list if cid != "BASE"]
        else:
            all_clause_ids = [c.clause_id for c in task.clauses]

        def _run_subset(active_ids: Sequence[str], extra_skills: Sequence[CliffSkill] = (), guidance: str = "", salt: str = "") -> RunTrace:
            retrieved = skill_bank.retrieve(task, active_ids)
            merged_skills = list(retrieved) + [s for s in extra_skills if s not in retrieved]
            tr = self.adapter.run_agent(
                llm=self.llm,
                model=self.model,
                task=task,
                active_clause_ids=active_ids,
                skills=merged_skills,
                extra_guidance=guidance,
                salt=salt,
                clause_lookup=custom_lookup,
            )
            _account_trace(tr)
            return tr

        prior_retrieved = skill_bank.retrieve(task, all_clause_ids)

        # 1. Evaluate full task T(F) first
        full_trace = _run_subset(all_clause_ids)
        _emit("endpoint_full", passed=full_trace.passed, gold_passed=full_trace.gold_passed, active_clauses=list(all_clause_ids))
        initial_gold_passed = full_trace.gold_passed
        initial_self_passed = full_trace.passed
        if full_trace.passed:
            if self.enable_non_regression_gate:
                skill_bank.record_task_outcome(prior_retrieved, True)
            return EvolutionResult(
                task_id=task.task_id,
                domain=task.domain,
                method=f"cliffrsi_{self.verifier_mode}_{self.finder_mode}",
                model=self.model,
                initial_gold_passed=initial_gold_passed,
                final_gold_passed=full_trace.gold_passed,
                final_self_passed=full_trace.passed,
                total_rollouts=rollouts,
                total_llm_calls=llm_calls,
                total_input_tokens=in_tok,
                total_output_tokens=out_tok,
                total_latency_s=latency,
                cliffs_found=[],
                skills_compiled=[],
                final_trace=full_trace,
                synthesized_checker_code=synth_code,
                initial_self_passed=initial_self_passed,
                base_passed=True,
            )

        if rollouts >= self.max_rollout_budget:
            if self.enable_non_regression_gate:
                skill_bank.record_task_outcome(prior_retrieved, False)
            return EvolutionResult(
                task_id=task.task_id,
                domain=task.domain,
                method=f"cliffrsi_{self.verifier_mode}_{self.finder_mode}",
                model=self.model,
                initial_gold_passed=initial_gold_passed,
                final_gold_passed=full_trace.gold_passed,
                final_self_passed=full_trace.passed,
                total_rollouts=rollouts,
                total_llm_calls=llm_calls,
                total_input_tokens=in_tok,
                total_output_tokens=out_tok,
                total_latency_s=latency,
                cliffs_found=[],
                skills_compiled=[],
                final_trace=full_trace,
                synthesized_checker_code=synth_code,
                initial_self_passed=initial_self_passed,
                base_passed=None,
            )

        # 2. Evaluate base task T(empty)
        base_trace = _run_subset([])
        _emit("endpoint_base", passed=base_trace.passed, gold_passed=base_trace.gold_passed)
        if not base_trace.passed:
            # Retry base once with explicit base feedback if needed
            if rollouts < self.max_rollout_budget:
                base_trace = _run_subset([], guidance=f"Fix base error: {base_trace.feedback}", salt="base_retry")
                _emit("endpoint_base", passed=base_trace.passed, gold_passed=base_trace.gold_passed)
            if not base_trace.passed:
                if self.enable_non_regression_gate:
                    skill_bank.record_task_outcome(prior_retrieved, False)
                return EvolutionResult(
                    task_id=task.task_id,
                    domain=task.domain,
                    method=f"cliffrsi_{self.verifier_mode}_{self.finder_mode}",
                    model=self.model,
                    initial_gold_passed=initial_gold_passed,
                    final_gold_passed=full_trace.gold_passed,
                    final_self_passed=full_trace.passed,
                    total_rollouts=rollouts,
                    total_llm_calls=llm_calls,
                    total_input_tokens=in_tok,
                    total_output_tokens=out_tok,
                    total_latency_s=latency,
                    cliffs_found=[],
                    skills_compiled=[],
                    final_trace=full_trace,
                    synthesized_checker_code=synth_code,
                    initial_self_passed=initial_self_passed,
                    base_passed=False,
                )

        # 3. Iterative Cliff Bisection & Self-Scaffolded Stepping
        passing_P: List[str] = []
        trace_pos: RunTrace = base_trace
        remaining_R: List[str] = list(all_clause_ids)
        trace_fail_PR: RunTrace = full_trace
        active_task_skills: List[CliffSkill] = []
        cliff_counter = 0

        while remaining_R and rollouts < self.max_rollout_budget:
            cliff_counter += 1
            probes: List[BisectionProbe] = []

            if self.finder_mode == "bisect":
                curr_P = list(passing_P)
                curr_R = list(remaining_R)
                curr_pos = trace_pos
                curr_neg = trace_fail_PR
                p_idx = 0
                while len(curr_R) > 1 and rollouts < self.max_rollout_budget:
                    p_idx += 1
                    mid = len(curr_R) // 2
                    r1, r2 = curr_R[:mid], curr_R[mid:]
                    candidate_ids = curr_P + r1
                    probe_tr = _run_subset(candidate_ids, extra_skills=active_task_skills)
                    if probe_tr.passed:
                        pb = BisectionProbe(p_idx, candidate_ids, True, probe_tr.gold_passed, probe_tr.feedback, "advance_P")
                        probes.append(pb)
                        _emit("probe", cliff_index=cliff_counter, probe=asdict(pb))
                        curr_P = candidate_ids
                        curr_pos = probe_tr
                        curr_R = r2
                    else:
                        pb = BisectionProbe(p_idx, candidate_ids, False, probe_tr.gold_passed, probe_tr.feedback, "narrow_R")
                        probes.append(pb)
                        _emit("probe", cliff_index=cliff_counter, probe=asdict(pb))
                        curr_R = r1
                        curr_neg = probe_tr
                cliff_clause_id = curr_R[0]
                passing_P = curr_P
                trace_pos = curr_pos
                trace_neg_cliff = curr_neg

            elif self.finder_mode == "linear":
                curr_P = list(passing_P)
                curr_pos = trace_pos
                curr_neg = trace_fail_PR
                cliff_clause_id = remaining_R[-1]
                for p_idx, cid in enumerate(remaining_R, 1):
                    if rollouts >= self.max_rollout_budget:
                        cliff_clause_id = cid
                        break
                    if len(curr_P) + 1 == len(passing_P) + len(remaining_R):
                        cliff_clause_id = cid
                        break
                    candidate_ids = curr_P + [cid]
                    probe_tr = _run_subset(candidate_ids, extra_skills=active_task_skills)
                    if probe_tr.passed:
                        pb = BisectionProbe(p_idx, candidate_ids, True, probe_tr.gold_passed, probe_tr.feedback, "advance_P")
                        probes.append(pb)
                        _emit("probe", cliff_index=cliff_counter, probe=asdict(pb))
                        curr_P = candidate_ids
                        curr_pos = probe_tr
                    else:
                        pb = BisectionProbe(p_idx, candidate_ids, False, probe_tr.gold_passed, probe_tr.feedback, "found_cliff")
                        probes.append(pb)
                        _emit("probe", cliff_index=cliff_counter, probe=asdict(pb))
                        cliff_clause_id = cid
                        curr_neg = probe_tr
                        break
                passing_P = curr_P
                trace_pos = curr_pos
                trace_neg_cliff = curr_neg

            else:  # "single_clause": tests each clause alone T({c_k}), missing multi-clause interaction context!
                cliff_clause_id = remaining_R[0]
                trace_neg_cliff = trace_fail_PR
                for p_idx, cid in enumerate(remaining_R, 1):
                    if rollouts >= self.max_rollout_budget:
                        break
                    probe_tr = _run_subset([cid], extra_skills=active_task_skills)
                    pb = BisectionProbe(p_idx, [cid], probe_tr.passed, probe_tr.gold_passed, probe_tr.feedback, "isolated_probe")
                    probes.append(pb)
                    _emit("probe", cliff_index=cliff_counter, probe=asdict(pb))
                    if not probe_tr.passed:
                        cliff_clause_id = cid
                        trace_neg_cliff = probe_tr
                        break

            if rollouts >= self.max_rollout_budget:
                break

            # Resolve clause text
            if custom_lookup and cliff_clause_id in custom_lookup:
                cliff_text = custom_lookup[cliff_clause_id][0]
            else:
                match_c = [c.text for c in task.clauses if c.clause_id == cliff_clause_id]
                cliff_text = match_c[0] if match_c else cliff_clause_id

            div_step, div_summary = compute_trajectory_divergence(trace_pos, trace_neg_cliff)
            gold_cliff_genuine = trace_pos.gold_passed and (not trace_neg_cliff.gold_passed)
            _emit(
                "cliff_isolated",
                cliff_index=cliff_counter,
                passing_base=list(passing_P),
                cliff_clause_id=cliff_clause_id,
                cliff_clause_text=cliff_text,
            )

            # 4. Self-Scaffolded Cliff Bridging: adapt trace_pos across single delta cliff_clause_id
            target_cliff_ids = passing_P + [cliff_clause_id]
            bridged = False
            bridge_tries = 0
            initial_neg_cliff = trace_neg_cliff
            trace_bridged = trace_neg_cliff

            for b_try in range(1, self.max_bridge_attempts + 1):
                if rollouts >= self.max_rollout_budget:
                    break
                bridge_tries = b_try
                if self.use_trajectory_scaffold:
                    bridge_guidance = (
                        f"=== SELF-SCAFFOLDED CLIFF BRIDGE (Attempt {b_try}) ===\n"
                        f"You ALREADY SOLVED the nearly identical task with clauses {passing_P or 'BASE-ONLY'}.\n"
                        f"Your verified passing solution on {passing_P or 'BASE-ONLY'}:\n"
                        f"{trace_pos.compact_summary(2400)}\n\n"
                        f"Adding ONLY ONE new clause [{cliff_clause_id}] (\"{cliff_text}\") caused your attempt on {target_cliff_ids} to fail:\n"
                        f"{trace_neg_cliff.compact_summary(2000)}\n"
                        f"Exact Verifier Feedback: {trace_neg_cliff.feedback}\n"
                        f"Divergence Note: {div_summary}\n\n"
                        f"Carefully repair ONLY the exact discrepancy caused by [{cliff_clause_id}] while keeping EVERY verified calculation/constraint in {passing_P or 'BASE-ONLY'} intact."
                    )
                else:
                    bridge_guidance = (
                        f"=== LOCALIZED CLIFF NOTICE (NO TRAJECTORY SCAFFOLD, Attempt {b_try}) ===\n"
                        f"Clause [{cliff_clause_id}] (\"{cliff_text}\") caused failure when combined with {passing_P or 'BASE-ONLY'}:\n"
                        f"  Verifier Feedback: {trace_neg_cliff.feedback}\n"
                        f"Solve the task satisfying {target_cliff_ids} from scratch."
                    )
                cand_trace = _run_subset(
                    target_cliff_ids,
                    extra_skills=active_task_skills,
                    guidance=bridge_guidance,
                    salt=f"bridge_{cliff_counter}_{b_try}",
                )
                trace_bridged = cand_trace
                _emit(
                    "bridge_attempt",
                    cliff_index=cliff_counter,
                    attempt=b_try,
                    cliff_clause_id=cliff_clause_id,
                    passed=cand_trace.passed,
                )
                if cand_trace.passed:
                    bridged = True
                    break
                trace_neg_cliff = cand_trace

            distilled_skill: Optional[CliffSkill] = None
            if bridged:
                already_covered = self.enable_non_regression_gate and any(
                    s.cliff_clause_id == cliff_clause_id
                    for s in (list(skill_bank.skills) + active_task_skills)
                )
                sk: Optional[CliffSkill] = None
                if not already_covered:
                    sk, sk_summary = self._compile_cliff_skill(
                        task=task,
                        cliff_clause_id=cliff_clause_id,
                        cliff_text=cliff_text,
                        passing_P=passing_P,
                        trace_pos=trace_pos,
                        trace_neg=initial_neg_cliff,
                        trace_bridged=trace_bridged,
                        skill_seq=len(skill_bank.skills) + len(new_skills) + 1,
                    )
                    _account_resp(sk_summary.in_tokens, sk_summary.out_tokens, sk_summary.latency_s, sk_summary.calls)

                if sk is not None:
                    if not self.enable_non_regression_gate:
                        keep_skill = True
                    elif rollouts + 1 <= self.max_rollout_budget:
                        # Level 1a (Frontier Gate): verify distilled skill `sk` alone (without bridge_guidance)
                        # satisfies P U {f*} without regressing any clause in P.
                        recheck_frontier = _run_subset(
                            target_cliff_ids,
                            extra_skills=active_task_skills + [sk],
                            salt=f"gate_frontier_{sk.skill_id}",
                        )
                        keep_skill = recheck_frontier.passed
                    else:
                        keep_skill = False
                    sk.verified_non_regression = keep_skill
                    if keep_skill:
                        active_task_skills.append(sk)
                        new_skills.append(sk)
                    distilled_skill = sk

            cliffs_found.append(
                CliffRecord(
                    cliff_index=cliff_counter,
                    passing_base=list(passing_P),
                    cliff_clause_id=cliff_clause_id,
                    cliff_clause_text=cliff_text,
                    probes=probes,
                    divergence_step=div_step,
                    divergence_summary=div_summary,
                    bridged=bridged,
                    bridge_attempts=bridge_tries,
                    gold_cliff_genuine=gold_cliff_genuine,
                    distilled_skill=distilled_skill,
                    trace_pos_summary=trace_pos.compact_summary(1800),
                    trace_neg_summary=initial_neg_cliff.compact_summary(1800),
                    trace_bridged_summary=trace_bridged.compact_summary(1800),
                )
            )

            if not bridged:
                break

            # Advance past conquered cliff!
            passing_P = list(target_cliff_ids)
            trace_pos = trace_bridged
            done_set = set(passing_P)
            remaining_R = [c for c in all_clause_ids if c not in done_set]
            if not remaining_R:
                full_trace = trace_bridged
                break

            if rollouts >= self.max_rollout_budget:
                break

            # Re-attempt full task T(F) with newly acquired skills + higher scaffold trace_pos!
            climb_guidance = (
                f"Reference verified solution for clauses {passing_P}:\n"
                f"{trace_pos.compact_summary(2400)}\n"
                f"Extend this verified solution to also satisfy remaining clauses {remaining_R}."
            )
            full_try = _run_subset(
                all_clause_ids,
                extra_skills=active_task_skills,
                guidance=climb_guidance,
                salt=f"full_after_cliff_{cliff_counter}",
            )
            full_trace = full_try
            if full_try.passed:
                break
            trace_fail_PR = full_try

        # Two-Level Non-Regression Gate before permanent SkillBank admission:
        # Level 1b (Full-Spec Gate): candidate skills are eligible only if the full specification T(F) passed.
        # Level 2 (Cross-Task Anchor Gate): candidate skills must not regress prior 1-shot passing anchors within budget B.
        if not self.enable_non_regression_gate:
            for sk in new_skills:
                skill_bank.add(sk)
        else:
            skill_bank.record_task_outcome(prior_retrieved, full_trace.passed)
            if not full_trace.passed:
                for sk in new_skills:
                    sk.verified_non_regression = False
                new_skills = []
            elif new_skills:
                admitted_skills: List[CliffSkill] = []
                for sk in new_skills:
                    keep_anc = True
                    if anchor_specs:
                        avail_anc = self.max_rollout_budget - rollouts
                        if avail_anc <= 0:
                            keep_anc = False
                        else:
                            for t_anc, anc_cids, anc_code in anchor_specs[-avail_anc:]:
                                anc_lookup = None
                                if self.verifier_mode == "cold_start" and anc_code.strip():
                                    c_l, c_m, _, _ = ColdStartFactorizer.factorize(self.llm, self.model, t_anc, anc_code)
                                    anc_lookup = {cid: (txt, c_m[cid]) for cid, txt in c_l if cid in c_m}
                                    if "BASE" in c_m:
                                        anc_lookup["BASE"] = ("Baseline core workflow", c_m["BASE"])
                                base_ret = skill_bank.retrieve(t_anc, anc_cids)
                                cand_skills = list(base_ret) + [ x for x in (admitted_skills + [sk]) if x not in base_ret ]
                                anc_tr = self.adapter.run_agent(
                                    llm=self.llm,
                                    model=self.model,
                                    task=t_anc,
                                    active_clause_ids=anc_cids,
                                    skills=cand_skills,
                                    salt=f"anchor_gate_{sk.skill_id}_{t_anc.task_id}",
                                    clause_lookup=anc_lookup,
                                )
                                _account_trace(anc_tr)
                                if not anc_tr.passed:
                                    keep_anc = False
                                    break
                    sk.verified_non_regression = keep_anc
                    sk.anchor_checked = bool(anchor_specs) and keep_anc
                    if keep_anc:
                        skill_bank.add(sk)
                        admitted_skills.append(sk)
                new_skills = admitted_skills

        return EvolutionResult(
            task_id=task.task_id,
            domain=task.domain,
            method=f"cliffrsi_{self.verifier_mode}_{self.finder_mode}",
            model=self.model,
            initial_gold_passed=initial_gold_passed,
            final_gold_passed=full_trace.gold_passed,
            final_self_passed=full_trace.passed,
            total_rollouts=rollouts,
            total_llm_calls=llm_calls,
            total_input_tokens=in_tok,
            total_output_tokens=out_tok,
            total_latency_s=latency,
            cliffs_found=cliffs_found,
            skills_compiled=new_skills,
            final_trace=full_trace,
            synthesized_checker_code=synth_code,
            initial_self_passed=initial_self_passed,
            base_passed=True,
        )

    def _compile_cliff_skill(
        self,
        task: TaskSpec,
        cliff_clause_id: str,
        cliff_text: str,
        passing_P: List[str],
        trace_pos: RunTrace,
        trace_neg: RunTrace,
        trace_bridged: RunTrace,
        skill_seq: int,
    ) -> Tuple[Optional[CliffSkill], LLMResponseSummary]:
        sys_p = (
            "Distill a concise, generalizable Contrastive Cliff Skill from a minimal Pass->Fail->Bridged pair. "
            "Do NOT mention task-specific IDs, names, or literal numbers; extract the structural rule pattern so it transfers to unseen tasks. Return ONLY JSON."
        )
        usr_p = f"""Domain: {task.domain}
Newly Added Clause that Triggered Failure: [{cliff_clause_id}] {cliff_text}
Prior Passing Clauses: {passing_P}

Prior Passing Solution on {passing_P or 'BASE-ONLY'}:
{trace_pos.compact_summary(1800)}

Failing Attempt on {passing_P + [cliff_clause_id]}:
{trace_neg.compact_summary(1800)}
Failing Verifier Feedback:
{trace_neg.feedback}

Verified Bridged Solution on {passing_P + [cliff_clause_id]}:
{trace_bridged.compact_summary(1800)}

Return JSON:
{{
  "trigger": "<short condition describing when this clause/interaction pattern appears, <=18 words>",
  "pitfall": "<exact calculation/ordering/code mistake made when this clause was added, <=28 words>",
  "remedy": "<exact mathematical formula, ordering rule, or code pattern that fixed it without breaking prior clauses, <=42 words>",
  "keywords": ["<domain_concept_1>", "<domain_concept_2>", "<domain_concept_3>", "<domain_concept_4>"]
}}"""
        resp = self.llm.complete(
            model=self.model,
            system=sys_p,
            messages=[{"role": "user", "content": usr_p}],
            temperature=0.0,
            max_tokens=2048,
        )
        summary = LLMResponseSummary(1, resp.input_tokens, resp.output_tokens, resp.latency_s)
        try:
            obj = extract_json_object(resp.text)
            sk = CliffSkill(
                skill_id=f"S{skill_seq:02d}",
                domain=task.domain,
                source_task_id=task.task_id,
                cliff_clause_id=cliff_clause_id,
                trigger=str(obj.get("trigger", "")).strip(),
                pitfall=str(obj.get("pitfall", "")).strip(),
                remedy=str(obj.get("remedy", "")).strip(),
                keywords=[str(k).strip() for k in obj.get("keywords", []) if str(k).strip()],
                verified_non_regression=True,
            )
            if sk.trigger and sk.remedy:
                return sk, summary
        except Exception:
            pass
        return None, summary
