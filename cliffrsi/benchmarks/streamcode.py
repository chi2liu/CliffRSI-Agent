"""StreamCode: Executable Python stateful event-stream synthesis benchmark (8 train + 12 test tasks, 8 clauses each)."""

from __future__ import annotations

import copy
import json
import subprocess
import sys
import tempfile
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from cliffrsi.core import Clause, CliffSkill, DomainAdapter, RunTrace, TaskSpec
from cliffrsi.llm import LLMClient, extract_python_code


def ref_process_stream(events: List[Dict[str, Any]], cfg: Dict[str, Any], active_clauses: Sequence[str]) -> Dict[str, Any]:
    """Parameterized ground-truth reference engine for any subset of active StreamCode clauses."""
    act = set(active_clauses)
    work_events = copy.deepcopy(events)

    # C1: Deterministic out-of-order sorting by (ts, seq)
    if "C1" in act:
        work_events.sort(key=lambda e: (int(e["ts"]), int(e.get("seq", 0))))

    seen_payloads: Dict[str, Tuple[str, str, int]] = {}
    watermark: Optional[int] = None
    quarantined: set[str] = set(cfg.get("quarantined_accounts", [])) if "C8" in act else set()
    frozen: set[str] = set()
    reject_streak: Dict[str, int] = {}

    # Track accepted charges by event_id -> {"account": acct, "ts": ts, "rem_units": units}
    accepted_ledger: Dict[str, Dict[str, Any]] = {}

    accepted_units = 0
    rejected_units = 0
    duplicates_ignored = 0
    tamper_conflicts = 0
    late_dropped = 0
    reversed_units = 0
    quarantine_dropped = 0
    quarantine_clawed_back = 0

    vip_set = set(cfg.get("vip_accounts", []))
    q_win = int(cfg["quota_window"])
    rollback_span = int(cfg["rollback_span"])

    def _active_window_usage(cur_ts: int, target_acct: Optional[str] = None) -> int:
        total = 0
        for rec in accepted_ledger.values():
            if rec["rem_units"] > 0 and rec["ts"] >= cur_ts - q_win:
                if target_acct is None or rec["account"] == target_acct:
                    total += rec["rem_units"]
        return total

    def _quarantine_account(acct: str, cur_ts: int) -> None:
        nonlocal accepted_units, quarantine_clawed_back
        quarantined.add(acct)
        for rec in accepted_ledger.values():
            if rec["account"] == acct and rec["rem_units"] > 0 and (cur_ts - rollback_span) <= rec["ts"] <= cur_ts:
                claw = rec["rem_units"]
                rec["rem_units"] = 0
                accepted_units -= claw
                quarantine_clawed_back += claw

    for ev in work_events:
        eid = str(ev["event_id"])
        acct = str(ev["account"])
        ts = int(ev["ts"])
        kind = str(ev.get("kind", "CHARGE"))
        units = int(ev.get("units", 0))

        # C8: Drop events from already-quarantined accounts immediately (without advancing watermark)
        if "C8" in act and acct in quarantined:
            quarantine_dropped += 1
            continue

        # C8: Explicit QUARANTINE_ALERT event quarantines account & claws back recent unreversed window charges
        if "C8" in act and kind == "QUARANTINE_ALERT":
            _quarantine_account(acct, ts)
            quarantine_dropped += 1
            continue

        # C2: Idempotency vs. Payload-Tamper Conflict
        if "C2" in act:
            sig = (acct, kind, units)
            if eid in seen_payloads:
                if seen_payloads[eid] == sig:
                    duplicates_ignored += 1
                    continue
                else:
                    tamper_conflicts += 1
                    if "C8" in act:
                        _quarantine_account(acct, ts)
                    continue
            seen_payloads[eid] = sig

        # C3: Valid-traffic watermark lateness filter
        if "C3" in act:
            if watermark is not None and ts < watermark - int(cfg["lateness_window"]):
                late_dropped += 1
                continue
            watermark = ts if watermark is None else max(watermark, ts)

        # C5: Window-aware partial reversals
        if kind == "REVERSAL":
            if "C5" in act:
                tid = str(ev.get("target_id", ""))
                rec = accepted_ledger.get(tid)
                if rec is not None and rec["rem_units"] > 0 and units > 0:
                    if not ("C8" in act and rec["account"] in quarantined):
                        refund = min(units, rec["rem_units"])
                        rec["rem_units"] -= refund
                        accepted_units -= refund
                        reversed_units += refund
            continue

        if kind != "CHARGE":
            continue

        if units <= 0:
            continue

        # C7: Frozen account check (consecutive rejection circuit breaker)
        if "C7" in act and acct in frozen:
            rejected_units += units
            continue

        # C4 & C6: Sliding-window tenant quota + global active window cap + VIP burst allowance
        is_vip = ("C6" in act) and (acct in vip_set)
        allow = True
        if "C4" in act:
            acct_cap = int(cfg["per_account_window_cap"]) + (int(cfg["vip_burst_bonus"]) if is_vip else 0)
            glob_cap = int(cfg["global_window_cap"]) + (int(cfg["vip_global_reserve"]) if is_vip else 0)
            if _active_window_usage(ts, acct) + units > acct_cap:
                allow = False
            elif _active_window_usage(ts, None) + units > glob_cap:
                allow = False

        if not allow:
            rejected_units += units
            if "C7" in act:
                reject_streak[acct] = reject_streak.get(acct, 0) + 1
                if reject_streak[acct] >= int(cfg["max_reject_streak"]):
                    frozen.add(acct)
            continue

        # Accept charge!
        accepted_units += units
        accepted_ledger[eid] = {"account": acct, "ts": ts, "rem_units": units}
        if "C7" in act:
            reject_streak[acct] = 0

    # Compute net settled units per non-quarantined account & C6 tiered fees
    acct_net: Dict[str, int] = {}
    for rec in accepted_ledger.values():
        if rec["rem_units"] > 0:
            if not ("C8" in act and rec["account"] in quarantined):
                acct_net[rec["account"]] = acct_net.get(rec["account"], 0) + rec["rem_units"]

    total_fee_cents = 0
    if "C6" in act:
        min_std_fee = int(cfg["min_std_fee_cents"])
        for ac, net_u in acct_net.items():
            if ac in vip_set:
                total_fee_cents += (net_u * int(cfg["vip_fee_bps"])) // 10000
            else:
                total_fee_cents += max(min_std_fee, (net_u * int(cfg["std_fee_bps"])) // 10000)

    return {
        "accepted_units": accepted_units,
        "rejected_units": rejected_units,
        "duplicates_ignored": duplicates_ignored,
        "tamper_conflicts": tamper_conflicts,
        "late_dropped": late_dropped,
        "reversed_units": reversed_units,
        "quarantine_dropped": quarantine_dropped,
        "quarantine_clawed_back": quarantine_clawed_back,
        "total_fee_cents": total_fee_cents,
        "frozen_accounts": sorted(frozen),
    }


def _build_clause_test_streams(cfg: Dict[str, Any]) -> Dict[str, List[Dict[str, Any]]]:
    """Targeted diagnostic event suites exercising individual clauses & multi-clause interactions."""
    vip_a = cfg["vip_accounts"][0]
    quar_a = cfg["quarantined_accounts"][0]
    cap_a = int(cfg["per_account_window_cap"])
    lw = int(cfg["lateness_window"])
    qw = int(cfg["quota_window"])
    rs = int(cfg["rollback_span"])

    return {
        "BASE": [
            {"event_id": "b1", "account": "acct_1", "ts": 10, "seq": 1, "kind": "CHARGE", "units": 30},
            {"event_id": "b2", "account": "acct_2", "ts": 12, "seq": 2, "kind": "CHARGE", "units": 20},
            {"event_id": "b3", "account": "acct_1", "ts": 15, "seq": 3, "kind": "CHARGE", "units": 0},
        ],
        "C1": [
            {"event_id": "s2", "account": "acct_1", "ts": 20, "seq": 2, "kind": "CHARGE", "units": cap_a - 5},
            {"event_id": "s1", "account": "acct_1", "ts": 10, "seq": 1, "kind": "CHARGE", "units": 15},
            {"event_id": "s3", "account": "acct_1", "ts": 10, "seq": 0, "kind": "CHARGE", "units": 10},
        ],
        "C2": [
            {"event_id": "d1", "account": "acct_1", "ts": 10, "seq": 1, "kind": "CHARGE", "units": 25},
            {"event_id": "d1", "account": "acct_1", "ts": 12, "seq": 2, "kind": "CHARGE", "units": 25},  # benign dup
            {"event_id": "d2", "account": "acct_2", "ts": 14, "seq": 3, "kind": "CHARGE", "units": 20},
            {"event_id": "d2", "account": "acct_2", "ts": 16, "seq": 4, "kind": "CHARGE", "units": 99},  # payload tamper!
            {"event_id": "d3", "account": "acct_2", "ts": 18, "seq": 5, "kind": "CHARGE", "units": 10},
        ],
        "C3": [
            {"event_id": "w1", "account": "acct_1", "ts": 50, "seq": 1, "kind": "CHARGE", "units": 20},
            {"event_id": "w1", "account": "acct_1", "ts": 90, "seq": 2, "kind": "CHARGE", "units": 20},  # dup must NOT advance watermark to 90!
            {"event_id": "w2", "account": "acct_2", "ts": 50 - lw, "seq": 3, "kind": "CHARGE", "units": 15},  # on boundary -> valid if W==50, dropped if W became 90!
            {"event_id": "w3", "account": "acct_2", "ts": 50 - lw - 1, "seq": 4, "kind": "CHARGE", "units": 12},  # late!
        ],
        "C4": [
            {"event_id": "q1", "account": "acct_1", "ts": 10, "seq": 1, "kind": "CHARGE", "units": cap_a - 10},
            {"event_id": "q2", "account": "acct_1", "ts": 12, "seq": 2, "kind": "CHARGE", "units": 20},  # exceeds window cap!
            {"event_id": "q3", "account": "acct_1", "ts": 10 + qw + 1, "seq": 3, "kind": "CHARGE", "units": 20},  # outside window -> accepted!
        ],
        "C5": [
            {"event_id": "r1", "account": "acct_1", "ts": 10, "seq": 1, "kind": "CHARGE", "units": cap_a},
            {"event_id": "r2", "account": "acct_1", "ts": 12, "seq": 2, "kind": "REVERSAL", "target_id": "r1", "units": 25},
            {"event_id": "r3", "account": "acct_1", "ts": 13, "seq": 3, "kind": "REVERSAL", "target_id": "r1", "units": cap_a},  # capped at remaining
            {"event_id": "r4", "account": "acct_1", "ts": 14, "seq": 4, "kind": "CHARGE", "units": 20},  # fits because r2+r3 freed window quota!
        ],
        "C6": [
            {"event_id": "v1", "account": vip_a, "ts": 10, "seq": 1, "kind": "CHARGE", "units": cap_a + int(cfg["vip_burst_bonus"]) - 5},
            {"event_id": "v2", "account": "acct_std", "ts": 12, "seq": 2, "kind": "CHARGE", "units": 30},
        ],
        "C7": [
            {"event_id": "f1", "account": "acct_bad", "ts": 10, "seq": 1, "kind": "CHARGE", "units": cap_a + 10},  # rej 1
            {"event_id": "f2", "account": "acct_bad", "ts": 11, "seq": 2, "kind": "CHARGE", "units": 10},  # accepted -> resets streak to 0!
            {"event_id": "f3", "account": "acct_bad", "ts": 12, "seq": 3, "kind": "CHARGE", "units": cap_a + 10},  # rej 1
            {"event_id": "f4", "account": "acct_bad", "ts": 13, "seq": 4, "kind": "CHARGE", "units": cap_a + 10},  # rej 2 -> frozen if max_reject_streak==2
            {"event_id": "f5", "account": "acct_bad", "ts": 14, "seq": 5, "kind": "CHARGE", "units": cap_a + 10},  # rej 3 -> frozen if max_reject_streak==3
            {"event_id": "f6", "account": "acct_bad", "ts": 10 + qw + 20, "seq": 6, "kind": "CHARGE", "units": 5},  # still rejected because frozen!
        ],
        "C8": [
            {"event_id": "x0", "account": quar_a, "ts": 100, "seq": 1, "kind": "CHARGE", "units": 20},  # initial quarantined -> dropped (must NOT set W=100!)
            {"event_id": "x1", "account": "acct_rogue", "ts": 10, "seq": 2, "kind": "CHARGE", "units": 30},  # outside rollback_span later
            {"event_id": "x2", "account": "acct_rogue", "ts": 10 + rs + 5, "seq": 3, "kind": "CHARGE", "units": 25},  # inside rollback_span!
            {"event_id": "x3", "account": "acct_rogue", "ts": 10 + rs + 8, "seq": 4, "kind": "QUARANTINE_ALERT", "units": 0},  # claws back x2 (25), keeps x1 (30)!
            {"event_id": "x4", "account": "acct_rogue", "ts": 10 + rs + 10, "seq": 5, "kind": "CHARGE", "units": 15},  # dropped
        ],
    }


def _execute_candidate_code(
    code_str: str,
    cfg: Dict[str, Any],
    active_clause_ids: Sequence[str],
) -> Tuple[bool, List[str], str, Dict[str, Any]]:
    suites = _build_clause_test_streams(cfg)
    check_keys = ["BASE"] + list(active_clause_ids)
    expected_map = {k: ref_process_stream(suites[k], cfg, active_clause_ids) for k in check_keys}

    runner_script = f"""
import json, sys, copy

code = {json.dumps(code_str)}
suites = {json.dumps({k: suites[k] for k in check_keys})}
cfg = {json.dumps(cfg)}

ns = {{}}
try:
    exec("from typing import Any, Dict, List, Optional, Sequence, Set, Tuple; import copy, math, collections", ns, ns)
    exec(code, ns, ns)
except Exception as e:
    print(json.dumps({{"compile_error": f"{{type(e).__name__}}: {{e}}"}}))
    sys.exit(0)

fn = ns.get("process_stream")
if not callable(fn):
    print(json.dumps({{"compile_error": "Function `process_stream(events, cfg)` not found."}}))
    sys.exit(0)

results = {{}}
errors = {{}}
for k, evs in suites.items():
    try:
        out = fn(copy.deepcopy(evs), copy.deepcopy(cfg))
        results[k] = out
    except Exception as e:
        errors[k] = f"{{type(e).__name__}}: {{e}}"

print(json.dumps({{"results": results, "errors": errors}}))
"""
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(runner_script)
        tmp_path = tf.name

    try:
        proc = subprocess.run(
            [sys.executable, tmp_path],
            capture_output=True,
            text=True,
            timeout=6.0,
        )
    except subprocess.TimeoutExpired:
        return False, ["BASE"], "[BASE] Execution timed out (>6s).", {"error": "timeout"}
    finally:
        try:
            import os
            os.unlink(tmp_path)
        except Exception:
            pass

    if proc.returncode != 0 or not proc.stdout.strip():
        err_snip = (proc.stderr or "Empty stdout").strip()[:260]
        return False, ["BASE"], f"[BASE] Process error: {err_snip}", {"error": err_snip}

    try:
        payload = json.loads(proc.stdout.strip().splitlines()[-1])
    except Exception as exc:
        return False, ["BASE"], f"[BASE] Invalid runner JSON: {exc}", {"error": str(exc)}

    if "compile_error" in payload:
        return False, ["BASE"], f"[BASE] {payload['compile_error']}", payload

    failed: List[str] = []
    msgs: List[str] = []
    results = payload.get("results", {})
    errors = payload.get("errors", {})

    for k in check_keys:
        if k in errors:
            failed.append(k)
            msgs.append(f"[{k}] Runtime error: {errors[k]}")
            continue
        got = results.get(k)
        exp = expected_map[k]
        if not isinstance(got, dict):
            failed.append(k)
            msgs.append(f"[{k}] Expected dict return, got {type(got).__name__}.")
            continue
        diffs = []
        for field, exp_val in exp.items():
            if got.get(field) != exp_val:
                diffs.append(f"{field}: expected {exp_val!r}, got {got.get(field)!r}")
        if diffs:
            failed.append(k)
            msgs.append(f"[{k}] Suite `{k}` mismatch -> " + ", ".join(diffs[:4]))

    bundle = {
        "code": code_str,
        "suite_results": results,
        "suite_errors": errors,
        "expected_map": expected_map,
    }
    return len(failed) == 0, failed, ("; ".join(msgs) if msgs else "All active StreamCode suites passed."), bundle


class StreamCodeAdapter(DomainAdapter):
    domain_name = "streamcode"

    def run_agent(
        self,
        llm: LLMClient,
        model: str,
        task: TaskSpec,
        active_clause_ids: Sequence[str],
        skills: Sequence[CliffSkill] = (),
        extra_guidance: str = "",
        clause_lookup: Optional[Dict[str, Tuple[str, Callable[[Any, Dict[str, Any]], Tuple[bool, str]]]]] = None,
        salt: str = "",
    ) -> RunTrace:
        cfg = task.context_data["cfg"]
        if clause_lookup is not None:
            active_bullets = "\n".join(f"  - [{cid}] {clause_lookup[cid][0]}" for cid in active_clause_ids if cid in clause_lookup)
            prompt_body = (
                f"{task.core_prompt.strip()}\n\nActive Policy & Constraint Clauses:\n"
                + (active_bullets if active_bullets else "  (None — implement ONLY the baseline `CHARGE` accumulation above!)")
            )
        else:
            prompt_body = task.render_prompt(active_clause_ids)

        skill_block = ""
        if skills:
            skill_block = "\n\nLearned Cliff Skills:\n" + "\n".join(s.format_for_prompt() for s in skills)
        guide_block = f"\n\n{extra_guidance.strip()}" if extra_guidance else ""

        sys_prompt = (
            "You are a Python systems engineer implementing a deterministic streaming ledger function "
            "`def process_stream(events: list[dict], cfg: dict) -> dict:`.\n"
            "Keep any design notes brief (under 250 words), then output ONE complete self-contained ```python ... ``` block "
            "using only the Python standard library. Implement ONLY the baseline spec plus the explicitly listed Active Clauses."
        )

        resp = llm.complete(
            model=model,
            system=sys_prompt,
            messages=[{"role": "user", "content": f"{prompt_body}{skill_block}{guide_block}"}],
            temperature=0.0,
            max_tokens=4200,
            salt=salt,
        )

        code_str = extract_python_code(resp.text)
        gold_ok, gold_failed, gold_fb, bundle = _execute_candidate_code(code_str, cfg, active_clause_ids)

        if clause_lookup is not None:
            custom_checks = {cid: clause_lookup[cid][1] for cid in active_clause_ids if cid in clause_lookup}
            if "BASE" in clause_lookup:
                custom_checks["BASE"] = clause_lookup["BASE"][1]
            passed, failed_clauses, feedback = self.evaluate_clauses(bundle, task, active_clause_ids, custom_checks)
        else:
            passed, failed_clauses, feedback = gold_ok, gold_failed, gold_fb

        code_lines = [ln.strip() for ln in code_str.splitlines() if ln.strip() and not ln.strip().startswith("#")]
        steps = [{"action": f"line_{idx+1}: {ln[:75]}", "observation": "compiled"} for idx, ln in enumerate(code_lines[:18])]
        steps.append({"action": "run_test_suites", "observation": feedback[:180]})

        return RunTrace(
            active_clauses=list(active_clause_ids),
            passed=passed,
            gold_passed=gold_ok,
            failed_clauses=failed_clauses,
            gold_failed_clauses=gold_failed,
            feedback=feedback,
            steps=steps,
            final_output=bundle,
            raw_response=resp.text,
            llm_calls=1,
            input_tokens=resp.input_tokens,
            output_tokens=resp.output_tokens,
            latency_s=resp.latency_s,
        )


def _make_streamcode_task(idx: int, split: str) -> TaskSpec:
    task_id = f"stream_{split}_{idx:02d}"
    seed_i = idx if split == "train" else idx + 10
    cfg = {
        "lateness_window": 10 + (seed_i % 4) * 5,
        "quota_window": 30 + (seed_i % 3) * 10,
        "rollback_span": 20 + (seed_i % 3) * 5,
        "per_account_window_cap": 60 + (seed_i % 4) * 15,
        "global_window_cap": 150 + (seed_i % 4) * 25,
        "vip_burst_bonus": 25 + (seed_i % 3) * 10,
        "vip_global_reserve": 40 + (seed_i % 3) * 15,
        "vip_accounts": [f"vip_{seed_i}_a", f"vip_{seed_i}_b"],
        "quarantined_accounts": [f"quar_{seed_i}_init"],
        "std_fee_bps": 250 + (seed_i % 3) * 25,
        "vip_fee_bps": 100 + (seed_i % 2) * 25,
        "min_std_fee_cents": 2 + (seed_i % 2),
        "max_reject_streak": 2 if (seed_i % 2 == 0) else 3,
    }

    def _base_chk(out: Any, ctx: Dict[str, Any]) -> Tuple[bool, str]:
        if not isinstance(out, dict) or "suite_results" not in out:
            return False, "Missing execution suite_results."
        if "compile_error" in out:
            return False, out["compile_error"]
        b_res = out["suite_results"].get("BASE")
        b_exp = out.get("expected_map", {}).get("BASE")
        if b_res != b_exp:
            return False, f"BASE suite mismatch: got {b_res}, expected {b_exp}"
        return True, "ok"

    def _mk_chk(cid: str) -> Callable[[Any, Dict[str, Any]], Tuple[bool, str]]:
        def _c(out: Any, ctx: Dict[str, Any]) -> Tuple[bool, str]:
            if not isinstance(out, dict) or "suite_results" not in out:
                return False, "Execution failed."
            got = out["suite_results"].get(cid)
            exp = out.get("expected_map", {}).get(cid)
            if got != exp:
                return False, f"Suite {cid} mismatch: got {got}, expected {exp}"
            return True, "ok"
        return _c

    core_prompt = (
        f"Implement `process_stream(events: list[dict], cfg: dict) -> dict` for streaming ledger `{task_id}`.\n"
        f"Each event dict contains `event_id` (str), `account` (str), `ts` (int), `seq` (int, optional default 0), "
        f"`kind` (`'CHARGE'`, `'REVERSAL'`, or `'QUARANTINE_ALERT'`), `units` (int), and optional `target_id` (str).\n"
        f"Configuration `cfg`: `{json.dumps(cfg)}`.\n"
        f"Baseline Behavior (when no extra clauses are active): iterate through `events` in given order, accept every "
        f"`kind == 'CHARGE'` event with `units > 0` into `accepted_units` (ignoring non-positive `units` and other `kind`s), "
        f"and return a dict with exact keys:\n"
        f"`accepted_units`, `rejected_units`, `duplicates_ignored`, `tamper_conflicts`, `late_dropped`, "
        f"`reversed_units`, `quarantine_dropped`, `quarantine_clawed_back`, `total_fee_cents` (all ints, 0 unless triggered), "
        f"and `frozen_accounts` (sorted list of account strings)."
    )

    clauses = [
        Clause("C1", "deterministic_ordering", "Timestamp & Sequence Event Ordering", "Process incoming events ordered by ascending `(ts, seq)` (defaulting missing `seq` to `0`).", _mk_chk("C1")),
        Clause("C2", "idempotency_and_tamper", "Idempotency & Payload-Tamper Detection", "Deduplicate repeated `event_id`s: an identical `(account, kind, units)` repeat is ignored (`duplicates_ignored += 1`), whereas an altered `(account, kind, units)` payload under a previously seen `event_id` is rejected (`tamper_conflicts += 1`).", _mk_chk("C2")),
        Clause("C3", "valid_traffic_watermark", "Valid-Traffic Watermark Lateness Filter", "Track running watermark `W` across valid processed traffic and drop late events with `ts < W - cfg['lateness_window']` (`late_dropped += 1`).", _mk_chk("C3")),
        Clause("C4", "sliding_window_quota", "Sliding-Window Account & Global Quota", "Enforce active sliding-window limits over `[ts - cfg['quota_window'], ts]`: a `CHARGE` exceeding `cfg['per_account_window_cap']` for its account or `cfg['global_window_cap']` globally is rejected (`rejected_units += units`).", _mk_chk("C4")),
        Clause("C5", "window_partial_reversals", "Window-Aware Partial Reversals", "Honor `REVERSAL` events (`target_id`, `units > 0`) against live accepted charges up to remaining unreversed units (`accepted_units -= refund`, `reversed_units += refund`), freeing the corresponding active units from that original charge; unmatched or excess reversals are ignored.", _mk_chk("C5")),
        Clause("C6", "vip_burst_and_fees", "VIP Burst Allowance & Tiered Floor Settlement Fees", "VIP accounts (`cfg['vip_accounts']`) gain `+cfg['vip_burst_bonus']` account window capacity and `+cfg['vip_global_reserve']` global window capacity, and settle end-of-stream fees on net active units at `vip_fee_bps` (no floor) vs. `std_fee_bps` with a per-active-account minimum floor of `cfg['min_std_fee_cents']` for non-VIP accounts.", _mk_chk("C6")),
        Clause("C7", "consecutive_reject_freeze", "Consecutive Rejection Circuit Breaker", "Freeze an account (`frozen_accounts`) once it reaches `cfg['max_reject_streak']` consecutive quota rejections, rejecting all subsequent `CHARGE`s for that account while still permitting reversals.", _mk_chk("C7")),
        Clause("C8", "quarantine_window_clawback", "Account Quarantine & Window Clawback", "Quarantine accounts listed in `cfg['quarantined_accounts']`, emitting `QUARANTINE_ALERT`, or caught tampering: claw back unreversed units of that account's charges within `[ts - cfg['rollback_span'], ts]` (`accepted_units -= claw`, `quarantine_clawed_back += claw`), drop quarantine alerts and all events from quarantined accounts (`quarantine_dropped += 1`), and exclude quarantined accounts from fee settlement.", _mk_chk("C8")),
    ]

    return TaskSpec(
        task_id=task_id,
        domain="streamcode",
        split=split,
        title=f"StreamCode Stateful Ledger #{idx:02d}",
        core_prompt=core_prompt,
        clauses=clauses,
        context_data={"cfg": cfg, "_base_check": _base_chk},
        interaction_pairs=[("C2", "C3"), ("C2", "C8"), ("C4", "C5"), ("C4", "C6"), ("C7", "C8")],
    )


def build_streamcode_tasks() -> Tuple[List[TaskSpec], List[TaskSpec]]:
    train_tasks = [_make_streamcode_task(i + 1, "train") for i in range(8)]
    test_tasks = [_make_streamcode_task(i + 1, "test") for i in range(12)]
    return train_tasks, test_tasks
