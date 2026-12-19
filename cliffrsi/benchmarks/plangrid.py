"""PlanGrid: Multi-constraint combinatorial resource & temporal scheduling benchmark (8 train + 12 test tasks, 8 clauses each)."""

from __future__ import annotations

import json
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from cliffrsi.core import Clause, CliffSkill, DomainAdapter, RunTrace, TaskSpec
from cliffrsi.llm import LLMClient, extract_json_object


def _parse_schedule(obj: Any, job_ids: Sequence[str]) -> Tuple[Optional[Dict[str, int]], str]:
    if not isinstance(obj, dict):
        return None, "Schedule output must be a JSON object."
    sched_raw = obj.get("schedule", obj)
    if not isinstance(sched_raw, dict):
        return None, "Expected JSON object mapping each job ID to integer start slot."
    out: Dict[str, int] = {}
    for jid in job_ids:
        if jid not in sched_raw:
            return None, f"Missing job `{jid}` in schedule."
        val = sched_raw[jid]
        if isinstance(val, dict) and "start" in val:
            val = val["start"]
        try:
            s = int(val)
        except Exception:
            return None, f"Start slot for `{jid}` must be an integer, got `{val}`."
        out[jid] = s
    return out, "ok"


def check_plangrid_clause(
    cid: str,
    sched: Dict[str, int],
    spec: Dict[str, Any],
    active_clauses: Optional[Sequence[str]] = None,
) -> Tuple[bool, str]:
    jobs = {j["id"]: j for j in spec["jobs"]}
    horizon = int(spec["horizon"])
    c4_on = (active_clauses is None) or ("C4" in active_clauses)

    if cid == "BASE":
        for jid, s in sched.items():
            dur = int(jobs[jid]["dur"])
            if s < 0 or s + dur > horizon:
                return False, f"[BASE] Job {jid} [{s}, {s + dur}) exceeds horizon [0, {horizon})."
        for u, v in spec["precedence"]:
            end_u = sched[u] + int(jobs[u]["dur"])
            if sched[v] < end_u:
                return False, f"[BASE] Precedence violated: {v} starts at {sched[v]} before {u} finishes at {end_u}."
        return True, "ok"

    if cid == "C1":
        cpu_cap = int(spec["cpu_cap"])
        mem_cap = int(spec["mem_cap"])
        for slot in range(horizon):
            cpu_u = 0
            mem_u = 0
            for jid, s in sched.items():
                if s <= slot < s + int(jobs[jid]["dur"]):
                    cpu_u += int(jobs[jid]["cpu"])
                    mem_u += int(jobs[jid]["mem"])
            if cpu_u > cpu_cap:
                return False, f"[C1] Slot {slot} CPU usage {cpu_u} exceeds cpu_cap={cpu_cap}."
            if mem_u > mem_cap:
                return False, f"[C1] Slot {slot} MEM usage {mem_u} exceeds mem_cap={mem_cap}."
        return True, "ok"

    if cid == "C2":
        for jid, forbidden in spec["blackouts"].items():
            s = sched[jid]
            dur = int(jobs[jid]["dur"])
            for slot in range(s, s + dur):
                if slot in forbidden:
                    return False, f"[C2] Job {jid} active during blackout slot {slot} (forbidden={forbidden})."
        return True, "ok"

    if cid == "C3":
        # Anti-affinity WITH 1-slot cooling gap: either end_u + 1 <= start_v OR end_v + 1 <= start_u
        for u, v in spec["cooldown_mutex_pairs"]:
            su, eu = sched[u], sched[u] + int(jobs[u]["dur"])
            sv, ev = sched[v], sched[v] + int(jobs[v]["dur"])
            if not (eu + 1 <= sv or ev + 1 <= su):
                return False, f"[C3] Cooldown mutex violated between {u}[{su},{eu}) and {v}[{sv},{ev}) (need >=1 idle slot gap)."
        return True, "ok"

    if cid == "C4":
        # Family setup changeover: two jobs of DIFFERENT families cannot START in the exact same slot unless zero_setup=True
        for slot in range(horizon):
            starters = [jid for jid, s in sched.items() if s == slot and not jobs[jid].get("zero_setup", False)]
            fams = {jobs[jid]["family"] for jid in starters}
            if len(fams) > 1:
                return False, f"[C4] Setup conflict at slot {slot}: starters {starters} span multiple families {sorted(fams)}."
        return True, "ok"

    if cid == "C5":
        for jid, dl in spec["deadlines"].items():
            fin = sched[jid] + int(jobs[jid]["dur"])
            if fin > int(dl):
                return False, f"[C5] Job {jid} finishes at {fin}, missing hard deadline {dl}."
        return True, "ok"

    if cid == "C6":
        # Rolling 3-slot thermal heat cap across [t, t+1, t+2], including cross-family back-to-back changeover surges (+2 heat)
        heat_cap = int(spec["rolling_3slot_heat_cap"])
        slot_heat = [0] * horizon
        for slot in range(horizon):
            base_h = sum(
                int(jobs[jid]["heat"])
                for jid, s in sched.items()
                if s <= slot < s + int(jobs[jid]["dur"])
            )
            fin_fams = {jobs[jid]["family"] for jid, s in sched.items() if s + int(jobs[jid]["dur"]) == slot}
            surge = 0
            if c4_on and slot > 0 and fin_fams:
                for jid, s in sched.items():
                    if s == slot and (not jobs[jid].get("zero_setup", False)) and any(f != jobs[jid]["family"] for f in fin_fams):
                        surge += 2
            slot_heat[slot] = base_h + surge
        for t in range(horizon - 2):
            win = slot_heat[t] + slot_heat[t + 1] + slot_heat[t + 2]
            if win > heat_cap:
                return False, f"[C6] Rolling 3-slot heat over [{t},{t+1},{t+2}] is {win}, exceeding cap={heat_cap}."
        return True, "ok"

    if cid == "C7":
        # Tandem handoff tightness: u must finish at eu, and v must start in [eu, eu + 1]
        for u, v in spec["tandem_handoffs"]:
            eu = sched[u] + int(jobs[u]["dur"])
            sv = sched[v]
            if sv < eu or sv > eu + 1:
                return False, f"[C7] Tandem handoff {u}->{v} violated: {u} ends at {eu}, {v} starts at {sv} (must be in [{eu}, {eu+1}])."
        return True, "ok"

    if cid == "C8":
        # Peak-tariff energy budget: peak_slots cost 2x, off-peak 1x, including +2 power per cross-family back-to-back start
        peak_set = set(spec["peak_slots"])
        budget = int(spec["energy_budget"])
        total_energy = 0
        for slot in range(horizon):
            mult = 2 if slot in peak_set else 1
            slot_pwr = sum(
                int(jobs[jid]["power"])
                for jid, s in sched.items()
                if s <= slot < s + int(jobs[jid]["dur"])
            )
            fin_fams = {jobs[jid]["family"] for jid, s in sched.items() if s + int(jobs[jid]["dur"]) == slot}
            if c4_on and slot > 0 and fin_fams:
                for jid, s in sched.items():
                    if s == slot and (not jobs[jid].get("zero_setup", False)) and any(f != jobs[jid]["family"] for f in fin_fams):
                        slot_pwr += 2
            total_energy += mult * slot_pwr
        if total_energy > budget:
            return False, f"[C8] Peak-weighted energy {total_energy} exceeds energy_budget={budget} (peak_slots={spec['peak_slots']})."
        return True, "ok"

    return True, "ok"


class PlanGridAdapter(DomainAdapter):
    domain_name = "plangrid"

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
        spec = task.context_data["spec"]
        job_ids = [j["id"] for j in spec["jobs"]]

        if clause_lookup is not None:
            active_bullets = "\n".join(f"  - [{cid}] {clause_lookup[cid][0]}" for cid in active_clause_ids if cid in clause_lookup)
            prompt_body = (
                f"{task.core_prompt.strip()}\n\nActive Policy & Constraint Clauses:\n"
                + (active_bullets if active_bullets else "  (None — enforce ONLY horizon bounds and precedence edges above!)")
            )
        else:
            prompt_body = task.render_prompt(active_clause_ids)

        skill_block = ""
        if skills:
            skill_block = "\n\nLearned Cliff Skills:\n" + "\n".join(s.format_for_prompt() for s in skills)
        guide_block = f"\n\n{extra_guidance.strip()}" if extra_guidance else ""

        sys_prompt = (
            "You are a combinatorial resource scheduler. Write at most 8 brief bullet lines checking the active constraints, "
            "then immediately output the final schedule as a JSON object mapping EVERY job ID to its integer start slot (0-indexed):\n"
            "```json\n{\"schedule\": {\"J1\": 0, \"J2\": 1, ...}}\n```\n"
            "Never enumerate schedules exhaustively in prose; output the JSON block promptly."
        )

        resp = llm.complete(
            model=model,
            system=sys_prompt,
            messages=[{"role": "user", "content": f"{prompt_body}{skill_block}{guide_block}"}],
            temperature=0.0,
            max_tokens=6200,
            salt=salt,
        )

        parsed_obj: Any = None
        parse_err = ""
        try:
            parsed_obj = extract_json_object(resp.text)
        except Exception as exc:
            parse_err = f"JSON parse error: {exc}"

        gold_failed: List[str] = []
        gold_msgs: List[str] = []
        sched, s_msg = _parse_schedule(parsed_obj, job_ids) if parsed_obj is not None else (None, parse_err)
        if sched is None:
            gold_failed = ["BASE"]
            gold_msgs = [f"[BASE] {s_msg}"]
        else:
            ok_b, fb_b = check_plangrid_clause("BASE", sched, spec)
            if not ok_b:
                gold_failed.append("BASE")
                gold_msgs.append(fb_b)
            for cid in active_clause_ids:
                ok_c, fb_c = check_plangrid_clause(cid, sched, spec, active_clause_ids)
                if not ok_c:
                    gold_failed.append(cid)
                    gold_msgs.append(fb_c)

        gold_ok = len(gold_failed) == 0
        gold_fb = "; ".join(gold_msgs) if gold_msgs else "All active PlanGrid clauses satisfied."

        if clause_lookup is not None:
            if parsed_obj is None:
                passed, failed_clauses, feedback = False, ["BASE"], "[BASE] Missing or malformed JSON schedule object."
            else:
                custom_checks = {cid: clause_lookup[cid][1] for cid in active_clause_ids if cid in clause_lookup}
                if "BASE" in clause_lookup:
                    custom_checks["BASE"] = clause_lookup["BASE"][1]
                passed, failed_clauses, feedback = self.evaluate_clauses(parsed_obj, task, active_clause_ids, custom_checks)
        else:
            passed, failed_clauses, feedback = gold_ok, gold_failed, gold_fb

        steps = []
        if sched is not None:
            for jid in job_ids:
                steps.append({"action": f"assign({jid}, slot={sched[jid]})", "observation": f"[{sched[jid]}, {sched[jid] + spec['job_map'][jid]['dur']})"})
        else:
            steps.append({"action": "invalid_schedule", "observation": gold_fb})

        return RunTrace(
            active_clauses=list(active_clause_ids),
            passed=passed,
            gold_passed=gold_ok,
            failed_clauses=failed_clauses,
            gold_failed_clauses=gold_failed,
            feedback=feedback,
            steps=steps,
            final_output=parsed_obj if parsed_obj is not None else {"raw_error": gold_fb},
            raw_response=resp.text,
            llm_calls=1,
            input_tokens=resp.input_tokens,
            output_tokens=resp.output_tokens,
            latency_s=resp.latency_s,
        )


def _generate_planted_plangrid_spec(idx: int, split: str) -> Tuple[Dict[str, Any], Dict[str, int]]:
    """Construct a 7-job x 8-slot scheduling instance around a planted valid schedule."""
    horizon = 8
    n_jobs = 7
    shift_patterns = [
        [0, 0, 2, 3, 4, 5, 6],
        [0, 1, 2, 3, 4, 5, 6],
        [0, 0, 2, 2, 4, 5, 6],
        [1, 0, 2, 3, 4, 5, 6],
        [0, 1, 2, 3, 4, 4, 6],
    ]
    durs_patterns = [
        [2, 1, 2, 1, 2, 1, 2],
        [1, 2, 1, 2, 1, 2, 2],
        [2, 2, 1, 2, 2, 1, 2],
        [1, 2, 2, 1, 2, 2, 1],
        [2, 1, 2, 2, 1, 2, 1],
    ]
    starts = shift_patterns[idx % len(shift_patterns)]
    durs = durs_patterns[(idx // 2) % len(durs_patterns)]
    durs = [min(d, horizon - s) for s, d in zip(starts, durs)]
    gold = {f"J{k+1}": starts[k] for k in range(n_jobs)}

    slot_fam = {slot: ("A" if (slot + idx) % 3 == 0 else ("B" if (slot + idx) % 3 == 1 else "C")) for slot in range(horizon)}
    jobs = []
    for k in range(n_jobs):
        jid = f"J{k+1}"
        s = starts[k]
        d = durs[k]
        fam = slot_fam[s]
        cpu = 2 + ((k + idx) % 3)
        mem = 3 + ((k * 2 + idx) % 4)
        heat = 2 + ((k + idx * 2) % 4)
        pwr = 3 + ((k * 3 + idx) % 4)
        jobs.append({
            "id": jid,
            "dur": d,
            "cpu": cpu,
            "mem": mem,
            "heat": heat,
            "power": pwr,
            "family": fam,
            "zero_setup": (k == n_jobs - 1),
        })
    jmap = {j["id"]: j for j in jobs}

    precedence: List[List[str]] = []
    for u_i in range(n_jobs):
        for v_i in range(u_i + 1, n_jobs):
            u, v = f"J{u_i+1}", f"J{v_i+1}"
            if gold[u] + jmap[u]["dur"] <= gold[v] and len(precedence) < 5 and ((u_i + v_i + idx) % 2 == 0):
                precedence.append([u, v])

    cpu_cap = 1 + max(
        sum(j["cpu"] for j in jobs if gold[j["id"]] <= sl < gold[j["id"]] + j["dur"])
        for sl in range(horizon)
    )
    mem_cap = 1 + max(
        sum(j["mem"] for j in jobs if gold[j["id"]] <= sl < gold[j["id"]] + j["dur"])
        for sl in range(horizon)
    )

    blackouts: Dict[str, List[int]] = {}
    for k in range(n_jobs):
        jid = f"J{k+1}"
        active_s = set(range(gold[jid], gold[jid] + jmap[jid]["dur"]))
        cand_blk = [sl for sl in range(horizon) if sl not in active_s and ((sl + k + idx) % 3 == 0)]
        if cand_blk:
            blackouts[jid] = cand_blk[:2]

    cooldown_pairs: List[List[str]] = []
    for u_i in range(n_jobs):
        for v_i in range(u_i + 1, n_jobs):
            u, v = f"J{u_i+1}", f"J{v_i+1}"
            eu = gold[u] + jmap[u]["dur"]
            ev = gold[v] + jmap[v]["dur"]
            if (eu + 1 <= gold[v] or ev + 1 <= gold[u]) and jmap[u]["family"] != jmap[v]["family"]:
                cooldown_pairs.append([u, v])
            if len(cooldown_pairs) >= 2:
                break
        if len(cooldown_pairs) >= 2:
            break

    deadlines: Dict[str, int] = {}
    for k in [1, 3, 5, 6]:
        jid = f"J{k+1}"
        deadlines[jid] = min(horizon, gold[jid] + jmap[jid]["dur"] + (1 if k % 2 == 1 else 0))

    slot_heat = []
    for sl in range(horizon):
        bh = sum(j["heat"] for j in jobs if gold[j["id"]] <= sl < gold[j["id"]] + j["dur"])
        fin_f = {j["family"] for j in jobs if gold[j["id"]] + j["dur"] == sl}
        sg = sum(2 for j in jobs if sl > 0 and fin_f and gold[j["id"]] == sl and not j["zero_setup"] and any(f != j["family"] for f in fin_f))
        slot_heat.append(bh + sg)
    rolling_heat_cap = max(slot_heat[t] + slot_heat[t + 1] + slot_heat[t + 2] for t in range(horizon - 2))

    tandem_handoffs: List[List[str]] = []
    for u_i in range(n_jobs):
        for v_i in range(n_jobs):
            if u_i == v_i:
                continue
            u, v = f"J{u_i+1}", f"J{v_i+1}"
            eu = gold[u] + jmap[u]["dur"]
            if eu <= gold[v] <= eu + 1 and [u, v] not in precedence:
                tandem_handoffs.append([u, v])
                if len(tandem_handoffs) >= 2:
                    break
        if len(tandem_handoffs) >= 2:
            break

    peak_slots = sorted({(1 + idx) % horizon, (3 + idx) % horizon, (5 + idx) % horizon})
    peak_set = set(peak_slots)
    gold_energy = 0
    for sl in range(horizon):
        mult = 2 if sl in peak_set else 1
        sp = sum(j["power"] for j in jobs if gold[j["id"]] <= sl < gold[j["id"]] + j["dur"])
        fin_f = {j["family"] for j in jobs if gold[j["id"]] + j["dur"] == sl}
        sg = sum(2 for j in jobs if sl > 0 and fin_f and gold[j["id"]] == sl and not j["zero_setup"] and any(f != j["family"] for f in fin_f))
        gold_energy += mult * (sp + sg)

    spec = {
        "horizon": horizon,
        "jobs": jobs,
        "job_map": jmap,
        "precedence": precedence,
        "cpu_cap": cpu_cap,
        "mem_cap": mem_cap,
        "blackouts": blackouts,
        "cooldown_mutex_pairs": cooldown_pairs,
        "deadlines": deadlines,
        "rolling_3slot_heat_cap": rolling_heat_cap,
        "tandem_handoffs": tandem_handoffs,
        "peak_slots": peak_slots,
        "energy_budget": gold_energy,
    }
    return spec, gold


def _make_plangrid_task(idx: int, split: str) -> TaskSpec:
    task_id = f"plan_{split}_{idx:02d}"
    seed_i = idx if split == "train" else idx + 13
    spec, gold_sched = _generate_planted_plangrid_spec(seed_i, split)
    job_ids = [j["id"] for j in spec["jobs"]]

    # Verify planted witness satisfies BASE and C1..C8!
    for cid in ["BASE", "C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8"]:
        ok, msg = check_plangrid_clause(cid, gold_sched, spec)
        assert ok, f"Planted schedule failed {task_id} {cid}: {msg}"

    def _base_chk(out: Any, ctx: Dict[str, Any]) -> Tuple[bool, str]:
        sc, msg = _parse_schedule(out, job_ids)
        if sc is None:
            return False, msg
        return check_plangrid_clause("BASE", sc, ctx["spec"])

    def _mk_chk(cid: str) -> Callable[[Any, Dict[str, Any]], Tuple[bool, str]]:
        def _c(out: Any, ctx: Dict[str, Any]) -> Tuple[bool, str]:
            sc, msg = _parse_schedule(out, job_ids)
            if sc is None:
                return False, msg
            return check_plangrid_clause(cid, sc, ctx["spec"])
        return _c

    jobs_desc = "\n".join(
        f"  - {j['id']}: dur={j['dur']}, cpu={j['cpu']}, mem={j['mem']}, heat={j['heat']}, power={j['power']}, "
        f"family='{j['family']}', zero_setup={j['zero_setup']}"
        for j in spec["jobs"]
    )
    prec_str = ", ".join(f"{u}->{v}" for u, v in spec["precedence"])
    blk_str = ", ".join(f"{k}: forbidden {v}" for k, v in spec["blackouts"].items())
    mut_str = ", ".join(f"({u}, {v})" for u, v in spec["cooldown_mutex_pairs"])
    dl_str = ", ".join(f"{k}<={v}" for k, v in spec["deadlines"].items())
    tan_str = ", ".join(f"{u}=>{v}" for u, v in spec["tandem_handoffs"])

    core_prompt = (
        f"Schedule all 7 cluster jobs (`J1`..`J7`) across integer time slots `0`..`{spec['horizon'] - 1}` "
        f"(a job starting at `s` with `dur=d` occupies slots `s, ..., s+d-1`, requiring `0 <= s` and `s + d <= {spec['horizon']}`).\n"
        f"Job Specifications:\n{jobs_desc}\n"
        f"Base Precedence DAG (`start[v] >= start[u] + dur[u]`): {prec_str}."
    )

    clauses = [
        Clause("C1", "dual_resource_cap", "Concurrent CPU & Memory Ceiling", f"In every slot `0..{spec['horizon'] - 1}`, concurrent active jobs cannot exceed `cpu_cap = {spec['cpu_cap']}` total CPU or `mem_cap = {spec['mem_cap']}` total MEM.", _mk_chk("C1")),
        Clause("C2", "node_blackouts", "Maintenance Blackout Slots", f"No job may occupy any of its forbidden maintenance slots: {blk_str}.", _mk_chk("C2")),
        Clause("C3", "cooldown_mutex", "Anti-Affinity with Cooling Gap", f"Pairs {mut_str} cannot overlap AND must have at least 1 full idle cooling slot between one finishing and the other starting (`end[a] + 1 <= start[b]`).", _mk_chk("C3")),
        Clause("C4", "family_changeover", "Family Setup Changeover & Handoff Surge", "Non-`zero_setup` jobs of different `family` groups cannot start in the exact same slot; moreover, starting a non-`zero_setup` job at slot `t > 0` immediately as a job of a different `family` finishes (`end == t`) incurs a `+2` changeover heat & power surge in slot `t`.", _mk_chk("C4")),
        Clause("C5", "hard_deadlines", "Hard Completion Deadlines", f"Jobs must finish on or before their completion deadlines (`start + dur <= deadline`): {dl_str}.", _mk_chk("C5")),
        Clause("C6", "rolling_thermal_cap", "Rolling 3-Slot Thermal Window Cap", f"Over EVERY 3 consecutive slots `[t, t+1, t+2]`, total active `heat` summed across those 3 slots must not exceed `{spec['rolling_3slot_heat_cap']}`.", _mk_chk("C6")),
        Clause("C7", "tandem_handoff", "Bounded Tandem Pipeline Handoff", f"For each tandem stage pair {tan_str}, the downstream job must start after the upstream finishes with AT MOST 1 slot of waiting gap (`end[u] <= start[v] <= end[u] + 1`).", _mk_chk("C7")),
        Clause("C8", "peak_tariff_budget", "Peak-Tariff Energy Budget", f"Slots `{spec['peak_slots']}` carry a `2x` peak tariff multiplier (`1x` on other slots); total tariff-weighted power summed over all active job-slots cannot exceed `{spec['energy_budget']}`.", _mk_chk("C8")),
    ]

    return TaskSpec(
        task_id=task_id,
        domain="plangrid",
        split=split,
        title=f"PlanGrid 7-Job Cluster Schedule #{idx:02d}",
        core_prompt=core_prompt,
        clauses=clauses,
        context_data={"spec": spec, "_witness": gold_sched, "_base_check": _base_chk},
        interaction_pairs=[("C1", "C5"), ("C3", "C7"), ("C4", "C6"), ("C4", "C8")],
    )


def build_plangrid_tasks() -> Tuple[List[TaskSpec], List[TaskSpec]]:
    train_tasks = [_make_plangrid_task(i + 1, "train") for i in range(8)]
    test_tasks = [_make_plangrid_task(i + 1, "test") for i in range(12)]
    return train_tasks, test_tasks
