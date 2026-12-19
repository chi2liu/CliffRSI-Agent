"""Matched-budget baselines: Zero-Shot, Iterative Execution Retry, Reflexion+ExpeL, and LADDER-style Open Decomposition."""

from __future__ import annotations

from typing import List, Sequence

from cliffrsi.core import (
    CliffSkill,
    DomainAdapter,
    EvolutionResult,
    LLMResponseSummary,
    RunTrace,
    SkillBank,
    TaskSpec,
)
from cliffrsi.llm import LLMClient, extract_json_object


def evaluate_zero_shot(
    llm: LLMClient,
    adapter: DomainAdapter,
    model: str,
    task: TaskSpec,
    skills: Sequence[CliffSkill] = (),
    method_name: str = "zero_shot",
) -> EvolutionResult:
    all_ids = [c.clause_id for c in task.clauses]
    tr = adapter.run_agent(
        llm=llm,
        model=model,
        task=task,
        active_clause_ids=all_ids,
        skills=skills,
    )
    return EvolutionResult(
        task_id=task.task_id,
        domain=task.domain,
        method=method_name,
        model=model,
        initial_gold_passed=tr.gold_passed,
        final_gold_passed=tr.gold_passed,
        final_self_passed=tr.passed,
        total_rollouts=1,
        total_llm_calls=tr.llm_calls,
        total_input_tokens=tr.input_tokens,
        total_output_tokens=tr.output_tokens,
        total_latency_s=tr.latency_s,
        cliffs_found=[],
        skills_compiled=[],
        final_trace=tr,
    )


def run_exec_retry(
    llm: LLMClient,
    adapter: DomainAdapter,
    model: str,
    task: TaskSpec,
    max_rollout_budget: int = 10,
) -> EvolutionResult:
    all_ids = [c.clause_id for c in task.clauses]
    rollouts = 0
    calls = 0
    in_tok = 0
    out_tok = 0
    lat = 0.0

    tr = adapter.run_agent(llm, model, task, all_ids)
    rollouts += 1
    calls += tr.llm_calls
    in_tok += tr.input_tokens
    out_tok += tr.output_tokens
    lat += tr.latency_s
    init_pass = tr.gold_passed

    while (not tr.passed) and rollouts < max_rollout_budget:
        guidance = (
            f"Previous full-task attempt failed.\n"
            f"Previous trajectory:\n{tr.compact_summary(900)}\n"
            f"Verifier feedback: {tr.feedback}\n"
            f"Correct ALL failing clauses without breaking passing clauses."
        )
        tr = adapter.run_agent(
            llm,
            model,
            task,
            all_ids,
            extra_guidance=guidance,
            salt=f"retry_{rollouts}",
        )
        rollouts += 1
        calls += tr.llm_calls
        in_tok += tr.input_tokens
        out_tok += tr.output_tokens
        lat += tr.latency_s

    return EvolutionResult(
        task_id=task.task_id,
        domain=task.domain,
        method="exec_retry",
        model=model,
        initial_gold_passed=init_pass,
        final_gold_passed=tr.gold_passed,
        final_self_passed=tr.passed,
        total_rollouts=rollouts,
        total_llm_calls=calls,
        total_input_tokens=in_tok,
        total_output_tokens=out_tok,
        total_latency_s=lat,
        cliffs_found=[],
        skills_compiled=[],
        final_trace=tr,
    )


def run_reflexion_expel(
    llm: LLMClient,
    adapter: DomainAdapter,
    model: str,
    task: TaskSpec,
    skill_bank: SkillBank,
    max_rollout_budget: int = 10,
    verifier_mode: str = "sandbox",
) -> EvolutionResult:
    """Verbal Reflexion on full-task failure + ExpeL-style cross-task verbal rule bank."""
    all_ids = [c.clause_id for c in task.clauses]
    retrieved = skill_bank.retrieve(task, all_ids)
    rollouts = 0
    calls = 0
    in_tok = 0
    out_tok = 0
    lat = 0.0

    tr = adapter.run_agent(llm, model, task, all_ids, skills=retrieved)
    rollouts += 1
    calls += tr.llm_calls
    in_tok += tr.input_tokens
    out_tok += tr.output_tokens
    lat += tr.latency_s
    init_pass = tr.gold_passed

    reflections: List[str] = []
    first_fail_tr = tr

    while (not tr.passed) and rollouts < max_rollout_budget:
        fb_shown = tr.feedback if verifier_mode == "sandbox" else "Task output failed specification check; inspect all clauses carefully."
        ref_prompt = (
            f"Task:\n{task.render_prompt(all_ids)}\n\n"
            f"Failed Attempt:\n{tr.compact_summary(900)}\n\n"
            f"Feedback: {fb_shown}\n\n"
            f"Write a concise 2-sentence self-reflection diagnosing why the attempt failed and what specific rule to follow next try."
        )
        r_resp = llm.complete(
            model=model,
            system="You are a reflective agent diagnosing full-task execution failures. Keep reasoning ultra-brief.",
            messages=[{"role": "user", "content": ref_prompt}],
            temperature=0.0,
            max_tokens=1500,
            salt=f"refl_{rollouts}",
        )
        calls += 1
        in_tok += r_resp.input_tokens
        out_tok += r_resp.output_tokens
        lat += r_resp.latency_s
        reflections.append(r_resp.text.strip())

        guidance = "Self-Reflections from prior attempts:\n" + "\n".join(
            f"- Trial {idx}: {txt}" for idx, txt in enumerate(reflections[-3:], 1)
        )
        tr = adapter.run_agent(
            llm,
            model,
            task,
            all_ids,
            skills=retrieved,
            extra_guidance=guidance,
            salt=f"refl_try_{rollouts}",
        )
        rollouts += 1
        calls += tr.llm_calls
        in_tok += tr.input_tokens
        out_tok += tr.output_tokens
        lat += tr.latency_s
        if verifier_mode == "cold_start":
            # Without sandbox oracle, Reflexion uses LLM self-judge to decide whether to stop
            judge_p = (
                f"Task:\n{task.render_prompt(all_ids)}\n\nCandidate Output:\n{tr.compact_summary(1000)}\n\n"
                f"Does this strictly satisfy every clause? Reply JSON {{\"pass\": true/false}}."
            )
            j_resp = llm.complete(model, [{"role": "user", "content": judge_p}], temperature=0.0, max_tokens=1500, salt=f"rjudge_{rollouts}")
            calls += 1
            in_tok += j_resp.input_tokens
            out_tok += j_resp.output_tokens
            lat += j_resp.latency_s
            try:
                if bool(extract_json_object(j_resp.text).get("pass", False)):
                    break
            except Exception:
                pass

    new_skills: List[CliffSkill] = []
    if reflections:
        exp_prompt = (
            f"Domain: {task.domain}\nReflections:\n" + "\n".join(reflections[-2:]) + "\n\n"
            "Extract ONE reusable general lesson in JSON: "
            "{\"trigger\": \"...\", \"pitfall\": \"...\", \"remedy\": \"...\", \"keywords\": [\"...\"]}"
        )
        e_resp = llm.complete(model, [{"role": "user", "content": exp_prompt}], temperature=0.0, max_tokens=1500)
        calls += 1
        in_tok += e_resp.input_tokens
        out_tok += e_resp.output_tokens
        lat += e_resp.latency_s
        try:
            obj = extract_json_object(e_resp.text)
            sk = CliffSkill(
                skill_id=f"R{len(skill_bank.skills)+1:02d}",
                domain=task.domain,
                source_task_id=task.task_id,
                cliff_clause_id="FULL",
                trigger=str(obj.get("trigger", "")).strip(),
                pitfall=str(obj.get("pitfall", "")).strip(),
                remedy=str(obj.get("remedy", "")).strip(),
                keywords=[str(k) for k in obj.get("keywords", []) if str(k).strip()],
                verified_non_regression=True,
            )
            if sk.trigger and sk.remedy:
                skill_bank.add(sk)
                new_skills.append(sk)
        except Exception:
            pass

    return EvolutionResult(
        task_id=task.task_id,
        domain=task.domain,
        method=f"reflexion_expel_{verifier_mode}",
        model=model,
        initial_gold_passed=init_pass,
        final_gold_passed=tr.gold_passed,
        final_self_passed=tr.passed,
        total_rollouts=rollouts,
        total_llm_calls=calls,
        total_input_tokens=in_tok,
        total_output_tokens=out_tok,
        total_latency_s=lat,
        cliffs_found=[],
        skills_compiled=new_skills,
        final_trace=tr,
    )


def run_ladder_decomp(
    llm: LLMClient,
    adapter: DomainAdapter,
    model: str,
    task: TaskSpec,
    skill_bank: SkillBank,
    max_rollout_budget: int = 10,
) -> EvolutionResult:
    """LADDER-style open problem decomposition: LLM proposes random/progressive clause subsets without cliff bisection."""
    all_ids = [c.clause_id for c in task.clauses]
    retrieved = skill_bank.retrieve(task, all_ids)
    rollouts = 0
    calls = 0
    in_tok = 0
    out_tok = 0
    lat = 0.0

    tr = adapter.run_agent(llm, model, task, all_ids, skills=retrieved)
    rollouts += 1
    calls += tr.llm_calls
    in_tok += tr.input_tokens
    out_tok += tr.output_tokens
    lat += tr.latency_s
    init_pass = tr.gold_passed

    if tr.passed:
        return EvolutionResult(
            task_id=task.task_id,
            domain=task.domain,
            method="ladder_decomp",
            model=model,
            initial_gold_passed=init_pass,
            final_gold_passed=tr.gold_passed,
            final_self_passed=tr.passed,
            total_rollouts=rollouts,
            total_llm_calls=calls,
            total_input_tokens=in_tok,
            total_output_tokens=out_tok,
            total_latency_s=lat,
            cliffs_found=[],
            skills_compiled=[],
            final_trace=tr,
        )

    # Ask LLM to propose 3 progressively harder sub-tasks (subsets of clauses) to warm up on
    plan_p = (
        f"You failed this complex task:\n{task.render_prompt(all_ids)}\n\n"
        f"Propose 3 progressively harder stepping-stone subsets of clause IDs from {all_ids} to practice before re-attempting the full task.\n"
        f"Return JSON: {{\"subsets\": [[\"C1\", \"C2\"], [\"C1\", \"C2\", \"C4\", \"C5\"], ...]}}"
    )
    p_resp = llm.complete(model, [{"role": "user", "content": plan_p}], temperature=0.0, max_tokens=1500)
    calls += 1
    in_tok += p_resp.input_tokens
    out_tok += p_resp.output_tokens
    lat += p_resp.latency_s

    subsets: List[List[str]] = []
    try:
        raw_subs = extract_json_object(p_resp.text).get("subsets", [])
        valid_set = set(all_ids)
        for s in raw_subs[:3]:
            cleaned = [str(x) for x in s if str(x) in valid_set]
            if cleaned:
                subsets.append(cleaned)
    except Exception:
        pass
    if not subsets:
        subsets = [all_ids[:2], all_ids[:4], all_ids[:6]]

    solved_demos: List[str] = []
    for idx, sub in enumerate(subsets):
        if rollouts >= max_rollout_budget - 1:
            break
        guide = ""
        if solved_demos:
            guide = "Previously solved simpler variants:\n" + "\n---\n".join(solved_demos[-2:])
        sub_tr = adapter.run_agent(llm, model, task, sub, skills=retrieved, extra_guidance=guide, salt=f"ladder_sub_{idx}")
        rollouts += 1
        calls += sub_tr.llm_calls
        in_tok += sub_tr.input_tokens
        out_tok += sub_tr.output_tokens
        lat += sub_tr.latency_s
        if sub_tr.passed:
            solved_demos.append(f"Clauses {sub} PASSED:\n{sub_tr.compact_summary(650)}")

    # Re-attempt full task using solved stepping-stone variants
    while (not tr.passed) and rollouts < max_rollout_budget:
        guide = "Use your verified solutions on simpler variants as stepping stones:\n" + "\n---\n".join(solved_demos[-2:])
        if tr.feedback:
            guide += f"\n\nPrior full-task feedback: {tr.feedback}"
        tr = adapter.run_agent(llm, model, task, all_ids, skills=retrieved, extra_guidance=guide, salt=f"ladder_full_{rollouts}")
        rollouts += 1
        calls += tr.llm_calls
        in_tok += tr.input_tokens
        out_tok += tr.output_tokens
        lat += tr.latency_s

    new_skills: List[CliffSkill] = []
    if tr.passed and solved_demos:
        sk_p = (
            f"Domain: {task.domain}\nTask Clauses:\n{task.render_prompt(all_ids)}\n"
            f"Winning Solution:\n{tr.compact_summary(700)}\n"
            "Extract ONE reusable skill in JSON: {\"trigger\": \"...\", \"pitfall\": \"...\", \"remedy\": \"...\", \"keywords\": [\"...\"]}"
        )
        s_resp = llm.complete(model, [{"role": "user", "content": sk_p}], temperature=0.0, max_tokens=1500)
        calls += 1
        in_tok += s_resp.input_tokens
        out_tok += s_resp.output_tokens
        lat += s_resp.latency_s
        try:
            obj = extract_json_object(s_resp.text)
            sk = CliffSkill(
                skill_id=f"L{len(skill_bank.skills)+1:02d}",
                domain=task.domain,
                source_task_id=task.task_id,
                cliff_clause_id="SUBSET",
                trigger=str(obj.get("trigger", "")).strip(),
                pitfall=str(obj.get("pitfall", "")).strip(),
                remedy=str(obj.get("remedy", "")).strip(),
                keywords=[str(k) for k in obj.get("keywords", []) if str(k).strip()],
                verified_non_regression=True,
            )
            if sk.trigger and sk.remedy:
                skill_bank.add(sk)
                new_skills.append(sk)
        except Exception:
            pass

    return EvolutionResult(
        task_id=task.task_id,
        domain=task.domain,
        method="ladder_decomp",
        model=model,
        initial_gold_passed=init_pass,
        final_gold_passed=tr.gold_passed,
        final_self_passed=tr.passed,
        total_rollouts=rollouts,
        total_llm_calls=calls,
        total_input_tokens=in_tok,
        total_output_tokens=out_tok,
        total_latency_s=lat,
        cliffs_found=[],
        skills_compiled=new_skills,
        final_trace=tr,
    )
