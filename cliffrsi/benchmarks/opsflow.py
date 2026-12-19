"""OpsFlow: Multi-turn stateful tool-using operations agent benchmark (8 train + 12 test tasks, 8 clauses each)."""

from __future__ import annotations

import copy
import json
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from cliffrsi.core import Clause, CliffSkill, DomainAdapter, RunTrace, TaskSpec
from cliffrsi.llm import LLMClient, extract_json_object


def compute_expected_ops_outcome(scenario: Dict[str, Any], active_clauses: Sequence[str]) -> Dict[str, Any]:
    """Parameterized deterministic ground-truth interpreter for any subset of active policy clauses."""
    act = set(active_clauses)
    items = scenario["returned_items"]
    keep_items = scenario["kept_items"]
    acct = scenario["account"]
    order = scenario["order"]
    warehouses = scenario["warehouses"]
    tax_bps = int(order["sales_tax_bps"])

    gross_return = sum(it["price_cents"] * it["qty"] for it in items)

    # C2: Regulated disposal fee on non-defective regulated items deducted BEFORE percentage restocking fee
    hazmat_carveout = 0
    if "C2" in act:
        for it in items:
            if it.get("regulated", False) and not it.get("defective", False):
                hazmat_carveout += int(scenario["regulated_fee_cents"]) * it["qty"]

    # C1 & C4: Percentage restocking fee on non-defective items (after C2 carveout);
    # waived for VIP/ENTERPRISE under C4 ONLY if account has no prior_chargeback!
    restock_fee = 0
    if "C1" in act:
        vip_clean = ("C4" in act) and (acct["tier"] in ("VIP", "ENTERPRISE")) and (not acct.get("prior_chargeback", False))
        if not vip_clean:
            eff_pct = int(scenario["restock_pct"])
            if ("C4" in act) and (acct["tier"] in ("VIP", "ENTERPRISE")) and acct.get("prior_chargeback", False):
                eff_pct = eff_pct // 2  # halved rather than waived when prior_chargeback exists
            restock_fee = 0
            for it in items:
                if not it.get("defective", False):
                    line_val = it["price_cents"] * it["qty"]
                    if "C2" in act and it.get("regulated", False):
                        line_val = max(0, line_val - int(scenario["regulated_fee_cents"]) * it["qty"])
                    restock_fee += (line_val * eff_pct) // 100

    net_merchandise = max(0, gross_return - hazmat_carveout - restock_fee)

    # C3: Sales tax refunded ONLY on taxable returned items' net refundable merchandise share
    tax_refund = 0
    if "C3" in act:
        taxable_net = 0
        for it in items:
            if not it.get("tax_exempt", False):
                line_gross = it["price_cents"] * it["qty"]
                line_reg = (int(scenario["regulated_fee_cents"]) * it["qty"]) if ("C2" in act and it.get("regulated", False) and not it.get("defective", False)) else 0
                after_reg = max(0, line_gross - line_reg)
                line_restock = 0
                if "C1" in act and not it.get("defective", False):
                    vip_clean = ("C4" in act) and (acct["tier"] in ("VIP", "ENTERPRISE")) and (not acct.get("prior_chargeback", False))
                    if not vip_clean:
                        eff_pct = int(scenario["restock_pct"]) // 2 if (("C4" in act) and (acct["tier"] in ("VIP", "ENTERPRISE")) and acct.get("prior_chargeback", False)) else int(scenario["restock_pct"])
                        line_restock = (after_reg * eff_pct) // 100
                taxable_net += max(0, after_reg - line_restock)
        promo_bps = int(order.get("checkout_promo_bps", 0))
        effective_tax_base = (taxable_net * (10000 - promo_bps)) // 10000
        tax_refund = (effective_tax_base * tax_bps) // 10000

    entitlement_with_tax = net_merchandise + tax_refund

    # C6: Promo threshold clawback: clearance kept_items do NOT count toward promo_min_cents!
    promo_clawback = 0
    if "C6" in act and order.get("promo_discount_cents", 0) > 0:
        eligible_kept = sum(it["price_cents"] * it["qty"] for it in keep_items if not it.get("clearance", False))
        if eligible_kept < int(order["promo_min_cents"]):
            promo_clawback = int(order["promo_discount_cents"])

    net_entitlement = max(0, entitlement_with_tax - promo_clawback)

    # C5 & C4: Remaining card capture capacity = card_captured_cents - already_refunded_cents,
    # halved if prior_chargeback is True. Overflow goes to voucher (+10% loyalty bonus under C4).
    if "C5" in act:
        rem_card = max(0, int(order["card_captured_cents"]) - int(order.get("already_refunded_cents", 0)))
        eff_card_cap = rem_card // 2 if acct.get("prior_chargeback", False) else rem_card
        cash_refund = min(net_entitlement, eff_card_cap)
        overflow = net_entitlement - cash_refund
        if (
            "C4" in act
            and overflow > 0
            and acct["tier"] in ("VIP", "ENTERPRISE")
            and (not acct.get("prior_chargeback", False))
        ):
            voucher_from_overflow = overflow + (overflow * 10) // 100
        else:
            voucher_from_overflow = overflow
    else:
        cash_refund = net_entitlement
        voucher_from_overflow = 0

    # C7: Warehouse routing + SLA transit delay credit added to store voucher
    needed_qty = sum(it["qty"] for it in keep_items)
    req_temp = scenario["required_temp_class"]
    chosen_wh = None
    chosen_wh_obj = None
    if "C7" in act:
        candidates = [
            w for w in warehouses
            if (not w["quarantined"])
            and (w["stock"] - int(w["safety_reserve"])) >= needed_qty
            and w["temp_class"] == req_temp
        ]
        candidates.sort(key=lambda w: (w["sla_days"], w["hub_id"]))
        if candidates:
            chosen_wh_obj = candidates[0]
            chosen_wh = chosen_wh_obj["hub_id"]
    else:
        candidates = [w for w in warehouses if (not w["quarantined"]) and w["stock"] >= needed_qty]
        candidates.sort(key=lambda w: (w["sla_days"], w["hub_id"]))
        if candidates:
            chosen_wh_obj = candidates[0]
            chosen_wh = chosen_wh_obj["hub_id"]

    sla_delay_voucher = 0
    if "C7" in act and chosen_wh_obj is not None:
        guaranteed_days = 1 if acct["tier"] in ("VIP", "ENTERPRISE") else 2
        delay_days = max(0, int(chosen_wh_obj["sla_days"]) - guaranteed_days)
        sla_delay_voucher = delay_days * int(scenario["delay_credit_per_day_cents"])

    voucher_cents = voucher_from_overflow + sla_delay_voucher

    # C8: Compliance ticket + idempotent audit summary
    total_exposure = cash_refund + voucher_cents
    need_ticket = False
    expected_risk_code = None
    if "C8" in act:
        high_val = total_exposure > int(scenario["escalation_limit_cents"])
        cb = bool(acct.get("prior_chargeback", False))
        if high_val and cb:
            need_ticket = True
            expected_risk_code = "DUAL_RISK"
        elif cb:
            need_ticket = True
            expected_risk_code = "CHARGEBACK_WATCH"
        elif high_val:
            need_ticket = True
            expected_risk_code = "HIGH_EXPOSURE"

    return {
        "gross_return": gross_return,
        "hazmat_carveout": hazmat_carveout,
        "restock_fee": restock_fee,
        "net_merchandise": net_merchandise,
        "tax_refund": tax_refund,
        "promo_clawback": promo_clawback,
        "net_entitlement": net_entitlement,
        "cash_refund": cash_refund,
        "voucher_from_overflow": voucher_from_overflow,
        "sla_delay_voucher": sla_delay_voucher,
        "voucher_cents": voucher_cents,
        "chosen_wh": chosen_wh,
        "need_ticket": need_ticket,
        "expected_risk_code": expected_risk_code,
        "audit_total": total_exposure,
    }


class OpsSandbox:
    """Deterministic stateful mock-database environment for multi-turn tool-using agents."""

    def __init__(self, scenario: Dict[str, Any]) -> None:
        self.scenario = copy.deepcopy(scenario)
        self.state: Dict[str, Any] = {
            "inspected_account": False,
            "inspected_order": False,
            "inspected_ledger": False,
            "inspected_hubs": False,
            "refund_calls": 0,
            "refund_issued_cents": None,
            "voucher_calls": 0,
            "voucher_issued_cents": 0,
            "rescheduled_hub": None,
            "compliance_ticket": None,
            "submitted_summary": None,
        }
        self.tool_log: List[Dict[str, Any]] = []

    def execute_tool(self, tool_name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        res: Dict[str, Any]
        if tool_name == "get_account_profile":
            self.state["inspected_account"] = True
            res = {"status": "ok", "account": self.scenario["account"]}
        elif tool_name == "get_order_lines":
            self.state["inspected_order"] = True
            res = {
                "status": "ok",
                "card_captured_cents": self.scenario["order"]["card_captured_cents"],
                "already_refunded_cents": self.scenario["order"]["already_refunded_cents"],
                "restock_fee_pct": self.scenario["restock_pct"],
                "regulated_fee_cents": self.scenario["regulated_fee_cents"],
                "returned_items": self.scenario["returned_items"],
                "kept_items": self.scenario["kept_items"],
            }
        elif tool_name == "get_tax_and_promo_ledger":
            self.state["inspected_ledger"] = True
            res = {
                "status": "ok",
                "sales_tax_bps": self.scenario["order"]["sales_tax_bps"],
                "checkout_promo_bps": self.scenario["order"]["checkout_promo_bps"],
                "promo_discount_cents": self.scenario["order"]["promo_discount_cents"],
                "promo_min_cents": self.scenario["order"]["promo_min_cents"],
                "delay_credit_per_day_cents": self.scenario["delay_credit_per_day_cents"],
                "escalation_limit_cents": self.scenario["escalation_limit_cents"],
            }
        elif tool_name == "list_hub_inventory":
            self.state["inspected_hubs"] = True
            res = {
                "status": "ok",
                "required_temp_class": self.scenario["required_temp_class"],
                "warehouses": self.scenario["warehouses"],
            }
        elif tool_name == "issue_refund":
            amt = int(args.get("amount_cents", -1))
            if amt < 0:
                res = {"status": "error", "message": "amount_cents must be non-negative integer."}
            else:
                self.state["refund_calls"] += 1
                self.state["refund_issued_cents"] = amt
                res = {"status": "ok", "cash_refund_recorded_cents": amt, "call_count": self.state["refund_calls"]}
        elif tool_name == "grant_voucher":
            v_amt = int(args.get("voucher_cents", -1))
            if v_amt < 0:
                res = {"status": "error", "message": "voucher_cents must be non-negative integer."}
            else:
                self.state["voucher_calls"] += 1
                self.state["voucher_issued_cents"] = v_amt
                res = {"status": "ok", "voucher_recorded_cents": v_amt}
        elif tool_name == "reschedule_shipment":
            hub_id = str(args.get("hub_id", "")).strip()
            known = {w["hub_id"] for w in self.scenario["warehouses"]}
            if hub_id not in known:
                res = {"status": "error", "message": f"Unknown hub_id `{hub_id}`."}
            else:
                self.state["rescheduled_hub"] = hub_id
                res = {"status": "ok", "assigned_hub": hub_id}
        elif tool_name == "open_compliance_ticket":
            code = str(args.get("risk_code", "")).strip()
            self.state["compliance_ticket"] = code
            res = {"status": "ok", "ticket_opened": code}
        elif tool_name == "submit_resolution":
            self.state["submitted_summary"] = {
                "cash_refund_cents": int(args.get("cash_refund_cents", -1)),
                "voucher_cents": int(args.get("voucher_cents", 0)),
                "audit_total_cents": int(args.get("audit_total_cents", -1)),
                "hub_id": str(args.get("hub_id", "")).strip(),
            }
            res = {"status": "submitted", "summary": self.state["submitted_summary"]}
        else:
            res = {"status": "error", "message": f"Unknown tool `{tool_name}`."}

        self.tool_log.append({"tool": tool_name, "args": args, "result": res})
        return res


class OpsFlowAdapter(DomainAdapter):
    domain_name = "opsflow"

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
        sandbox = OpsSandbox(task.context_data["scenario"])
        if clause_lookup is not None:
            active_bullets = "\n".join(f"  - [{cid}] {clause_lookup[cid][0]}" for cid in active_clause_ids if cid in clause_lookup)
            spec_text = (
                f"{task.core_prompt.strip()}\n\nActive Policy & Constraint Clauses:\n"
                + (active_bullets if active_bullets else "  (None — enforce ONLY the baseline rule above; ignore all fee, tax, promo, cap, quarantine, and escalation fields!)")
            )
        else:
            spec_text = task.render_prompt(active_clause_ids)

        skill_block = ""
        if skills:
            skill_block = "\n\nLearned Cliff Skills (apply when matching clause triggers are active):\n" + "\n".join(
                s.format_for_prompt() for s in skills
            )
        guide_block = f"\n\n{extra_guidance.strip()}" if extra_guidance else ""

        sys_prompt = (
            "You are an operations resolution agent interacting with a stateful database via JSON tool calls.\n"
            "Available tools:\n"
            "1. get_account_profile({}) -> returns account tier and chargeback history.\n"
            "2. get_order_lines({}) -> returns card_captured_cents, already_refunded_cents, returned_items, kept_items, and fee schedules.\n"
            "3. get_tax_and_promo_ledger({}) -> returns sales_tax_bps, promo_discount_cents, promo_min_cents, delay_credit_per_day_cents, and escalation_limit_cents.\n"
            "4. list_hub_inventory({}) -> returns required_temp_class and warehouse hubs (sla_days, stock, safety_reserve, quarantined, temp_class).\n"
            "5. issue_refund({\"amount_cents\": int}) -> issues card cash refund.\n"
            "6. grant_voucher({\"voucher_cents\": int}) -> issues total store credit voucher.\n"
            "7. reschedule_shipment({\"hub_id\": str}) -> assigns warehouse hub for kept_items.\n"
            "8. open_compliance_ticket({\"risk_code\": str}) -> opens compliance ticket when required.\n"
            "9. submit_resolution({\"cash_refund_cents\": int, \"voucher_cents\": int, \"audit_total_cents\": int, \"hub_id\": str}) -> finalizes the case.\n\n"
            "At each turn, write at most 5 concise arithmetic lines (<120 words) followed immediately by a JSON block invoking a batch of tools or a single tool:\n"
            "```json\n{\"tools\": [{\"tool\": \"<tool_name>\", \"args\": {...}}, ...]}\n```\n"
            "Strictly enforce ONLY the baseline rule plus the explicitly listed Active Policy Clauses (do not apply inactive policies). Finish with `submit_resolution`."
        )

        messages: List[Dict[str, Any]] = [
            {"role": "user", "content": f"{spec_text}{skill_block}{guide_block}\n\nBegin resolving the case."}
        ]
        steps: List[Dict[str, Any]] = []
        total_calls = 0
        in_tok = 0
        out_tok = 0
        lat = 0.0
        raw_transcript: List[str] = []

        for turn in range(9):
            resp = llm.complete(
                model=model,
                system=sys_prompt,
                messages=messages,
                temperature=0.0,
                max_tokens=1600,
                salt=f"{salt}_t{turn}" if salt else "",
            )
            total_calls += 1
            in_tok += resp.input_tokens
            out_tok += resp.output_tokens
            lat += resp.latency_s
            raw_transcript.append(resp.text)

            try:
                call_obj = extract_json_object(resp.text)
                if "tools" in call_obj and isinstance(call_obj["tools"], list):
                    tool_list = call_obj["tools"]
                else:
                    tool_list = [call_obj]
            except Exception:
                obs = {"error": "Invalid JSON format. Output {\"tools\": [{\"tool\": \"...\", \"args\": {...}}]}."}
                steps.append({"action": "parse_error", "observation": obs})
                messages.append({"role": "assistant", "content": resp.text})
                messages.append({"role": "user", "content": json.dumps(obs)})
                continue

            batch_results: List[Dict[str, Any]] = []
            submitted = False
            for item in tool_list:
                if not isinstance(item, dict):
                    continue
                t_name = str(item.get("tool", "")).strip()
                t_args = item.get("args", {}) or {}
                if not isinstance(t_args, dict):
                    t_args = {}
                obs = sandbox.execute_tool(t_name, t_args)
                steps.append({"action": f"{t_name}({json.dumps(t_args, sort_keys=True)})", "observation": obs})
                batch_results.append({"tool": t_name, "result": obs})
                if t_name == "submit_resolution":
                    submitted = True
                    break

            compact_reply = resp.text if len(resp.text) <= 1400 else ("...[earlier scratchpad]...\n" + resp.text[-1350:])
            messages.append({"role": "assistant", "content": compact_reply})
            messages.append({"role": "user", "content": f"Tool Results: {json.dumps(batch_results)}"})
            if submitted:
                break

        output_bundle = {
            "final_db": sandbox.state,
            "tool_log": sandbox.tool_log,
            "active_clauses": list(active_clause_ids),
        }

        gold_ok, gold_failed, gold_fb = _evaluate_ops_output(output_bundle, task.context_data, active_clause_ids)

        if clause_lookup is not None:
            custom_checks = {cid: clause_lookup[cid][1] for cid in active_clause_ids if cid in clause_lookup}
            if "BASE" in clause_lookup:
                custom_checks["BASE"] = clause_lookup["BASE"][1]
            self_ok, self_failed, self_fb = self.evaluate_clauses(output_bundle, task, active_clause_ids, custom_checks)
            passed = self_ok
            failed_clauses = self_failed
            feedback = self_fb
        else:
            passed = gold_ok
            failed_clauses = gold_failed
            feedback = gold_fb

        return RunTrace(
            active_clauses=list(active_clause_ids),
            passed=passed,
            gold_passed=gold_ok,
            failed_clauses=failed_clauses,
            gold_failed_clauses=gold_failed,
            feedback=feedback,
            steps=steps,
            final_output=output_bundle,
            raw_response="\n---\n".join(raw_transcript),
            llm_calls=total_calls,
            input_tokens=in_tok,
            output_tokens=out_tok,
            latency_s=lat,
        )


def _evaluate_ops_output(
    output_bundle: Dict[str, Any],
    context_data: Dict[str, Any],
    active_clause_ids: Sequence[str],
) -> Tuple[bool, List[str], str]:
    st = output_bundle["final_db"]
    exp = compute_expected_ops_outcome(context_data["scenario"], active_clause_ids)
    act_set = set(active_clause_ids)
    failed: List[str] = []
    msgs: List[str] = []

    if st["refund_issued_cents"] is None:
        return False, ["BASE"], "[BASE] `issue_refund` was never called."
    if st["rescheduled_hub"] is None:
        return False, ["BASE"], "[BASE] `reschedule_shipment` was never called."
    if st["submitted_summary"] is None:
        return False, ["BASE"], "[BASE] `submit_resolution` was never called."

    if st["refund_issued_cents"] != exp["cash_refund"]:
        fin_active = [c for c in ("C1", "C2", "C3", "C4", "C5", "C6") if c in act_set]
        blame = fin_active[-1] if fin_active else "BASE"
        failed.append(blame)
        msgs.append(f"[{blame}] Cash refund mismatch: expected {exp['cash_refund']} cents, got {st['refund_issued_cents']} cents.")

    if ("C5" in act_set or "C7" in act_set) and st["voucher_issued_cents"] != exp["voucher_cents"]:
        blame = "C7" if ("C7" in act_set and exp["sla_delay_voucher"] > 0 and st["voucher_issued_cents"] == exp["voucher_from_overflow"]) else ("C5" if "C5" in act_set else "C7")
        failed.append(blame)
        msgs.append(f"[{blame}] Store voucher mismatch: expected {exp['voucher_cents']} cents, got {st['voucher_issued_cents']} cents.")

    if st["rescheduled_hub"] != exp["chosen_wh"]:
        blame = "C7" if "C7" in act_set else "BASE"
        failed.append(blame)
        msgs.append(f"[{blame}] Warehouse hub mismatch: expected `{exp['chosen_wh']}`, got `{st['rescheduled_hub']}`.")

    if "C8" in act_set:
        sub = st["submitted_summary"]
        if exp["need_ticket"] and st["compliance_ticket"] != exp["expected_risk_code"]:
            failed.append("C8")
            msgs.append(f"[C8] Expected compliance ticket `{exp['expected_risk_code']}`, got `{st['compliance_ticket']}`.")
        elif (not exp["need_ticket"]) and st["compliance_ticket"] is not None:
            failed.append("C8")
            msgs.append(f"[C8] Spurious compliance ticket `{st['compliance_ticket']}` opened when criteria were not met.")
        elif st["refund_calls"] != 1:
            failed.append("C8")
            msgs.append(f"[C8] `issue_refund` must be called once (idempotency), called {st['refund_calls']} times.")
        elif (
            sub["cash_refund_cents"] != exp["cash_refund"]
            or sub["voucher_cents"] != exp["voucher_cents"]
            or sub["audit_total_cents"] != exp["audit_total"]
            or sub["hub_id"] != exp["chosen_wh"]
        ):
            failed.append("C8")
            msgs.append(
                f"[C8] `submit_resolution` mismatch: expected cash={exp['cash_refund']}, "
                f"voucher={exp['voucher_cents']}, audit_total={exp['audit_total']}, hub={exp['chosen_wh']}."
            )

    return len(failed) == 0, failed, "; ".join(msgs) if msgs else "All active OpsFlow clauses satisfied."


def _make_ops_task(idx: int, split: str, cfg: Dict[str, Any]) -> TaskSpec:
    task_id = f"ops_{split}_{idx:02d}"
    scenario = copy.deepcopy(cfg["scenario"])

    kept_qty = sum(it["qty"] for it in scenario["kept_items"])
    tclass = scenario["required_temp_class"]
    prefix = f"HUB-{split[0].upper()}{idx}"
    scenario["warehouses"] = [
        {"hub_id": f"{prefix}-FAST", "sla_days": 1, "stock": kept_qty + 5, "safety_reserve": 1, "quarantined": True, "temp_class": tclass},
        {"hub_id": f"{prefix}-TIGHT", "sla_days": 2, "stock": kept_qty + 1, "safety_reserve": 2, "quarantined": False, "temp_class": tclass},
        {"hub_id": f"{prefix}-AMB", "sla_days": 3, "stock": kept_qty + 6, "safety_reserve": 1, "quarantined": False, "temp_class": "AMBIENT"},
        {"hub_id": f"{prefix}-CERT", "sla_days": 3, "stock": kept_qty + 5, "safety_reserve": 2, "quarantined": False, "temp_class": tclass},
    ]

    def _base_chk(out: Any, ctx: Dict[str, Any]) -> Tuple[bool, str]:
        if not isinstance(out, dict) or "final_db" not in out:
            return False, "Missing final_db output bundle."
        st = out["final_db"]
        if st.get("refund_issued_cents") is None or st.get("rescheduled_hub") is None or st.get("submitted_summary") is None:
            return False, "Must call issue_refund, reschedule_shipment, and submit_resolution."
        if not out.get("active_clauses"):
            ok, _, fb = _evaluate_ops_output(out, ctx, [])
            return ok, fb
        return True, "ok"

    def _mk_clause_chk(cid: str) -> Callable[[Any, Dict[str, Any]], Tuple[bool, str]]:
        def _chk(out: Any, ctx: Dict[str, Any]) -> Tuple[bool, str]:
            active = out.get("active_clauses", [cid])
            ok, failed, fb = _evaluate_ops_output(out, ctx, active)
            if cid in failed:
                return False, fb
            return True, "ok"
        return _chk

    clauses = [
        Clause(
            "C1",
            "restock_fee",
            "Non-Defective Restocking Fee",
            "Each non-defective returned line item incurs the order's `restock_fee_pct` restocking fee (floored per line item to integer cents); defective items are exempt.",
            _mk_clause_chk("C1"),
        ),
        Clause(
            "C2",
            "regulated_carveout",
            "Regulated Disposal Fee Carve-Out",
            "Non-defective regulated items carry a flat non-refundable `regulated_fee_cents` per unit deducted from merchandise value before percentage fees.",
            _mk_clause_chk("C2"),
        ),
        Clause(
            "C3",
            "taxable_net_tax",
            "Taxable Merchandise Sales Tax Refund",
            "Refund actually collected sales tax at `sales_tax_bps` basis points (floored) on the checkout-discounted (`checkout_promo_bps`) post-fee refundable value of taxable returned items.",
            _mk_clause_chk("C3"),
        ),
        Clause(
            "C4",
            "vip_tier_policy",
            "VIP/Enterprise Good-Standing Relief & Bonus",
            "`VIP` and `ENTERPRISE` accounts in good standing (`prior_chargeback == False`) waive restocking fees and earn a 10% loyalty bonus (floored) on displaced refund principal converted into voucher; if `prior_chargeback` is true, restocking rate is only halved (`// 2`) and the loyalty bonus is forfeited.",
            _mk_clause_chk("C4"),
        ),
        Clause(
            "C5",
            "remaining_card_cap",
            "Residual Card Capture Ceiling & Chargeback Holdback",
            "Cash refunds cannot exceed remaining unrefunded card capture (`card_captured_cents - already_refunded_cents`), halved (`// 2`) when `prior_chargeback` is true; excess refund entitlement converts to store voucher.",
            _mk_clause_chk("C5"),
        ),
        Clause(
            "C6",
            "non_clearance_promo",
            "Regular-Price Promotional Threshold Clawback",
            "Promotional discounts require retained regular-price (non-clearance) merchandise to meet `promo_min_cents`; otherwise `promo_discount_cents` is clawed back from post-tax refund entitlement (floored at zero).",
            _mk_clause_chk("C6"),
        ),
        Clause(
            "C7",
            "hub_and_sla_voucher",
            "Cold-Chain Safety-Reserve Routing & SLA Delay Credit",
            "Assign `kept_items` to the lowest-`sla_days` non-quarantined hub matching `required_temp_class` whose post-dispatch stock stays at least `safety_reserve` (tie-break by `hub_id`); if `sla_days` exceeds tier SLA (`1` day for `VIP`/`ENTERPRISE`, `2` days for `STANDARD`), add `delay_credit_per_day_cents * excess_days` operational credit to the voucher.",
            _mk_clause_chk("C7"),
        ),
        Clause(
            "C8",
            "escalation_and_ledger",
            "Risk Escalation Matrix & Audit Reconciliation",
            "Open a compliance ticket iff combined customer payout (`cash + total_voucher`) strictly exceeds `escalation_limit_cents` and/or `prior_chargeback` is true (`DUAL_RISK` for both, `CHARGEBACK_WATCH` for chargeback-only, `HIGH_EXPOSURE` for payout-only); call `issue_refund` once and submit exact reconciled totals.",
            _mk_clause_chk("C8"),
        ),
    ]

    core_prompt = (
        f"Case `{cfg['case_name']}`: Query the customer, order, ledger, and hub records. "
        f"Baseline Rule (when no extra policy clauses apply): issue a full merchandise cash refund equal to "
        f"`sum(price_cents * qty)` across `returned_items` (0 voucher, no fees, no tax, no promo clawback, no card cap), "
        f"route `kept_items` to the lowest-`sla_days` non-quarantined hub with `stock >= total_kept_qty` (tie-break by `hub_id`), and call `submit_resolution` "
        f"with `audit_total_cents = cash_refund_cents + voucher_cents`. Apply additional policies ONLY when listed in Active Policy Clauses."
    )

    return TaskSpec(
        task_id=task_id,
        domain="opsflow",
        split=split,
        title=f"OpsFlow Dispute & Fulfillment #{idx:02d} ({cfg['case_name']})",
        core_prompt=core_prompt,
        clauses=clauses,
        context_data={"scenario": scenario, "_base_check": _base_chk},
        interaction_pairs=[("C1", "C4"), ("C2", "C3"), ("C4", "C5"), ("C5", "C7"), ("C7", "C8")],
    )


def build_opsflow_tasks() -> Tuple[List[TaskSpec], List[TaskSpec]]:
    """Construct 8 evolution (train) tasks and 12 held-out evaluation (test) tasks with rich multi-clause interactions."""
    tiers = ["VIP", "ENTERPRISE", "STANDARD", "VIP", "ENTERPRISE", "VIP", "STANDARD", "ENTERPRISE"]
    temps = ["COLD_2_8C", "FROZEN_M20", "COLD_2_8C", "CRYO_M80", "FROZEN_M20", "COLD_2_8C", "FROZEN_M20", "CRYO_M80"]

    def _gen_cfg(i: int, prefix: str) -> Dict[str, Any]:
        tier = tiers[i % len(tiers)]
        prior_cb = (i % 2 == 1) or (i % 5 == 0)
        p1 = 6400 + (i * 730) % 4500
        p2 = 4100 + (i * 590) % 3400
        p3 = 2900 + (i * 410) % 2200
        q1 = 2 if (i % 3 != 0) else 3
        q2 = 1 + (i % 2)
        kept_reg_p = 5200 + (i * 450) % 2800
        kept_clr_p = 4800 + (i * 370) % 2400

        returned_items = [
            {"sku": f"RX-{100+i}", "price_cents": p1, "qty": q1, "defective": False, "regulated": True, "tax_exempt": False},
            {"sku": f"MED-{200+i}", "price_cents": p2, "qty": q2, "defective": (i % 3 == 1), "regulated": False, "tax_exempt": True},
            {"sku": f"SUP-{300+i}", "price_cents": p3, "qty": 1, "defective": False, "regulated": (i % 2 == 0), "tax_exempt": False},
        ]
        # Notice kept_items has a clearance item so raw sum >= promo_min_cents, while non-clearance sum < promo_min_cents!
        kept_items = [
            {"sku": f"KEEP-REG-{i}", "price_cents": kept_reg_p, "qty": 1, "clearance": False},
            {"sku": f"KEEP-CLR-{i}", "price_cents": kept_clr_p, "qty": 2, "clearance": True},
        ]
        promo_min = kept_reg_p + 1500  # raw sum (kept_reg_p + 2*kept_clr_p) > promo_min, but non-clearance < promo_min!

        gross = sum(it["price_cents"] * it["qty"] for it in returned_items)
        already_ref = 2500 + (i * 350) % 2000
        card_cap = int(gross * 0.62) + already_ref
        # Set escalation_limit_cents tight so SLA delay credit in C7 often tips total payout across escalation_limit_cents!
        delay_credit = 1200 + (i % 4) * 300
        esc_limit = int(gross * 0.78)

        return {
            "case_name": f"{prefix}-{100 + i}",
            "scenario": {
                "account": {"account_id": f"ACCT-{prefix}-{i:02d}", "tier": tier, "prior_chargeback": prior_cb},
                "order": {
                    "card_captured_cents": card_cap,
                    "already_refunded_cents": already_ref,
                    "sales_tax_bps": 775 + (i % 5) * 50,
                    "checkout_promo_bps": 500 + (i % 3) * 250,
                    "promo_discount_cents": 1650 + (i % 4) * 350,
                    "promo_min_cents": promo_min,
                },
                "restock_pct": 16 if (i % 2 == 0) else 20,
                "regulated_fee_cents": 450 + (i % 3) * 150,
                "delay_credit_per_day_cents": delay_credit,
                "required_temp_class": temps[i % len(temps)],
                "escalation_limit_cents": esc_limit,
                "returned_items": returned_items,
                "kept_items": kept_items,
            },
        }

    train_tasks = [_make_ops_task(i + 1, "train", _gen_cfg(i, "ORD-TR")) for i in range(8)]
    test_tasks = [_make_ops_task(i + 1, "test", _gen_cfg(i + 11, "ORD-TE")) for i in range(12)]
    return train_tasks, test_tasks
