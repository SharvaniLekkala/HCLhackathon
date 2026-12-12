# estimating failure costs, scheduling technicians/spares, running what-if scenarios, and executing a cycle
import math
import pandas as pd

from src.config import get_cfg, get_path, is_safe_mode, parse_ts
from src.diagnosis import diagnose
from src.schemas import Case, CostEstimate, CycleResult, MaintenancePlan, PlanItem, WhatIfResult
from src.scoring import score_fleet
from src.store import get_data_health

STATS_CACHE = None


# computing median and quartile repair cost/downtime from historical failures
def _fail_stats():
    global STATS_CACHE
    if STATS_CACHE is None:
        fe = pd.read_parquet(get_path(get_cfg()["data"]["processed_dir"]) / "failure_events.parquet")
        STATS_CACHE = {
            "c25": float(fe["cost_inr"].quantile(0.25)),
            "c50": float(fe["cost_inr"].quantile(0.50)),
            "c75": float(fe["cost_inr"].quantile(0.75)),
            "d25": float(fe["downtime_hours"].quantile(0.25)),
            "d50": float(fe["downtime_hours"].quantile(0.50)),
            "d75": float(fe["downtime_hours"].quantile(0.75)),
        }
    return STATS_CACHE


# estimating low/mid/high expected loss and avoidable loss in inr
def estimate_cost(risk, demand_mult=None):
    cfg = get_cfg()["cost"]
    st = _fail_stats()
    mult = float(cfg["demand_multiplier"] if demand_mult is None else demand_mult)
    lost_hr = float(cfg["lost_production_inr_per_hour"].get(risk.criticality, 30000))

    low = risk.risk_h7_low * (st["c25"] + st["d25"] * lost_hr * mult)
    mid = risk.risk_h7 * (st["c50"] + st["d50"] * lost_hr * mult)
    high = risk.risk_h7_high * (st["c75"] + st["d75"] * lost_hr * mult)

    if risk.sensor_check.verdict == "likely_sensor_issue":
        act_cost = float(cfg["sensor_check_inr"])
    elif risk.alert_level == "Urgent":
        act_cost = float(cfg["planned_repair_discount"]) * st["c50"]
    else:
        act_cost = float(cfg["inspection_inr"])

    avoidable = max(0.0, mid * float(cfg["avoidable_share"]["mid"]) - act_cost)
    return CostEstimate(
        machine_id=risk.machine_id,
        expected_loss_inr_low=round(low, 0),
        expected_loss_inr_mid=round(mid, 0),
        expected_loss_inr_high=round(high, 0),
        action_cost_inr=round(act_cost, 0),
        avoidable_loss_inr_mid=round(avoidable, 0),
        assumptions=[f"ASSUMED discount={cfg['planned_repair_discount']}", f"ASSUMED demand_mult={mult:.2f}"],
    )


# picking recommended maintenance action for a machine
def choose_action(risk):
    if risk.sensor_check.verdict == "likely_sensor_issue":
        return "verify_sensor"
    if risk.alert_level == "Normal":
        return "continue_and_monitor"
    if risk.alert_level in ("Watch", "Warning"):
        return "inspect"
    return "planned_repair"


# calculating risk increase if maintenance is delayed
def _wait_text(risk, cost, days=2):
    p7 = min(max(risk.risk_h7, 0.01), 0.99)
    h = -math.log(1.0 - p7) / 7.0
    p_new = 1.0 - (1.0 - p7) * math.exp(-h * days)
    extra_lakh = max(0.0, (p_new - p7) / p7 * cost.expected_loss_inr_mid) / 1e5
    return f"Delaying {risk.machine_id} by {days}d raises 7d risk from {p7:.0%} to ~{p_new:.0%} (+₹{extra_lakh:.1f} lakh)."


# building maintenance schedule across technicians, shifts, freeze slots, and spare stock
def build_plan(risks, as_of, scenario=None):
    pcfg = get_cfg()["planning"]
    cutoff = parse_ts(as_of).to_pydatetime()

    mult = float(get_cfg()["cost"]["demand_multiplier"])
    stock = dict(pcfg["spares_stock"])
    techs = [dict(t) for t in pcfg["technicians"]]
    offline_mid = None

    if scenario:
        if scenario.kind == "technician_absent" and scenario.target:
            techs = [t for t in techs if t["id"] != scenario.target]
        elif scenario.kind == "spare_delayed" and scenario.target:
            stock[scenario.target] = 0
        elif scenario.kind == "demand_up":
            mult *= 1.0 + float(30.0 if scenario.value is None else scenario.value) / 100.0
        elif scenario.kind == "machine_offline" and scenario.target:
            offline_mid = scenario.target

    freezes = {(f["plant"], int(f["day"]), f["shift"]) for f in pcfg["production_freeze"]}
    cap = float(pcfg["shift_hours"])
    travel = float(pcfg["travel_overhead_hours"])
    horizon = int(pcfg["horizon_days"])
    shifts = list(pcfg["shifts"])
    rem = {(t["id"], d, sh): cap for t in techs for d in range(horizon) for sh in shifts}

    tasks = []
    for r in risks:
        if r.machine_id == offline_mid or r.alert_level == "Normal":
            continue
        act = choose_action(r)
        dur = float(pcfg["action_hours"][act])
        skill = pcfg["action_skill"][act]
        cost = estimate_cost(r, demand_mult=mult)
        part = "bearing_kit" if (act == "planned_repair" and r.alert_level == "Urgent") else None
        tasks.append((r, act, dur, skill, cost, part))

    tasks.sort(key=lambda x: x[4].avoidable_loss_inr_mid / max(x[2], 0.5), reverse=True)

    items = []
    total_avoided = 0.0
    for r, act, dur, skill, cost, part in tasks:
        if r.alert_level == "Urgent" and r.criticality == "High":
            items.append(PlanItem(
                machine_id=r.machine_id, action="escalate_stop_decision", status="needs_human_decision",
                reason="Urgent High-criticality asset: human manager approval needed.",
            ))

        if part and stock.get(part, 0) <= 0:
            items.append(PlanItem(
                machine_id=r.machine_id, action=act, status="blocked", duration_h=dur,
                part_required=part, reason=f"Blocked: {part} delayed/out of stock.",
                risk_of_waiting=_wait_text(r, cost),
            ))
            continue

        placed = False
        for d in range(horizon):
            for sh in shifts:
                if act in ("inspect", "planned_repair") and (r.plant, d, sh) in freezes:
                    continue
                for t in sorted(techs, key=lambda x: 0 if x["plant"] == r.plant else 1):
                    if skill not in t["skills"]:
                        continue
                    need = dur + (0.0 if t["plant"] == r.plant else travel)
                    if rem[(t["id"], d, sh)] >= need:
                        rem[(t["id"], d, sh)] -= need
                        if part and stock.get(part, 0) > 0:
                            stock[part] -= 1
                        avoided = cost.avoidable_loss_inr_mid * max(0.7, 1.0 - 0.1 * d)
                        total_avoided += avoided
                        items.append(PlanItem(
                            machine_id=r.machine_id, action=act, status="scheduled",
                            technician_id=t["id"], day=d, shift=sh, duration_h=need,
                            part_required=part, expected_loss_avoided_inr=round(avoided, 0),
                            reason=f"Scheduled {t['id']} on Day {d} Shift {sh}; avoids ~₹{avoided/1e5:.1f} lakh.",
                        ))
                        placed = True
                        break
                if placed:
                    break
            if placed:
                break

        if not placed:
            items.append(PlanItem(
                machine_id=r.machine_id, action=act, status="deferred", duration_h=dur,
                part_required=part, reason=f"Deferred: no {skill} technician capacity available.",
                risk_of_waiting=_wait_text(r, cost),
            ))

    return MaintenancePlan(
        as_of=cutoff,
        scenario=f"{scenario.kind}:{scenario.target}" if scenario else "base",
        solver="greedy",
        items=items,
        total_expected_loss_avoided_inr=round(total_avoided, 0),
        notes=["Scheduled by highest avoidable loss per hour within shift/skill/freeze/spare limits."],
    )


# running what-if simulation without mutating the base cycle
def run_whatif(cycle, scenario):
    new_plan = build_plan(cycle.fleet, cycle.as_of, scenario=scenario)
    base_map = {(i.machine_id, i.action): i for i in cycle.plan.items}
    changes = []
    for it in new_plan.items:
        prev = base_map.get((it.machine_id, it.action))
        if prev is None:
            changes.append(f"{it.machine_id}: added ({it.status})")
        elif (prev.status, prev.day, prev.shift, prev.technician_id) != (it.status, it.day, it.shift, it.technician_id):
            changes.append(f"{it.machine_id}: {prev.status} (D{prev.day} {prev.shift or '-'} {prev.technician_id or '-'}) -> {it.status} (D{it.day} {it.shift or '-'} {it.technician_id or '-'})")
    new_keys = {(i.machine_id, i.action) for i in new_plan.items}
    for key, it in base_map.items():
        if key not in new_keys:
            changes.append(f"{it.machine_id}: removed {it.action} ({it.status})")
    if not changes:
        changes.append("No schedule changes under this scenario.")
    extra = max(0.0, cycle.plan.total_expected_loss_avoided_inr - new_plan.total_expected_loss_avoided_inr)
    return WhatIfResult(scenario=scenario, plan=new_plan, changes=changes, extra_expected_loss_inr=round(extra, 0))


# running one full end-to-end decision cycle as of timestamp as_of
def run_cycle(as_of):
    cutoff = parse_ts(as_of)
    health = get_data_health(cutoff)
    warnings = [f"{health['gap_count']} sensor gaps ({health['gap_pct']}%) and {health['stale_wo_count']} stale open WOs up to {cutoff.strftime('%Y-%m-%d %H:%M')}."]

    fleet = score_fleet(cutoff)
    sev_rank = {"Urgent": 0, "Warning": 1, "Watch": 2, "Normal": 3}
    crit_rank = {"High": 0, "Medium": 1, "Low": 2}
    triaged = [r for r in fleet if r.alert_level != "Normal"]
    triaged.sort(key=lambda r: (sev_rank[r.alert_level], crit_rank.get(r.criticality, 1), -r.risk_h7))
    triaged = triaged[: int(get_cfg()["agents"]["max_machines_to_investigate"])]

    diags = {r.machine_id: diagnose(r) for r in triaged}
    plan = build_plan(fleet, cutoff)
    plan_map = {i.machine_id: i for i in plan.items if i.action != "escalate_stop_decision"}

    cases = []
    for r in triaged:
        req_role = "manager" if r.criticality == "High" else "planner"
        needed = 2 if (r.alert_level == "Urgent" and r.criticality == "High") else 1
        cases.append(Case(
            case_id=f"CASE-{cutoff.strftime('%Y%m%d%H%M%S%f')}-{r.machine_id}",
            machine_id=r.machine_id,
            as_of=cutoff.to_pydatetime(),
            risk=r,
            diagnosis=diags[r.machine_id],
            cost=estimate_cost(r),
            plan_item=plan_map.get(r.machine_id),
            status="pending_approval",
            required_role=req_role,
            approvals_needed=needed,
        ))

    sched_n = sum(1 for i in plan.items if i.status == "scheduled")
    def_n = sum(1 for i in plan.items if i.status in ("deferred", "blocked"))
    summary = (
        f"Shift cycle at {cutoff.strftime('%Y-%m-%d %H:%M')}: {len(triaged)} machines triaged. "
        f"Scheduled {sched_n} jobs avoiding ~₹{plan.total_expected_loss_avoided_inr/1e5:.1f} lakh; "
        f"{def_n} deferred/blocked. {len(cases)} cases available for human review."
    )
    return CycleResult(as_of=cutoff.to_pydatetime(), safe_mode=is_safe_mode(), fleet=fleet, cases=cases, plan=plan, summary=summary, warnings=warnings)
