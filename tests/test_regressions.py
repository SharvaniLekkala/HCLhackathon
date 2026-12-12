from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import pytest
from fastapi.testclient import TestClient

from src import api, planner, store
from src.config import parse_ts
from src.scoring import score_machine
from src.schemas import Case, CycleResult, Decision, MachineRisk, SensorCheck, WhatIfScenario

client = TestClient(api.app)
STAMP = datetime(2026, 9, 21, 12)


def test_zero_probability_does_not_trigger_zero_threshold_alert():
    risk = score_machine("M-079", STAMP)
    assert risk.risk_h3 == risk.risk_h7 == 0.0
    assert risk.alert_level == "Normal"


@pytest.fixture
def risk():
    return MachineRisk(
        machine_id="M-001", plant="Chennai", machine_type="Motor", criticality="High",
        age_years=5, as_of=STAMP, risk_h3=.8, risk_h7=.9, risk_h14=.95,
        risk_h7_low=.8, risk_h7_high=1, alert_level="Urgent", lead_time_band="within 3 days",
        top_reasons=[], data_confidence=1, sensor_check=SensorCheck(verdict="unclear"),
        model_name="test", model_version="test",
    )


@pytest.fixture
def cycle(risk):
    plan = planner.build_plan([risk], STAMP)
    case = Case(case_id="CASE-TEST", machine_id=risk.machine_id, as_of=STAMP, risk=risk,
                plan_item=next(item for item in plan.items if item.action == "planned_repair"),
                required_role="manager", approvals_needed=2)
    return CycleResult(as_of=STAMP, safe_mode=False, fleet=[risk], cases=[case], plan=plan, summary="test")


def approve(user="manager1"):
    return Decision(decision="approve", user=user, role="manager")


def test_cycle_rerun_keeps_approvals(cycle):
    store.save_cycle(cycle)
    store.save_decision("CASE-TEST", approve())
    store.save_cycle(cycle)
    assert len(store.list_cases()[0]["approvals"]) == 1
    result = store.save_decision("CASE-TEST", approve("manager2"))
    assert result["status"] == "work_order_created"
    assert store.load_latest_cycle().cases[0].status == "work_order_created"
    store.save_cycle(cycle)
    assert store.list_cases()[0]["status"] == "work_order_created"
    assert cycle.cases[0].status == "work_order_created"


@pytest.mark.parametrize("terminal", ["reject", "edit", "approve"])
def test_closed_cases_cannot_be_reopened(cycle, terminal):
    cycle.cases[0].approvals_needed = 1
    store.save_cycle(cycle)
    store.save_decision("CASE-TEST", Decision(decision=terminal, user="manager1", role="manager", reason_code="checked"))
    response = client.post("/api/cases/CASE-TEST/decision", json=approve("manager2").model_dump())
    assert response.status_code == 400


@pytest.mark.parametrize("field,value", [("role", "visitor"), ("decision", "typo"), ("user", "   ")])
def test_invalid_decisions_are_rejected(cycle, field, value):
    store.save_cycle(cycle)
    payload = approve().model_dump()
    payload[field] = value
    assert client.post("/api/cases/CASE-TEST/decision", json=payload).status_code == 422
    assert store.list_cases()[0]["approvals"] == []


def test_duplicate_approvals_cannot_race(cycle):
    store.save_cycle(cycle)

    def submit(_):
        try:
            store.save_decision("CASE-TEST", approve())
            return "ok"
        except ValueError:
            return "duplicate"

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(submit, range(2))) == ["duplicate", "ok"]
    assert len(store.list_cases()[0]["approvals"]) == 1
    assert store.check_audit_chain()


def test_distinct_concurrent_approvals_create_one_work_order(cycle):
    store.save_cycle(cycle)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda user: store.save_decision("CASE-TEST", approve(user)), ["manager1", "manager2"]))
    assert sorted(result["status"] for result in results) == ["pending_approval", "work_order_created"]
    assert len(store.list_cases()[0]["approvals"]) == 2
    with store._db() as con:
        orders = con.execute("SELECT action FROM work_orders").fetchall()
        assert [row["action"] for row in orders] == ["planned_repair"]
    assert store.check_audit_chain()


def test_audit_failure_rolls_back_decision_and_work_order(cycle, monkeypatch):
    cycle.cases[0].approvals_needed = 1
    store.save_cycle(cycle)

    def fail_audit(*args):
        raise RuntimeError("audit write failed")

    monkeypatch.setattr(store, "_append_audit", fail_audit)
    with pytest.raises(RuntimeError, match="audit write failed"):
        store.save_decision("CASE-TEST", approve())
    case = store.list_cases()[0]
    assert case["status"] == "pending_approval" and case["approvals"] == []
    with store._db() as con:
        assert con.execute("SELECT count(*) FROM work_orders").fetchone()[0] == 0


def test_replay_uses_requested_cycle(cycle, monkeypatch):
    store.save_cycle(cycle)
    later = cycle.model_copy(deep=True)
    later.as_of = datetime(2026, 9, 25, 18)
    later.cases = []
    monkeypatch.setattr(api, "run_cycle", lambda stamp: later)
    response = client.get("/api/cycle/latest", params={"as_of": later.as_of.isoformat()})
    assert response.status_code == 200
    assert response.json()["as_of"] == later.as_of.isoformat()
    assert client.get("/api/cases", params={"as_of": later.as_of.isoformat()}).json() == []


def test_safe_mode_does_not_reuse_model_cycle(cycle, monkeypatch):
    store.save_cycle(cycle)
    safe = cycle.model_copy(update={"safe_mode": True})
    monkeypatch.setenv("SAFE_MODE", "1")
    monkeypatch.setattr(api, "run_cycle", lambda stamp: safe)
    assert client.get("/api/cycle/latest", params={"as_of": STAMP.isoformat()}).json()["safe_mode"] is True


@pytest.mark.parametrize("endpoint", ["/api/fleet", "/api/machines/M-001", "/api/data-health", "/api/cycle/latest", "/api/cases"])
@pytest.mark.parametrize("stamp", ["invalid", "NaT", ""])
def test_invalid_replay_clock_returns_validation_error(endpoint, stamp):
    assert client.get(endpoint, params={"as_of": stamp}).status_code == 422


def test_copilot_unknown_machine_returns_404():
    response = client.post("/api/copilot", json={"question": "Why?", "as_of": STAMP.isoformat(), "machine_id": "M-999"})
    assert response.status_code == 404


def test_timezone_is_converted_to_factory_time():
    assert parse_ts("2026-09-21T06:30Z") == parse_ts("2026-09-21T12:00")


def test_planner_does_not_overbook_spares(risk):
    risks = [risk.model_copy(update={"machine_id": f"M-{i:03d}"}) for i in range(1, 7)]
    plan = planner.build_plan(risks, STAMP)
    repairs = [item for item in plan.items if item.action == "planned_repair"]
    assert sum(item.status == "scheduled" for item in repairs) == 2
    assert sum(item.status == "blocked" for item in repairs) == 4
    assert len([item for item in plan.items if item.action == "escalate_stop_decision"]) == 6


def test_offline_whatif_reports_removed_jobs(cycle):
    result = planner.run_whatif(cycle, WhatIfScenario(kind="machine_offline", target="M-001", value=1))
    assert any("removed" in change for change in result.changes)


def test_zero_demand_change_preserves_cost(cycle):
    result = planner.run_whatif(cycle, WhatIfScenario(kind="demand_up", value=0))
    assert result.plan.total_expected_loss_avoided_inr == cycle.plan.total_expected_loss_avoided_inr


def test_case_ids_include_machine_and_full_replay_time(risk, monkeypatch):
    monkeypatch.setattr(planner, "get_data_health", lambda _: {"gap_count": 0, "gap_pct": 0, "stale_wo_count": 0})
    monkeypatch.setattr(planner, "score_fleet", lambda _: [risk])
    monkeypatch.setattr(planner, "diagnose", lambda _: None)
    first = planner.run_cycle(STAMP).cases[0]
    assert planner.run_cycle(STAMP).cases[0].case_id == first.case_id
    assert planner.run_cycle(STAMP.replace(minute=30)).cases[0].case_id != first.case_id
    risk.machine_id = "M-002"
    assert planner.run_cycle(STAMP).cases[0].case_id != first.case_id


def test_whatif_uses_requested_replay_cycle(cycle, monkeypatch):
    store.save_cycle(cycle)
    later = cycle.model_copy(deep=True)
    later.as_of = datetime(2026, 9, 25, 18)
    later.cases = []
    monkeypatch.setattr(api, "run_cycle", lambda _: later)
    response = client.post("/api/whatif", params={"as_of": later.as_of.isoformat()}, json={"kind": "demand_up", "value": 0})
    assert response.status_code == 200
    assert response.json()["plan"]["as_of"] == later.as_of.isoformat()


def test_shift_only_whatif_change_is_reported(cycle, monkeypatch):
    changed = cycle.plan.model_copy(deep=True)
    scheduled = next(item for item in changed.items if item.status == "scheduled")
    scheduled.shift = "B" if scheduled.shift == "A" else "A"
    monkeypatch.setattr(planner, "build_plan", lambda *args, **kwargs: changed)
    result = planner.run_whatif(cycle, WhatIfScenario(kind="demand_up", value=0))
    assert any(" -> " in change for change in result.changes)
