# testing dataprep, scoring, rag diagnosis, planning cycle, and fastapi governance
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient

from src.api import app
from src.diagnosis import load_docs, search_docs
from src.scoring import pick_model, score_machine
from src.store import check_audit_chain, get_assets, get_data_health, get_features_at

client = TestClient(app)


# checking processed data and as_of lookups
def test_store_and_replay_model():
    assets = get_assets()
    assert len(assets) == 80
    latest = get_features_at("2026-09-21T12:00")
    assert len(latest) == 80
    assert (latest["timestamp"] <= "2026-09-21T12:00").all()
    assert get_data_health("2026-09-21T12:00")["gap_count"] >= 61

    # checking honest replay never picks a future model
    assert pick_model("2026-07-15T12:00") is None
    b = pick_model("2026-09-21T12:00")
    assert b is not None
    assert b["train_end"].startswith("2026-08-31")


# checking 47 kb docs and qdrant search
def test_rag_docs_and_scoring():
    docs = load_docs()
    assert len(docs) == 47
    res = search_docs("vibration rising", family="Motor", k=4)
    assert any(d["doc_id"] == "PLANT-GOVERNANCE-001" for d in res)
    r = score_machine("M-068", "2026-09-21T12:00")
    assert r.alert_level in ("Warning", "Urgent")


# checking api endpoints, approval governance, what-if, copilot, and sha256 audit chain
def test_api_governance_and_cycle():
    assert client.get("/health").status_code == 200
    fl = client.get("/api/fleet?as_of=2026-09-21T12:00")
    assert fl.status_code == 200 and len(fl.json()) == 80

    cy = client.post("/api/cycle?as_of=2026-09-21T12:00")
    assert cy.status_code == 200
    cases = cy.json()["cases"]
    assert len(cases) > 0

    target = next((c for c in cases if c["approvals_needed"] == 2), cases[0])
    cid = target["case_id"]

    # blocking operator role
    assert client.post(f"/api/cases/{cid}/decision", json={"decision": "approve", "user": "op1", "role": "operator"}).status_code == 403
    if target["required_role"] == "manager":
        assert client.post(f"/api/cases/{cid}/decision", json={"decision": "approve", "user": "pl1", "role": "planner"}).status_code == 403

    # enforcing two different approvers
    assert client.post(f"/api/cases/{cid}/decision", json={"decision": "approve", "user": "mgr1", "role": "manager"}).status_code == 200
    if target["approvals_needed"] == 2:
        assert client.post(f"/api/cases/{cid}/decision", json={"decision": "approve", "user": "mgr1", "role": "manager"}).status_code == 400
        m2 = client.post(f"/api/cases/{cid}/decision", json={"decision": "approve", "user": "mgr2", "role": "manager"})
        assert m2.status_code == 200 and m2.json()["status"] == "work_order_created"

    # checking what-if and copilot
    assert client.post("/api/whatif", json={"kind": "spare_delayed", "target": "bearing_kit", "value": 3}).status_code == 200
    cop = client.post("/api/copilot", json={"question": "Why is M-068 flagged?", "as_of": "2026-09-21T12:00", "machine_id": "M-068"})
    assert cop.status_code == 200 and len(cop.json()["citations"]) > 0
    assert check_audit_chain() is True
