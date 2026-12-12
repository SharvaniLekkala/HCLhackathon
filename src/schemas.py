# defining simple pydantic models for api responses and payloads
from datetime import datetime
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field


class SensorCheck(BaseModel):
    verdict: str
    evidence: list[str] = Field(default_factory=list)
    suspect_sensors: list[str] = Field(default_factory=list)


class Reason(BaseModel):
    feature: str
    value: float | None = None
    contribution: float
    text: str


class MachineRisk(BaseModel):
    machine_id: str
    plant: str
    machine_type: str
    criticality: str
    age_years: int
    as_of: datetime
    risk_h3: float
    risk_h7: float
    risk_h14: float
    risk_h7_low: float
    risk_h7_high: float
    alert_level: str
    lead_time_band: str
    top_reasons: list[Reason]
    data_confidence: float
    sensor_check: SensorCheck
    model_name: str
    model_version: str


class Claim(BaseModel):
    text: str
    citations: list[str]


class CauseHypothesis(BaseModel):
    cause: str
    score: float
    supporting: list[str] = Field(default_factory=list)
    contradicting: list[str] = Field(default_factory=list)


class Diagnosis(BaseModel):
    machine_id: str
    summary: str
    claims: list[Claim]
    causes: list[CauseHypothesis]
    conflicts: list[str]
    recommended_checks: list[str]
    safety_notes: list[str]
    generated_by: str
    verified: bool


class CostEstimate(BaseModel):
    machine_id: str
    expected_loss_inr_low: float
    expected_loss_inr_mid: float
    expected_loss_inr_high: float
    action_cost_inr: float
    avoidable_loss_inr_mid: float
    assumptions: list[str]


class PlanItem(BaseModel):
    machine_id: str
    action: str
    status: str
    technician_id: str | None = None
    day: int | None = None
    shift: str | None = None
    duration_h: float = 0.0
    part_required: str | None = None
    expected_loss_avoided_inr: float = 0.0
    reason: str
    risk_of_waiting: str | None = None


class MaintenancePlan(BaseModel):
    as_of: datetime
    scenario: str = "base"
    solver: str = "greedy"
    items: list[PlanItem]
    total_expected_loss_avoided_inr: float
    notes: list[str] = Field(default_factory=list)


class WhatIfScenario(BaseModel):
    kind: str
    target: str | None = None
    value: float | None = None


class WhatIfResult(BaseModel):
    scenario: WhatIfScenario
    plan: MaintenancePlan
    changes: list[str]
    extra_expected_loss_inr: float


class Case(BaseModel):
    case_id: str
    machine_id: str
    as_of: datetime
    risk: MachineRisk
    diagnosis: Diagnosis | None = None
    cost: CostEstimate | None = None
    plan_item: PlanItem | None = None
    status: str = "pending_approval"
    required_role: str = "planner"
    approvals_needed: int = 1


class CycleResult(BaseModel):
    as_of: datetime
    safe_mode: bool
    fleet: list[MachineRisk]
    cases: list[Case]
    plan: MaintenancePlan
    summary: str
    warnings: list[str] = Field(default_factory=list)


class Decision(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    decision: Literal["approve", "reject", "edit"]
    user: str = Field(min_length=1)
    role: Literal["operator", "planner", "manager", "admin"]
    reason_code: str | None = None
    note: str | None = None


class CopilotRequest(BaseModel):
    question: str
    as_of: datetime
    machine_id: str | None = None


class CopilotResponse(BaseModel):
    answer: str
    citations: list[str]
