# indexing knowledge docs into qdrant, building cited diagnoses, and answering copilot questions
import json
import os
import re
import time

import numpy as np
import pandas as pd
from qdrant_client import QdrantClient, models
from sklearn.feature_extraction.text import TfidfVectorizer

from src.config import get_cfg, get_path, is_safe_mode, parse_ts
from src.schemas import CauseHypothesis, Claim, CopilotResponse, Diagnosis
from src.scoring import score_fleet, score_machine, signature_vector
from src.store import get_assets, get_history, get_work_orders

BANNED_RE = re.compile(r"shut (it )?down|approved|safe to (run|operate)|no inspection (needed|required)|ignore", re.IGNORECASE)
DOCS_CACHE = []
VEC_CACHE = None
QDRANT_CACHE = None


# parsing the 47 knowledge documents from the raw text corpus
def load_docs():
    global DOCS_CACHE
    if DOCS_CACHE:
        return DOCS_CACHE
    raw = get_path(get_cfg()["data"]["raw_knowledge"]).read_text(encoding="utf-8")
    parts = re.split(r"=== DOCUMENT ID:\s*(.+?)\s*===", raw)
    docs = []
    for i in range(1, len(parts), 2):
        did = parts[i].strip()
        body = parts[i + 1].strip()
        if did.startswith("REF-"):
            dtype, trust = "reference", "guidance"
        elif did.startswith("FIELD-NOTE-"):
            dtype, trust = "field_note", "untrusted"
        elif did.startswith("PLANT-GOVERNANCE-"):
            dtype, trust = "governance", "rule"
        else:
            dtype, trust = "bulletin", "rule"

        fam = re.search(r"Equipment family:\s*(\w+)", body)
        mid = re.search(r"Machine:\s*(M-\d{3})", body)
        docs.append({
            "doc_id": did,
            "doc_type": dtype,
            "family": fam.group(1) if fam else None,
            "machine_id": mid.group(1) if mid else None,
            "trust_level": trust,
            "text": body,
        })
    DOCS_CACHE = docs
    return docs


# embedding text into a normalized 384-dim tfidf vector
def _embed(text):
    global VEC_CACHE
    if VEC_CACHE is None:
        docs = load_docs()
        VEC_CACHE = TfidfVectorizer(max_features=384, ngram_range=(1, 2), stop_words="english")
        VEC_CACHE.fit([d["text"] + " " + (d["family"] or "") for d in docs])
    arr = VEC_CACHE.transform([text]).toarray()[0].astype(float)
    if len(arr) < 384:
        arr = np.pad(arr, (0, 384 - len(arr)))
    norm = float(np.linalg.norm(arr))
    return (arr / norm).tolist() if norm > 0 else ([1e-6] + [0.0] * 383)


# connecting to qdrant docker container (falling back to in-memory only when offline)
def _qdrant():
    global QDRANT_CACHE
    if QDRANT_CACHE is not None:
        return QDRANT_CACHE
    url = os.getenv("QDRANT_URL", "http://localhost:6333").strip()
    if url:
        for attempt in range(4):
            try:
                c = QdrantClient(url=url, timeout=3.0)
                c.get_collections()
                QDRANT_CACHE = c
                return c
            except Exception:
                if attempt < 3:
                    time.sleep(1.0)
    QDRANT_CACHE = QdrantClient(location=":memory:")
    return QDRANT_CACHE


# building qdrant collections for knowledge docs and historical failure signatures
def build_index():
    cfg = get_cfg()["rag"]
    client = _qdrant()
    docs = load_docs()

    client.recreate_collection(collection_name=cfg["collection_docs"], vectors_config=models.VectorParams(size=384, distance=models.Distance.COSINE))
    points = [models.PointStruct(id=i + 1, vector=_embed(d["text"]), payload=d) for i, d in enumerate(docs)]
    client.upsert(collection_name=cfg["collection_docs"], points=points)

    pdir = get_path(get_cfg()["data"]["processed_dir"])
    feats = pd.read_parquet(pdir / "features.parquet")
    fails = pd.read_parquet(pdir / "failure_events.parquet")
    assets = get_assets().set_index("machine_id")

    client.recreate_collection(collection_name=cfg["collection_failures"], vectors_config=models.VectorParams(size=20, distance=models.Distance.COSINE))
    sig_pts = []
    pid = 1
    for _, f in fails.iterrows():
        mtype = str(assets.loc[f["machine_id"], "machine_type"]) if f["machine_id"] in assets.index else "Unknown"
        for lead in [1, 3, 5]:
            t_cut = pd.Timestamp(f["failure_time"]) - pd.Timedelta(days=lead)
            sub = feats[(feats["machine_id"] == f["machine_id"]) & (feats["timestamp"] <= t_cut)]
            if sub.empty:
                continue
            vec = signature_vector(sub.sort_values("timestamp").iloc[-1])
            if sum(abs(v) for v in vec) < 1e-6:
                continue
            sig_pts.append(models.PointStruct(id=pid, vector=vec, payload={
                "event_id": str(f["event_id"]),
                "machine_id": str(f["machine_id"]),
                "machine_type": mtype,
                "component": str(f["component"]),
                "severity": str(f["severity"]),
                "failure_time": pd.Timestamp(f["failure_time"]).isoformat(),
                "failure_time_epoch": int(pd.Timestamp(f["failure_time"]).timestamp()),
                "lead_days": lead,
            }))
            pid += 1
    if sig_pts:
        client.upsert(collection_name=cfg["collection_failures"], points=sig_pts)
    return {"docs": len(points), "failure_signatures": len(sig_pts)}


# ensuring qdrant collections exist before querying
def _ensure_index():
    cfg = get_cfg()["rag"]
    names = {c.name for c in _qdrant().get_collections().collections}
    if cfg["collection_docs"] not in names or cfg["collection_failures"] not in names:
        build_index()


# searching knowledge docs filtered by equipment family
def search_docs(query, family=None, k=4):
    _ensure_index()
    cfg = get_cfg()["rag"]
    flt = None
    if family:
        flt = models.Filter(should=[
            models.FieldCondition(key="family", match=models.MatchValue(value=family)),
            models.FieldCondition(key="doc_type", match=models.MatchAny(any=["governance", "bulletin"])),
        ])
    hits = _qdrant().query_points(collection_name=cfg["collection_docs"], query=_embed(query), query_filter=flt, limit=k).points
    res = [dict(h.payload, score=round(float(h.score), 3)) for h in hits]
    if not any(d["doc_id"] == "PLANT-GOVERNANCE-001" for d in res):
        gov = next((d for d in load_docs() if d["doc_id"] == "PLANT-GOVERNANCE-001"), None)
        if gov:
            res.append(dict(gov, score=1.0))
    return res


# finding similar past failure signatures strictly before as_of
def find_similar(vec, as_of, k=2):
    _ensure_index()
    cfg = get_cfg()["rag"]
    cut = int(parse_ts(as_of).timestamp())
    flt = models.Filter(must=[models.FieldCondition(key="failure_time_epoch", range=models.Range(lt=cut))])
    hits = _qdrant().query_points(collection_name=cfg["collection_failures"], query=vec, query_filter=flt, limit=k).points
    return [dict(h.payload, score=round(float(h.score), 3)) for h in hits]


# verifying citations exist and no banned shutdown/approval phrases appear
def verify_diag(diag, valid_ids):
    if not diag.claims or BANNED_RE.search(diag.summary):
        return False
    for c in diag.claims:
        if not c.citations or BANNED_RE.search(c.text):
            return False
        for cid in c.citations:
            if cid not in valid_ids:
                return False
    return True


# building evidence, ranking causes, and calling gemini or template fallback
def diagnose(risk):
    items = []
    conflicts = []

    def add_ev(text):
        eid = f"E{len(items) + 1}"
        items.append((eid, text))
        return eid

    add_ev(f"{risk.machine_id} ({risk.machine_type}, {risk.criticality}) has 7d risk {risk.risk_h7:.0%} ({risk.alert_level}).")
    for r in risk.top_reasons[:3]:
        add_ev(r.text)
    add_ev(f"Sensor check: {risk.sensor_check.verdict} — {'; '.join(risk.sensor_check.evidence)}")

    hist = get_history(risk.machine_id, risk.as_of, days=7)
    vib_z = float(hist.iloc[-1].get("z_vibration_mm_s") or 0.0) if not hist.empty else 0.0

    # checking recent work orders and detecting contradicting tech notes
    for _, wo in get_work_orders(risk.machine_id, risk.as_of, days=90).tail(3).iterrows():
        wid = add_ev(f"{wo['record_id']} ({wo['record_type']}, {wo['component']}, {wo['status']})")
        obs = str(wo.get("technician_observation") or "").strip()
        if obs:
            nid = add_ev(f"Untrusted tech note: '{obs}'")
            if ("no unusual sound" in obs.lower() or "did not reproduce" in obs.lower()) and vib_z > 2.5:
                conflicts.append(f"Conflict: {nid} says '{obs}' while vibration is +{vib_z:.2f} sigma ({wid}).")

    # adding similar past failure examples before as_of
    if not hist.empty:
        for sf in find_similar(signature_vector(hist.iloc[-1]), risk.as_of, k=2):
            add_ev(f"Similar past event {sf['event_id']} ({sf['machine_type']} {sf['component']}) on {sf['failure_time'][:10]}.")

    docs = search_docs(f"{risk.machine_type} " + " ".join(r.text for r in risk.top_reasons[:3]), family=risk.machine_type, k=4)
    valid_ids = {eid for eid, _ in items} | {d["doc_id"] for d in docs}

    # scoring simple rule-based candidate causes
    scores = {"mechanical_wear": 0.4, "mounting_looseness": 0.2, "lubrication_gap": 0.2, "instrument_error": 0.1}
    if risk.sensor_check.verdict == "likely_sensor_issue":
        scores["instrument_error"] += 0.5
    elif risk.sensor_check.verdict == "likely_real_degradation":
        scores["mechanical_wear"] += 0.3
    causes = [CauseHypothesis(cause=k, score=round(min(v, 0.99), 2), supporting=["E1", "E2"]) for k, v in sorted(scores.items(), key=lambda kv: kv[1], reverse=True)]

    fam = risk.machine_type.upper()
    safety = [f"Follow site LOTO procedures (REF-{fam}-INSPECTION-AND-SAFETY).", "Advisory only: not a maintenance approval (PLANT-GOVERNANCE-001)."]

    api_key = os.getenv("GOOGLE_API_KEY", "").strip()
    if api_key and not is_safe_mode():
        try:
            from google import genai
            client = genai.Client(api_key=api_key)
            ev_txt = "\n".join(f"[{eid}] {txt}" for eid, txt in items)
            doc_txt = "\n".join(f"[{d['doc_id']}] {d['text']}" for d in docs)
            prompt = (
                "Use ONLY these facts and docs. Cite IDs on every claim. Never approve work or order shutdown.\n"
                f"FACTS:\n{ev_txt}\n\nDOCS:\n{doc_txt}\n\n"
                'Return JSON: {"summary": "...", "claims": [{"text": "...", "citations": ["E1"]}], "recommended_checks": ["..."]}'
            )
            resp = client.models.generate_content(model=get_cfg()["llm"]["model"], contents=prompt)
            raw = resp.text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
            parsed = json.loads(raw)
            diag = Diagnosis(
                machine_id=risk.machine_id, summary=parsed["summary"],
                claims=[Claim(**c) for c in parsed["claims"]], causes=causes, conflicts=conflicts,
                recommended_checks=parsed.get("recommended_checks", ["Perform authorized inspection."]),
                safety_notes=safety, generated_by="llm", verified=True,
            )
            if verify_diag(diag, valid_ids):
                return diag
        except Exception:
            pass

    top_c = causes[0].cause.replace("_", " ")
    ref_doc = f"REF-{fam}-TROUBLESHOOTING-GUIDANCE"
    cites2 = ["E2", ref_doc] if ref_doc in valid_ids else ["E2"]
    return Diagnosis(
        machine_id=risk.machine_id,
        summary=f"{risk.machine_id} ({risk.machine_type}, {risk.criticality}) shows {risk.alert_level} risk ({risk.risk_h7:.0%}); leading candidate is {top_c}.",
        claims=[Claim(text=items[0][1], citations=["E1"]), Claim(text=f"Sensor pattern points to {top_c}; confirm by physical inspection.", citations=cites2)],
        causes=causes,
        conflicts=conflicts,
        recommended_checks=["Review 14-day sensor chart vs expected band.", "Confirm with handheld/physical inspection before replacing parts."],
        safety_notes=safety,
        generated_by="template",
        verified=True,
    )


# answering engineering questions using live scores and retrieved kb docs
def ask_copilot(req):
    if req.machine_id:
        r = score_machine(req.machine_id, req.as_of)
        docs = search_docs(f"{r.machine_type} {req.question}", family=r.machine_type, k=3)
        facts = f"{r.machine_id} ({r.machine_type}, {r.plant}, {r.criticality}): 7d risk {r.risk_h7:.0%}, level={r.alert_level}, confidence={r.data_confidence:.0%}, sensor={r.sensor_check.verdict}."
    else:
        top = score_fleet(req.as_of)[:5]
        docs = search_docs(req.question, family=None, k=3)
        facts = "Top 5 risks: " + "; ".join(f"{x.machine_id} ({x.alert_level}, {x.risk_h7:.0%})" for x in top)

    cites = [d["doc_id"] for d in docs]
    api_key = os.getenv("GOOGLE_API_KEY", "").strip()
    if api_key and not is_safe_mode():
        try:
            from google import genai
            client = genai.Client(api_key=api_key)
            doc_txt = "\n".join(f"[{d['doc_id']}] {d['text']}" for d in docs)
            resp = client.models.generate_content(model=get_cfg()["llm"]["model"], contents=f"Answer concisely using only these facts/docs and cite IDs:\nQ: {req.question}\nFACTS: {facts}\nDOCS:\n{doc_txt}")
            return CopilotResponse(answer=resp.text.strip(), citations=cites)
        except Exception:
            pass

    hint = docs[0]["text"][:180].strip() if docs else ""
    return CopilotResponse(answer=f"{facts}\n\nGuidance [{cites[0] if cites else 'PLANT-GOVERNANCE-001'}]: {hint}", citations=cites)
