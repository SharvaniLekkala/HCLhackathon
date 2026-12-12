import { useEffect, useState } from 'react'

const API_BASE = import.meta.env.VITE_API_URL || ''

async function apiFetch(path, opts = {}) {
  const res = await fetch(`${API_BASE}${path}`, {
    headers: { 'Content-Type': 'application/json' },
    ...opts,
  })
  const data = await res.json()
  if (!res.ok) {
    const detail = Array.isArray(data.detail) ? data.detail.map((item) => item.msg).join('; ') : data.detail
    throw new Error(detail || 'Request failed')
  }
  return data
}

function SensorChart({ history, sensor = 'vibration_mm_s' }) {
  const pts = history.filter((r) => r[sensor] !== null && r[`expected_${sensor}`] !== null)
  if (pts.length < 2) return <p>Not enough sensor points for chart.</p>

  const w = 720, h = 210, pad = 34
  const vals = pts.flatMap((r) => [
    r[sensor],
    r[`expected_${sensor}`] + 2 * (r[`scale_${sensor}`] || 0),
    r[`expected_${sensor}`] - 2 * (r[`scale_${sensor}`] || 0),
  ])
  const minY = Math.min(...vals) * 0.95
  const maxY = Math.max(...vals) * 1.05 || 1
  const sx = (i) => pad + (i / (pts.length - 1)) * (w - 2 * pad)
  const sy = (v) => h - pad - ((v - minY) / (maxY - minY)) * (h - 2 * pad)

  const bandTop = pts.map((r, i) => `${sx(i)},${sy(r[`expected_${sensor}`] + 2 * (r[`scale_${sensor}`] || 0))}`)
  const bandBot = [...pts].reverse().map((r, ri) => {
    const i = pts.length - 1 - ri
    return `${sx(i)},${sy(r[`expected_${sensor}`] - 2 * (r[`scale_${sensor}`] || 0))}`
  })
  const expLine = pts.map((r, i) => `${sx(i)},${sy(r[`expected_${sensor}`])}`).join(' ')
  const obsLine = pts.map((r, i) => `${sx(i)},${sy(r[sensor])}`).join(' ')

  return (
    <svg viewBox={`0 0 ${w} ${h}`} style={{ width: '100%', maxWidth: 760, background: '#f8fafc', borderRadius: 8 }}>
      <polygon points={[...bandTop, ...bandBot].join(' ')} fill="rgba(37, 99, 235, 0.14)" />
      <polyline fill="none" stroke="#64748b" strokeWidth="1.5" strokeDasharray="4 4" points={expLine} />
      <polyline fill="none" stroke="#dc2626" strokeWidth="2.2" points={obsLine} />
      <text x={pad} y={18} fontSize="11" fill="#334155">
        {sensor} (red) vs expected ± 2·MAD band (blue/dashed) | {pts[0].timestamp.slice(0, 10)} → {pts[pts.length - 1].timestamp.slice(0, 10)}
      </text>
    </svg>
  )
}

export default function App() {
  const [asOf, setAsOf] = useState('2026-09-21T12:00')
  const [tab, setTab] = useState('fleet')
  const [fleet, setFleet] = useState([])
  const [plantFilter, setPlantFilter] = useState('All')
  const [typeFilter, setTypeFilter] = useState('All')
  const [selectedId, setSelectedId] = useState('M-068')
  const [machineData, setMachineData] = useState(null)
  const [cycle, setCycle] = useState(null)
  const [whatIfRes, setWhatIfRes] = useState(null)
  const [cases, setCases] = useState([])
  const [role, setRole] = useState('manager')
  const [user, setUser] = useState('anita.mgr')
  const [reasonCode, setReasonCode] = useState('verified_inspection')
  const [question, setQuestion] = useState('Why is M-068 flagged and what does governance require?')
  const [copilotAns, setCopilotAns] = useState(null)
  const [health, setHealth] = useState(null)
  const [audit, setAudit] = useState(null)
  const [busy, setBusy] = useState(false)
  const [msg, setMsg] = useState('')

  async function refreshAll(targetStamp, signal) {
    setBusy(true)
    setMsg('')
    try {
      const stamp = encodeURIComponent(targetStamp)
      const [fl, cy, dh] = await Promise.all([
        apiFetch(`/api/fleet?as_of=${stamp}`, { signal }),
        apiFetch(`/api/cycle/latest?as_of=${stamp}`, { signal }),
        apiFetch(`/api/data-health?as_of=${stamp}`, { signal }),
      ])
      // The cycle may create cases: read approvals and audit after it completes.
      const [cs, au, md] = await Promise.all([
        apiFetch(`/api/cases?as_of=${stamp}`, { signal }),
        apiFetch('/api/audit', { signal }),
        selectedId ? apiFetch(`/api/machines/${selectedId}?as_of=${stamp}`, { signal }) : null,
      ])
      if (signal.aborted) return
      setFleet(fl)
      setCycle(cy)
      setCases(cs)
      setHealth(dh)
      setAudit(au)
      setMachineData(md)
    } catch (e) {
      if (!signal.aborted) setMsg(e.message)
    } finally {
      if (!signal.aborted) setBusy(false)
    }
  }

  useEffect(() => {
    const controller = new AbortController()
    setFleet([])
    setCycle(null)
    setCases([])
    setMachineData(null)
    setHealth(null)
    setAudit(null)
    setWhatIfRes(null)
    setCopilotAns(null)
    refreshAll(asOf, controller.signal)
    return () => controller.abort()
  }, [asOf])

  async function openMachine(mid) {
    setSelectedId(mid)
    setTab('machine')
    try {
      setMachineData(await apiFetch(`/api/machines/${mid}?as_of=${encodeURIComponent(asOf)}`))
    } catch (e) {
      setMsg(e.message)
    }
  }

  async function handleRunCycle() {
    setBusy(true)
    try {
      const cy = await apiFetch(`/api/cycle?as_of=${encodeURIComponent(asOf)}`, { method: 'POST' })
      setCycle(cy)
      setCases(await apiFetch(`/api/cases?as_of=${encodeURIComponent(asOf)}`))
      setAudit(await apiFetch('/api/audit'))
      setWhatIfRes(null)
      setMsg(`Cycle completed at ${asOf}: ${cy.cases.length} cases available for review.`)
    } catch (e) {
      setMsg(e.message)
    } finally {
      setBusy(false)
    }
  }

  async function handleWhatIf(scenario) {
    setBusy(true)
    try {
      setWhatIfRes(await apiFetch(`/api/whatif?as_of=${encodeURIComponent(asOf)}`, { method: 'POST', body: JSON.stringify(scenario) }))
    } catch (e) {
      setMsg(e.message)
    } finally {
      setBusy(false)
    }
  }

  async function handleDecision(caseId, decision) {
    setBusy(true)
    setMsg('')
    try {
      await apiFetch(`/api/cases/${caseId}/decision`, {
        method: 'POST',
        body: JSON.stringify({ decision, user, role, reason_code: reasonCode, note: `${decision} via UI` }),
      })
      setCases(await apiFetch(`/api/cases?as_of=${encodeURIComponent(asOf)}`))
      setAudit(await apiFetch('/api/audit'))
    } catch (e) {
      setMsg(`Governance check: ${e.message}`)
    } finally {
      setBusy(false)
    }
  }

  async function handleAsk(e) {
    e.preventDefault()
    setBusy(true)
    try {
      const res = await apiFetch('/api/copilot', {
        method: 'POST',
        body: JSON.stringify({ question, as_of: asOf, machine_id: selectedId || null }),
      })
      setCopilotAns(res)
    } catch (err) {
      setMsg(err.message)
    } finally {
      setBusy(false)
    }
  }

  const filteredFleet = fleet.filter(
    (r) => (plantFilter === 'All' || r.plant === plantFilter) && (typeFilter === 'All' || r.machine_type === typeFilter)
  )
  const displayedPlan = whatIfRes?.plan || cycle?.plan

  return (
    <div>
      <header>
        <div>
          <h1>Intelligent Factory Reliability</h1>
          <small style={{ color: '#94a3b8' }}>Time-Travel Predictive Maintenance & Human-in-the-Loop Governance</small>
        </div>
        <div className="clock-bar">
          <label style={{ fontSize: 12 }}>Replay Clock (IST):</label>
          <input type="datetime-local" value={asOf} onChange={(e) => setAsOf(e.target.value)} disabled={busy} />
          <button className="secondary" disabled={busy} onClick={() => setAsOf('2026-09-21T12:00')}>Sep 21 (4d pre-fail)</button>
          <button className="secondary" disabled={busy} onClick={() => setAsOf('2026-09-25T18:00')}>Sep 25 (fail day)</button>
          <button onClick={handleRunCycle} disabled={busy}>{busy ? 'Working...' : 'Run Cycle'}</button>
        </div>
      </header>

      <nav>
        {['fleet', 'machine', 'plan', 'approvals', 'copilot', 'health'].map((t) => (
          <button key={t} className={tab === t ? 'active' : ''} onClick={() => setTab(t)}>
            {t === 'fleet' && `Fleet Board (${fleet.length})`}
            {t === 'machine' && `Machine (${selectedId})`}
            {t === 'plan' && 'Plan & What-If'}
            {t === 'approvals' && `Approvals (${cases.filter((c) => c.status === 'pending_approval').length})`}
            {t === 'copilot' && 'Copilot'}
            {t === 'health' && 'Data Health & Audit'}
          </button>
        ))}
      </nav>

      <main>
        {msg && <div className="warn-box">{msg}</div>}

        {tab === 'fleet' && (
          <div className="card">
            <div className="row-flex" style={{ justifyContent: 'space-between', marginBottom: 12 }}>
              <h2 style={{ margin: 0 }}>Fleet Risk Board @ {asOf}</h2>
              <div className="row-flex">
                <select value={plantFilter} onChange={(e) => setPlantFilter(e.target.value)}>
                  {['All', 'Chennai', 'Pune', 'Bengaluru'].map((p) => <option key={p}>{p}</option>)}
                </select>
                <select value={typeFilter} onChange={(e) => setTypeFilter(e.target.value)}>
                  {['All', 'CNC', 'Pump', 'Motor', 'Compressor', 'Conveyor'].map((p) => <option key={p}>{p}</option>)}
                </select>
              </div>
            </div>
            <table>
              <thead>
                <tr>
                  <th>Machine</th><th>Plant / Family</th><th>Crit</th><th>7d Risk (Range)</th>
                  <th>Alert</th><th>Lead Band</th><th>Confidence</th><th>Sensor Check</th>
                </tr>
              </thead>
              <tbody>
                {filteredFleet.map((r) => (
                  <tr key={r.machine_id} className="clickable" onClick={() => openMachine(r.machine_id)}>
                    <td><b>{r.machine_id}</b></td>
                    <td>{r.plant} · {r.machine_type}</td>
                    <td>{r.criticality}</td>
                    <td><b>{(r.risk_h7 * 100).toFixed(0)}%</b> <small>({(r.risk_h7_low * 100).toFixed(0)}–{(r.risk_h7_high * 100).toFixed(0)}%)</small></td>
                    <td><span className={`badge badge-${r.alert_level}`}>{r.alert_level}</span></td>
                    <td>{r.lead_time_band}</td>
                    <td>{(r.data_confidence * 100).toFixed(0)}%</td>
                    <td><span className="badge badge-info">{r.sensor_check.verdict}</span></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}

        {tab === 'machine' && machineData && (
          <div>
            <div className="card">
              <div className="row-flex" style={{ justifyContent: 'space-between' }}>
                <h2 style={{ margin: 0 }}>{machineData.risk.machine_id} — {machineData.risk.plant} {machineData.risk.machine_type} ({machineData.risk.criticality})</h2>
                <span className={`badge badge-${machineData.risk.alert_level}`}>{machineData.risk.alert_level} · 7d Risk {(machineData.risk.risk_h7 * 100).toFixed(0)}%</span>
              </div>
              <p style={{ color: '#475569', fontSize: 13 }}>
                Model: <code>{machineData.risk.model_version}</code> · Data Confidence: <b>{(machineData.risk.data_confidence * 100).toFixed(0)}%</b> · Sensor Check: <b>{machineData.risk.sensor_check.verdict}</b>
              </p>
              <SensorChart history={machineData.history} sensor="vibration_mm_s" />
              <div style={{ marginTop: 12 }}>
                <SensorChart history={machineData.history} sensor="temperature_c" />
              </div>
            </div>

            <div className="card">
              <h3>Top Risk Drivers (Model Features, Not Proven Root Cause)</h3>
              <ul>
                {machineData.risk.top_reasons.map((rs, i) => (
                  <li key={i}>{rs.text} <small style={{ color: '#64748b' }}>(SHAP {rs.contribution >= 0 ? '+' : ''}{rs.contribution})</small></li>
                ))}
              </ul>
              <h3>Work Orders (90d) & Historical Failures</h3>
              {machineData.work_orders.map((w) => (
                <div key={w.record_id} style={{ fontSize: 13, padding: '6px 0', borderBottom: '1px solid #f1f5f9' }}>
                  <b>{w.record_id}</b> ({w.record_type}, {w.component}, {w.status}) — {w.event_timestamp.slice(0, 10)}
                  <span className="badge badge-warn" style={{ marginLeft: 8 }}>UNTRUSTED TECH NOTE</span> {w.technician_observation}
                </div>
              ))}
            </div>
          </div>
        )}

        {tab === 'plan' && cycle && (
          <div>
            <div className="card">
              <h2 style={{ marginTop: 0 }}>Shift Decision Summary</h2>
              <p>{cycle.summary}</p>
              <div className="row-flex">
                <button disabled={busy} onClick={() => handleWhatIf({ kind: 'spare_delayed', target: 'bearing_kit', value: 3 })}>What-If: Bearing Kit Delayed 3d</button>
                <button disabled={busy} onClick={() => handleWhatIf({ kind: 'technician_absent', target: 'T-001', value: 1 })}>What-If: Tech T-001 Absent</button>
                <button disabled={busy} onClick={() => handleWhatIf({ kind: 'demand_up', target: null, value: 30 })}>What-If: Demand +30%</button>
                <button disabled={busy} onClick={() => handleWhatIf({ kind: 'machine_offline', target: 'M-068', value: 1 })}>What-If: M-068 Offline</button>
              </div>
              {whatIfRes && (
                <div className="warn-box">
                  <b>What-If ({whatIfRes.scenario.kind})</b> · Extra Expected Loss: ₹{(whatIfRes.extra_expected_loss_inr / 1e5).toFixed(2)} lakh
                  <ul>{whatIfRes.changes.slice(0, 8).map((c, i) => <li key={i}>{c}</li>)}</ul>
                </div>
              )}
            </div>

            <div className="card">
              <h3>Maintenance Plan ({displayedPlan.scenario}, {displayedPlan.solver}) · Avoids ₹{(displayedPlan.total_expected_loss_avoided_inr / 1e5).toFixed(1)} lakh</h3>
              <table>
                <thead><tr><th>Machine</th><th>Action</th><th>Status</th><th>Slot / Tech</th><th>Notes / Risk of Waiting</th></tr></thead>
                <tbody>
                  {displayedPlan.items.map((it, idx) => (
                    <tr key={idx}>
                      <td><b>{it.machine_id}</b></td>
                      <td>{it.action}</td>
                      <td><span className="badge badge-info">{it.status}</span></td>
                      <td>{it.technician_id ? `Day ${it.day} Shift ${it.shift} · ${it.technician_id}` : '—'}</td>
                      <td style={{ fontSize: 12 }}>{it.reason} {it.risk_of_waiting && <div style={{ color: '#b91c1c' }}>{it.risk_of_waiting}</div>}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}

        {tab === 'approvals' && (
          <div>
            <div className="card row-flex">
              <b>Acting User:</b>
              <input value={user} onChange={(e) => setUser(e.target.value)} style={{ width: 130 }} />
              <select value={role} onChange={(e) => setRole(e.target.value)}>
                <option value="operator">operator (blocked)</option>
                <option value="planner">planner</option>
                <option value="manager">manager</option>
                <option value="admin">admin</option>
              </select>
              <b>Reason Code:</b>
              <input value={reasonCode} onChange={(e) => setReasonCode(e.target.value)} style={{ width: 170 }} />
            </div>

            {cases.map((c) => (
              <div className="card" key={c.case_id}>
                <div className="row-flex" style={{ justifyContent: 'space-between' }}>
                  <h3 style={{ margin: 0 }}>{c.case_id} · {c.machine_id} ({c.risk.criticality} {c.risk.machine_type})</h3>
                  <span className="badge badge-info">{c.status} · Approvals {(c.approvals || []).length}/{c.approvals_needed} (needs {c.required_role})</span>
                </div>
                {c.diagnosis && (
                  <div style={{ marginTop: 8, fontSize: 13 }}>
                    <p><b>Diagnosis ({c.diagnosis.generated_by}):</b> {c.diagnosis.summary}</p>
                    {c.diagnosis.claims.map((cl, i) => (
                      <div key={i}>• {cl.text} {cl.citations.map((cid) => <span key={cid} className="cite">{cid}</span>)}</div>
                    ))}
                    {c.diagnosis.conflicts.length > 0 && (
                      <div className="warn-box">{c.diagnosis.conflicts.join(' | ')}</div>
                    )}
                    <small style={{ color: '#64748b' }}>{c.diagnosis.safety_notes.join(' · ')}</small>
                  </div>
                )}
                <div className="row-flex" style={{ marginTop: 12 }}>
                  <button className="success" disabled={busy || c.status !== 'pending_approval'} onClick={() => handleDecision(c.case_id, 'approve')}>Approve</button>
                  <button className="secondary" disabled={busy || c.status !== 'pending_approval'} onClick={() => handleDecision(c.case_id, 'edit')}>Edit</button>
                  <button className="danger" disabled={busy || c.status !== 'pending_approval'} onClick={() => handleDecision(c.case_id, 'reject')}>Reject</button>
                </div>
              </div>
            ))}
          </div>
        )}

        {tab === 'copilot' && (
          <div className="card">
            <h2 style={{ marginTop: 0 }}>Engineering Copilot (Evidence-Cited)</h2>
            <form onSubmit={handleAsk} className="row-flex">
              <input value={selectedId} onChange={(e) => setSelectedId(e.target.value)} placeholder="Machine ID (optional)" style={{ width: 120 }} />
              <input value={question} onChange={(e) => setQuestion(e.target.value)} style={{ flex: 1, minWidth: 260 }} />
              <button type="submit" disabled={busy}>Ask Copilot</button>
            </form>
            {copilotAns && (
              <div style={{ marginTop: 16, padding: 14, background: '#f8fafc', borderRadius: 8 }}>
                <p style={{ whiteSpace: 'pre-wrap', marginTop: 0 }}>{copilotAns.answer}</p>
                <div>Citations: {copilotAns.citations.map((c) => <span key={c} className="cite">{c}</span>)}</div>
              </div>
            )}
          </div>
        )}

        {tab === 'health' && (
          <div>
            {health && (
              <div className="grid-4">
                <div className="stat"><div className="label">Total Readings</div><div className="val">{health.total_readings}</div></div>
                <div className="stat"><div className="label">Sensor Gaps</div><div className="val">{health.gap_count} ({health.gap_pct}%)</div></div>
                <div className="stat"><div className="label">Stale Open WOs (&gt;49d)</div><div className="val">{health.stale_wo_count} / {health.open_wo_count}</div></div>
                <div className="stat"><div className="label">Mean Data Confidence</div><div className="val">{(health.mean_data_confidence * 100).toFixed(1)}%</div></div>
              </div>
            )}
            {audit && (
              <div className="card">
                <div className="row-flex" style={{ justifyContent: 'space-between' }}>
                  <h3 style={{ margin: 0 }}>Tamper-Evident Audit Log</h3>
                  <span className={`badge ${audit.chain_valid ? 'badge-Normal' : 'badge-Urgent'}`}>
                    {audit.chain_valid ? 'SHA-256 Chain Valid' : 'Chain Tampered!'}
                  </span>
                </div>
                <table style={{ marginTop: 10 }}>
                  <thead><tr><th>ID</th><th>Time</th><th>Actor</th><th>Event</th><th>Hash</th></tr></thead>
                  <tbody>
                    {audit.entries.map((e) => (
                      <tr key={e.id}>
                        <td>{e.id}</td><td>{e.at.slice(0, 19)}</td><td>{e.actor}</td><td>{e.event}</td>
                        <td><code style={{ fontSize: 11 }}>{e.hash.slice(0, 16)}...</code></td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        )}
      </main>
    </div>
  )
}
