import { Fragment, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Choice, NamePick, thisMonth, today } from "../components/Pick";
import { api, ApiError, fmtDuration, post } from "../api";
import { CompareBars, LossChart } from "../components/Charts";

// Learning: which reviewed images can teach a model, frozen dataset versions, training a new vehicle detector on this
// computer, evaluation of a model on them, and the operator's promotion of a model to production use. Nothing is
// promoted on its own.

const pct = (v: number | null | undefined) => (v == null ? "–" : `${(v * 100).toFixed(1)}%`);
const num = (v: number | null | undefined, d = 2) => (v == null ? "–" : v.toFixed(d));

type Ref = { mission_id: string; dataset_id: number };
const refKey = (r: Ref) => `${r.mission_id}:${r.dataset_id}`;
type Act = (fn: () => Promise<any>, ok?: (r: any) => string) => Promise<void>;

/** The dataset versions chosen by default: the newest of this mission, plus the data of rounds that did not improve. */
function defaultRefs(s: any, missionId: string): Ref[] {
  const out: Ref[] = [...(s.carry_over?.datasets ?? [])];
  const newest = s.datasets[0];
  if (newest && !out.some((r) => r.mission_id === missionId && r.dataset_id === newest.id)) out.push({ mission_id: missionId, dataset_id: newest.id });
  return out;
}

function dsLabel(s: any, missionId: string, r: Ref): string {
  const d = (s.all_datasets as any[]).find((x) => x.mission_id === r.mission_id && x.id === r.dataset_id);
  if (!d) return `${r.mission_id === missionId ? "" : "another mission: "}#${r.dataset_id}`;
  return r.mission_id === missionId ? `${d.id}: ${d.name}` : `${d.mission} · ${d.id}: ${d.name}`;
}

/** Choose one or more dataset versions, from this mission or any other still-image mission. */
function DatasetPicker({ s, missionId, value, onChange, split = "train", label = "Dataset versions" }: {
  s: any; missionId: string; value: Ref[]; onChange: (v: Ref[]) => void; split?: string; label?: string;
}) {
  const [open, setOpen] = useState(false);
  const box = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!open) return;
    const close = (e: MouseEvent) => { if (box.current && !box.current.contains(e.target as Node)) setOpen(false); };
    document.addEventListener("mousedown", close);
    return () => document.removeEventListener("mousedown", close);
  }, [open]);
  const groups = useMemo(() => {
    const g = new Map<string, { name: string; items: any[] }>();
    for (const d of s.all_datasets as any[]) {
      const k = d.mission_id;
      const kind = d.input_type === "video" ? "video" : "still images";
      if (!g.has(k)) g.set(k, { name: `${k === missionId ? "This mission" : d.mission} · ${kind}`, items: [] });
      g.get(k)!.items.push(d);
    }
    return [...g.entries()];
  }, [s.all_datasets, missionId]);
  const keys = new Set(value.map(refKey));
  const toggle = (r: Ref) => onChange(keys.has(refKey(r)) ? value.filter((x) => refKey(x) !== refKey(r)) : [...value, r]);
  const summary = value.length === 0 ? `${label}…` : value.length === 1 ? dsLabel(s, missionId, value[0]) : `${value.length} dataset versions`;
  return (
    <div className="dspick" ref={box}>
      <button aria-haspopup="listbox" aria-expanded={open} onClick={() => setOpen(!open)} title={value.map((r) => dsLabel(s, missionId, r)).join("\n")}>
        {summary} <span aria-hidden>▾</span></button>
      {open && <div className="dspick-menu" role="listbox" aria-multiselectable aria-label={label}>
        {groups.length === 0 && <div className="muted" style={{ padding: 6 }}>No dataset versions yet. Freeze one in step 1, Prepare the data.</div>}
        {groups.map(([mid, g]) => <div key={mid}>
          <h4>{g.name}</h4>
          {g.items.map((d) => {
            const r = { mission_id: mid, dataset_id: d.id };
            const sp = d.stats?.splits?.[split];
            return <label key={refKey(r)}>
              <input type="checkbox" checked={keys.has(refKey(r))} onChange={() => toggle(r)} />
              <span><span className="bidi">{d.id}: {d.name}</span>
                <small>{d.stats?.images ?? 0} images · {sp?.images ?? 0} {split === "val" ? "validation" : split} · by {d.author}, {d.created_at?.slice(0, 10)}</small></span>
            </label>;
          })}
        </div>)}
        <p className="muted small" style={{ margin: "8px 6px 2px", fontSize: 12 }}>Chosen versions are used together. An image in a test set in
          any of them stays in test, and identical images count once.</p>
      </div>}
    </div>
  );
}

/** A learning job of this mission (SAM labelling while freezing, evaluating, comparing detectors) with its progress
 *  and Pause, Continue and Stop: every long action can be held or stopped, not only training. */
function LearnJobBar({ job, missionId, after }: { job: any; missionId: string; after: () => void }) {
  const [err, setErr] = useState<string | null>(null);
  if (!job || !["teach", "evaluate", "benchmark"].includes(job.kind) || !["running", "paused"].includes(job.state)) return null;
  const what = job.kind === "teach" ? "Freezing a dataset version (SAM 3.1 labelling)" : job.kind === "evaluate" ? "Evaluating a model" : "Comparing detectors";
  const pctDone = job.total ? Math.round((100 * job.done) / job.total) : 0;
  const control = async (a: string) => { setErr(null); try { await post(`/missions/${missionId}/job/${a}`); after(); } catch (e) { setErr((e as ApiError).message); } };
  return (
    <div className="card jobbar">
      <div className="row" style={{ justifyContent: "space-between" }}>
        <b>{what}{job.state === "paused" ? ": paused" : `: ${job.stage}`}</b>
        {job.total > 0 && <span className="muted">{job.done} of {job.total} · elapsed {fmtDuration(job.elapsed_s)}{job.eta_s != null ? ` · about ${fmtDuration(job.eta_s)} left` : ""}</span>}
      </div>
      <div className="progress" style={{ margin: "6px 0" }}><div style={{ width: `${pctDone}%` }} /></div>
      <div className="row" style={{ gap: 8 }}>
        {job.state === "running" && <button onClick={() => control("pause")}>Pause</button>}
        {job.state === "paused" && <button className="primary" onClick={() => control("resume")}>Continue</button>}
        <button className="danger" onClick={() => {
          if (window.confirm(job.kind === "teach" ? "Stop? No dataset version is frozen; labels SAM 3.1 already made are kept for next time." : "Stop? Nothing from this run is kept."))
            control("cancel");
        }}>Stop</button>
        <span className="muted">{job.kind === "teach" && job.stage?.startsWith("loading") ? "Stop takes effect as soon as SAM 3.1 has loaded." : ""}</span>
      </div>
      {err && <div className="msg err">{err}</div>}
    </div>
  );
}

/** Put a saved model (or a new one, saved first) to use in the missions the operator ticks, stills and video alike. */
function UseInMissions({ s, act, model, onDone }: {
  s: any; act: Act; model: { saved?: string; name?: string; version?: string; saveAs?: string; evaluationId?: number | null; missionId?: string };
  onDone: (applied: boolean) => void;
}) {
  const ms: any[] = s.missions ?? [];
  const [pick, setPick] = useState<string[]>([]);
  const [saveAs, setSaveAs] = useState(model.saveAs ?? "");
  const toggle = (id: string) => setPick((p) => (p.includes(id) ? p.filter((x) => x !== id) : [...p, id]));
  const apply = () => act(async () => {
    let name = model.saved;
    if (!name) {
      name = saveAs.trim();
      await post("/models/saved", { name, description: "Trained on the Training page.", model_name: model.name, model_version: model.version,
        mission_id: model.evaluationId ? model.missionId : null, evaluation_id: model.evaluationId ?? null });
    }
    const r = await post("/models/saved/use", { saved: name, missions: pick });
    onDone(true);
    return r;
  }, (r) => `“${r.saved}” is now used by ${r.updated.length ? r.updated.join(", ") : "no mission"}.`
    + (r.busy.length ? ` Not changed while processing: ${r.busy.join(", ")}; try again when it ends.` : ""));
  return (
    <div className="card" style={{ marginTop: 8 }}>
      <h3 style={{ marginTop: 0 }}>Use in missions</h3>
      {!model.saved && <label style={{ display: "grid", gap: 4, maxWidth: 520 }}>Save it as
        <input value={saveAs} onChange={(e) => setSaveAs(e.target.value)} placeholder="A name of your own" style={{ width: "100%" }} /></label>}
      {ms.length === 0 ? <p className="muted">There are no missions to use it in yet.</p> : (
        <div className="usegrid">{ms.map((x) => (
          <label key={x.id} className={x.busy ? "muted" : ""}>
            <input type="checkbox" checked={pick.includes(x.id)} disabled={x.busy} onChange={() => toggle(x.id)} />
            <span><span className="bidi">{x.name}</span> <span className="badge">{x.input_type === "video" ? "video" : "stills"}</span>
              <small>{x.busy ? "processing now" : `uses ${x.vehicle_model ? `“${x.vehicle_model}”` : "the model in production use"}`}</small></span>
          </label>))}</div>)}
      <div className="row" style={{ marginTop: 8, gap: 8 }}>
        <button className="primary" disabled={!pick.length || (!model.saved && !saveAs.trim())} onClick={apply}>Use in {pick.length || ""} chosen mission{pick.length === 1 ? "" : "s"}</button>
        <button onClick={() => onDone(false)}>Cancel</button>
        <span className="muted">Missions you do not tick keep their model.</span>
      </div>
    </div>
  );
}

const STEPS: [string, string][] = [["Prepare the data", "What your reviews can teach; freeze a dataset version"],
  ["Train", "Train a detector on a version; earlier rounds"], ["Compare and put into use", "Evaluate, compare detectors, save, promote"]];

const RATIOS: [string, string][] = [["70/15/15", "70 / 15 / 15"], ["80/10/10", "80 / 10 / 10"], ["60/20/20", "60 / 20 / 20"],
  ["70/20/10", "70 / 20 / 10"], ["75/15/10", "75 / 15 / 10"], ["50/25/25", "50 / 25 / 25"]];
const BLOCK_DAYS: [number, string][] = [[1, "1 day"], [2, "2 days"], [3, "3 days"], [7, "1 week"], [14, "2 weeks"], [30, "30 days"], [90, "90 days"]];
const TEACHERS: [string, string][] = [["none", "Your reviews only"], ["sam3", "Your reviews, and SAM 3.1 on everything else"]];
const EPOCHS = [5, 10, 20, 30, 50, 75, 100, 150, 200, 300];

export default function LearningTab({ missionId, job, reload, dataFrom }: { missionId: string; job: any; reload: () => void; dataFrom?: string }) {
  const [s, setS] = useState<any>(null);
  const [msg, setMsg] = useState<{ kind: string; text: string } | null>(null);
  const [evalRefs, setEvalRefs] = useState<Ref[] | null>(null);
  const [evalSplit, setEvalSplit] = useState("test");
  const [evalModel, setEvalModel] = useState("");
  const [open, setOpen] = useState<number | null>(null);
  const [cmp, setCmp] = useState<{ cur: number | null; prev: number | null }>({ cur: null, prev: null });
  const [step, setStep] = useState<number | null>(dataFrom ? 0 : null);   // null: the first step not done yet
  // The mission whose data is frozen in step 1. Freezing stays a mission's own data; the Training page only chooses it.
  const [dataMission, setDataMission] = useState<string>(dataFrom ?? "");

  const load = useCallback(async () => setS(await api(`/missions/${missionId}/learning`)), [missionId]);
  useEffect(() => { load(); }, [load]);
  useEffect(() => { if (dataFrom) { setDataMission(dataFrom); setStep(0); } }, [dataFrom]);
  // The Training page (no mission) gets its own job with the page's figures; a mission's comes from the mission page.
  if (s?.workspace) job = s.job;
  const wsActive = !!s?.workspace && !!s.job && ["running", "paused"].includes(s.job.state);
  useEffect(() => {
    if (!wsActive) return;
    const t = setInterval(() => { load().catch(() => undefined); }, 1500);
    return () => clearInterval(t);
  }, [wsActive, load]);
  // While a model trains (or the computer is still being checked), refresh the page's figures.
  const tj = s?.training?.job;
  const training = tj && ["running", "paused"].includes(tj.state);
  const checking = s?.training?.state === "checking";
  useEffect(() => {
    if (!training && !checking) return;
    const t = setInterval(() => { load().catch(() => undefined); }, training ? 3000 : 1500);
    return () => clearInterval(t);
  }, [training, checking, load]);
  const trainState = tj?.state;
  useEffect(() => { if (trainState && !["running", "paused"].includes(trainState)) reload(); }, [trainState, reload]);
  const evaluating = job?.kind === "evaluate" && ["running", "paused"].includes(job.state);
  useEffect(() => {
    if (job?.kind !== "evaluate" || evaluating) return;
    load();
    setMsg((m) => (m?.text === "Evaluation started." ? (job.state === "finished" ? { kind: "ok", text: "Evaluation finished." }
      : { kind: "err", text: `Evaluation ${job.state}${job.error ? `: ${job.error}` : ""}.` }) : m));
  }, [job?.state, job?.kind, evaluating, load]);

  const act = async (fn: () => Promise<any>, ok?: (r: any) => string) => {
    setMsg(null);
    try { const r = await fn(); if (ok) setMsg({ kind: "ok", text: ok(r) }); await load(); reload(); }
    catch (e) { setMsg({ kind: "err", text: (e as ApiError).message }); }
  };

  if (!s) return <div className="muted">Loading…</div>;
  const prod = s.production;
  const done = [s.all_datasets.length > 0, (s.training_runs?.length ?? 0) > 0, s.evaluations.some((x: any) => x.state === "completed")];
  const firstOpen = done.findIndex((d) => !d);
  const cur = step ?? (firstOpen < 0 ? 2 : firstOpen);
  const eRefs = evalRefs ?? defaultRefs(s, missionId);
  const savedByPack = new Map<string, any>((s.saved_models as any[]).map((x) => [`${x.model_name}/${x.model_version}`, x]));
  const modelLabel = (md: any) => { const sv = savedByPack.get(`${md?.name}/${md?.version}`); return sv ? `${sv.name} (${md.name} ${md.version})` : `${md?.name ?? "?"} ${md?.version ?? ""}`; };
  const dataLabel = (ev: any) => (ev.sources as Ref[]).map((r) => dsLabel(s, missionId, r)).join(" + ");
  const missions: any[] = s.missions ?? [];
  return (
    <div className="grid" style={{ gap: 10 }}>
      <div className="runmode-line">
        <span>Still images and video together, from as many missions as you like. Nothing here changes a mission until you
          choose it. Each mission's run mode (manual or full auto) is in its setup.</span>
      </div>
      {/* Three steps in the order they are done (Nielsen #5: a later step says what it needs first, instead of a
          button that fails). Each tab shows only its own panels, so the page no longer scrolls through eight. */}
      <ol className="learn-steps" role="tablist" aria-label="Learning steps">
        {STEPS.map(([title, hint], i) => (
          <li key={title} role="presentation">
            <button role="tab" aria-selected={cur === i} className={`${cur === i ? "on" : ""}${done[i] ? " done" : ""}`} onClick={() => setStep(i)}>
              <span className="n" aria-hidden="true">{done[i] ? "✓" : i + 1}</span>
              <span><b>{title}</b><small>{hint}</small></span>
            </button>
          </li>))}
      </ol>
      {msg && <div className={`msg ${msg.kind}`}>{msg.text}</div>}
      <LearnJobBar job={job} missionId={missionId} after={() => { load(); reload(); }} />
      {cur > 0 && s.all_datasets.length === 0 && <div className="msg warn">No mission has a dataset version yet: training and
        comparing use one. <button className="linkish" onClick={() => setStep(0)}>Freeze one in step 1</button></div>}
      {cur === 0 && <>
        <div className="card">
          <div className="row">
            <label>Mission
              <select value={dataMission} onChange={(ev) => setDataMission(ev.target.value)} style={{ minWidth: 260 }}>
                <option value="">Choose the mission whose reviews to freeze…</option>
                {missions.map((x) => <option key={x.id} value={x.id}>{x.name} ({x.input_type === "video" ? "video" : "still images"})</option>)}
              </select>
            </label>
            <span className="muted">A dataset version freezes one mission's reviewed images or recordings. Train on versions of
              several missions together in step 2.</span>
          </div>
          {missions.length === 0 && <p className="muted" style={{ marginBottom: 0 }}>There are no missions with vehicles to learn from yet.</p>}
        </div>
        {dataMission && <MissionData key={dataMission} missionId={dataMission} after={load} />}
      </>}
      {cur === 1 && <>
      <TrainCard missionId={missionId} s={s} act={act} />
      <RoundsCard s={s} missionId={missionId} act={act} modelLabel={modelLabel} dataLabel={(r: Ref[]) => r.map((x) => dsLabel(s, missionId, x)).join(" + ")} />
      </>}

      {cur === 2 && <>
      <div className="card">
        <h2 style={{ marginTop: 0 }}>Evaluate a model</h2>
        <div className="row">
          <DatasetPicker s={s} missionId={missionId} value={eRefs} onChange={setEvalRefs} split={evalSplit} />
          <select value={evalSplit} onChange={(ev) => setEvalSplit(ev.target.value)} aria-label="Split">
            <option value="test">test</option><option value="val">validation</option><option value="train">train</option>
          </select>
          <select value={evalModel} onChange={(ev) => setEvalModel(ev.target.value)} aria-label="Model">
            <option value="">Model in production use</option>
            {s.saved_models.length > 0 && <optgroup label="Saved models">
              {s.saved_models.filter((x: any) => x.installed).map((x: any) => <option key={x.id} value={`${x.model_name}/${x.model_version}`}>{x.name}</option>)}
            </optgroup>}
            <optgroup label="All installed models">
              {s.models.map((md: any) => <option key={`${md.name}/${md.version}`} value={`${md.name}/${md.version}`}>{md.name} {md.version}{md.evaluation_only ? " (evaluation only)" : ""}</option>)}
            </optgroup>
          </select>
          <button className="primary" disabled={eRefs.length === 0 || evaluating} onClick={() => act(() => {
            const [n, v] = evalModel ? evalModel.split("/") : [null, null];
            return post(`/missions/${missionId}/learning/evaluate`, { datasets: eRefs, split: evalSplit, name: n, version: v });
          }, () => "Evaluation started.")}>Evaluate</button>
          {evaluating && <span className="muted">Evaluating: {job.done} of {job.total || "?"} images…</span>}
        </div>
        {(s.carry_over?.runs?.length ?? 0) > 0 && evalRefs === null && <p className="muted" style={{ margin: "8px 0 0" }}>
          Chosen for you: the newest dataset version and the data of {s.carry_over.runs.length === 1 ? "the training round" : "the training rounds"}{" "}
          {s.carry_over.runs.map((r: number) => `#${r}`).join(", ")} that did not improve on the model {s.carry_over.runs.length === 1 ? "it" : "they"} started from.</p>}
        {s.evaluations.length > 0 && (
          <table className="t" style={{ marginTop: 8 }}>
            <thead><tr><th>#</th><th>Data</th><th>Split</th><th>Model</th><th>State</th><th>Precision</th><th>Recall</th><th>F1</th><th>AP50</th><th>Count error</th><th></th></tr></thead>
            <tbody>{s.evaluations.map((ev: any) => {
              const o = ev.report?.overall;
              const md = ev.model?.model ?? {};
              return (<Fragment key={ev.id}>
                <tr>
                  <td>{ev.id}</td><td className="bidi" style={{ maxWidth: 220, whiteSpace: "normal" }}>{dataLabel(ev)}</td><td>{ev.split}</td><td className="bidi">{modelLabel(md)}</td>
                  <td>{ev.state}{ev.error ? `: ${ev.error}` : ""}</td>
                  <td>{pct(o?.precision)}</td><td>{pct(o?.recall)}</td><td>{pct(o?.f1)}</td><td>{pct(o?.ap50)}</td><td>{num(o?.count_mae)}</td>
                  <td className="row" style={{ gap: 4 }}>
                    {o && <button onClick={() => setOpen(open === ev.id ? null : ev.id)}>{open === ev.id ? "Hide" : "Details"}</button>}
                    {o && <button onClick={() => setCmp({ cur: ev.id, prev: null })} title="Compare with the previous evaluation on the same images">Compare</button>}
                    {ev.state === "completed" && md.name && (s.in_use?.name !== md.name || s.in_use?.version !== md.version) &&
                      <button onClick={() => {
                        if (!window.confirm(`Promote ${md.name} ${md.version} to production use? It will process every new image.`)) return;
                        act(() => post("/models/promote", { name: md.name, version: md.version, mission_id: missionId, evaluation_id: ev.id, note: `After evaluation #${ev.id}` }),
                          () => `${md.name} ${md.version} is now the vehicle detector in production use.`);
                      }}>Promote…</button>}
                  </td>
                </tr>
                {open === ev.id && o && <tr><td colSpan={11}><EvalDetail report={ev.report} /></td></tr>}
              </Fragment>);
            })}</tbody>
          </table>)}
        {s.evaluations.filter((x: any) => x.state === "completed").length >= 2 &&
          <EvalCompare evals={s.evaluations} cmp={cmp} setCmp={setCmp} modelLabel={modelLabel} dataLabel={dataLabel} />}
      </div>

      <BenchmarkCard s={s} missionId={missionId} act={act} job={job} load={load} modelLabel={modelLabel} />

      <SavedModelsCard s={s} missionId={missionId} act={act} />

      <div className="card">
        <h2 style={{ marginTop: 0 }}>Vehicle detector in production use</h2>
        <p style={{ margin: "4px 0" }}>
          {prod ? <>{prod.name} {prod.version}, promoted by {prod.author} on {prod.created_at} with evaluation {prod.evaluation_id} of mission {prod.mission_id}.</>
            : `The built-in default${s.in_use ? ` (${s.in_use.name} ${s.in_use.version})` : ""}. No model has been promoted.`}
        </p>
        <div className="row">
          <button className="danger" disabled={!prod} onClick={() => act(() => post("/models/rollback", {}),
            (r) => r.production ? `Back to ${r.production.name} ${r.production.version}.` : "Back to the built-in default.")}>Roll back</button>
          <span className="muted">Only an administrator can promote or roll back. Images already processed keep the results of the model that processed them.</span>
        </div>
        {s.history.length > 0 && <ul className="muted" style={{ marginBottom: 0 }}>{s.history.map((h: any) =>
          <li key={h.id}>{h.created_at}: {h.action === "promote" ? "promoted" : "rolled back from"} {h.name} {h.version} by {h.author}{h.note ? ` (${h.note})` : ""}</li>)}</ul>}
      </div>

      </>}

      <details className="card learn-later">
        <summary>What can learn, and what comes later</summary>
        <table className="t wrap"><tbody>{s.adapters.map((a: any) => <tr key={a.algorithm}><td>{a.algorithm}</td><td>{a.adapter}</td><td>{a.status.replace("_", " ")}</td></tr>)}</tbody></table>
      </details>
    </div>
  );
}

/** Step 1 of the Training page for one mission: what its reviews can teach, and freezing, labelling and exporting
 *  its dataset versions. A version always belongs to its mission (the images are reviewed there); training rounds and
 *  evaluations that were made on the mission itself before the Training page existed are shown here too. */
function MissionData({ missionId, after }: { missionId: string; after: () => void }) {
  const [s, setS] = useState<any>(null);
  const [err, setErr] = useState<string | null>(null);
  const [msg, setMsg] = useState<{ kind: string; text: string } | null>(null);
  const [name, setName] = useState(`Version of ${today()}`);
  const [ratios, setRatios] = useState("70/15/15");
  const [blockDays, setBlockDays] = useState(1);
  const [teacher, setTeacher] = useState("none");
  const load = useCallback(async () => {
    try { setS(await api(`/missions/${missionId}/learning`)); setErr(null); } catch (e) { setErr((e as ApiError).message); }
  }, [missionId]);
  useEffect(() => { load(); }, [load]);
  const job = s?.job;
  const busy = !!job && ["running", "paused"].includes(job.state);
  const teaching = busy && job.kind === "teach";
  useEffect(() => {
    if (!busy) return;
    const t = setInterval(() => { load(); }, 1500);
    return () => clearInterval(t);
  }, [busy, load]);
  // When SAM 3.1 labelling ends, say what was frozen (or why not).
  useEffect(() => {
    if (job?.kind !== "teach" || teaching) return;
    after();
    setMsg((m) => (m?.text.startsWith("SAM 3.1 is labelling") ? (job.state === "finished"
      ? { kind: "ok", text: job.result?.dataset ? `Dataset version “${job.result.dataset.name}” frozen: ${job.result.dataset.stats.images} images or frames, ${job.result.dataset.stats.teacher?.samples ?? 0} of them labelled by SAM 3.1.`
        : `SAM 3.1 labelled ${job.result?.labelled ?? 0} images or frames.` }
      : { kind: "err", text: `Labelling ${job.state}${job.error ? `: ${job.error}` : ""}.` }) : m));
  }, [job?.state, job?.kind, teaching]);  // eslint-disable-line react-hooks/exhaustive-deps
  const act: Act = async (fn, ok) => {
    setMsg(null);
    try { const r = await fn(); if (ok) setMsg({ kind: "ok", text: ok(r) }); await load(); after(); }
    catch (e) { setMsg({ kind: "err", text: (e as ApiError).message }); }
  };
  if (err) return <div className="msg err">{err}</div>;
  if (!s) return <div className="muted">Loading…</div>;
  const e = s.eligibility;
  const savedByPack = new Map<string, any>((s.saved_models as any[]).map((x) => [`${x.model_name}/${x.model_version}`, x]));
  const modelLabel = (md: any) => { const sv = savedByPack.get(`${md?.name}/${md?.version}`); return sv ? `${sv.name} (${md.name} ${md.version})` : `${md?.name ?? "?"} ${md?.version ?? ""}`; };
  const dataLabel = (r: Ref[]) => r.map((x) => dsLabel(s, missionId, x)).join(" + ");
  const evals: any[] = s.evaluations ?? [];
  return (
    <>
      {msg && <div className={`msg ${msg.kind}`}>{msg.text}</div>}
      <LearnJobBar job={job} missionId={missionId} after={load} />
      {busy && job.kind !== "teach" && <div className="msg warn">This mission is busy ({job.kind === "evaluate" ? "evaluating" : job.stage ?? "processing"}).
        A dataset version can be frozen when it ends.</div>}
      {s.video ? (
      <div className="card">
        <h2 style={{ marginTop: 0 }}>Recordings that can teach a model</h2>
        <div className="grid cols-4">
          <div className="card stat"><div className="n">{e.recordings.full}</div><div className="l">Approved: full labels and background</div></div>
          <div className="card stat"><div className="n">{e.recordings.partial}</div><div className="l">Some events reviewed: those events only</div></div>
          <div className="card stat"><div className="n">{e.recordings.none}</div><div className="l">Not reviewed: only with SAM 3.1 below</div></div>
          <div className="card stat"><div className="n">{e.taught?.sam3?.samples ?? 0}</div><div className="l">Frames SAM 3.1 has labelled ({e.taught?.sam3?.untaught ?? 0} recordings not yet)</div></div>
        </div>
        <p className="muted" style={{ marginBottom: 0 }}>
          Each reviewed event gives its best frame and up to four more along its track. An approved recording (Results tab) also
          gives a frame every 5 seconds, and there the empty road and the rejected detections count as “nothing here”. People
          are learnt too; classes only SAM 3.1 finds are left out. Frames of one camera view and day always stay on one side
          of the train/test split.
        </p>
      </div>) : (
      <div className="card">
        <h2 style={{ marginTop: 0 }}>Images that can teach a model</h2>
        <div className="grid cols-4">
          <div className="card stat"><div className="n">{e.images.full}</div><div className="l">Approved one by one: full labels</div></div>
          <div className="card stat"><div className="n">{e.images.partial}</div><div className="l">Corrected, not approved: corrected objects only</div></div>
          <div className="card stat"><div className="n">{e.images.bulk + e.images.none}</div><div className="l">Bulk approved or not reviewed: only with SAM 3.1 below</div></div>
          <div className="card stat"><div className="n">{e.taught?.sam3?.samples ?? 0}</div><div className="l">Labelled by SAM 3.1 ({e.taught?.sam3?.untaught ?? 0} not yet)</div></div>
        </div>
        <p className="muted" style={{ marginBottom: 0 }}>
          Approving an image on the investigation screen says every vehicle inside the included regions is marked, so the
          rest of the road there counts as “no vehicle”. Where you only corrected some objects, only those are used and the
          rest of the image is ignored. Unresolved night candidates are never counted as background.
        </p>
      </div>)}

      <div className="card">
        <h2 style={{ marginTop: 0 }}>Dataset versions of this mission</h2>
        <div className="row">
          <label>Version name
            <NamePick label="Version name" value={name} onChange={setName}
              suggestions={[`Version of ${today()}`, `${thisMonth()}, day`, `${thisMonth()}, night`, `${thisMonth()}, day and night`, `Version ${s.datasets.length + 1}`]} />
          </label>
          <label>Train/validation/test %
            <Choice label="Train/validation/test %" value={ratios} onChange={setRatios} options={RATIOS} />
          </label>
          <label>Date block
            <Choice label="Date block (days)" value={blockDays} onChange={setBlockDays} options={BLOCK_DAYS} />
          </label>
          <label>Labels from
            <Choice label="Labels from" value={teacher} onChange={setTeacher} options={TEACHERS} />
          </label>
          <button className="primary" disabled={!name.trim() || (e.eligible === 0 && teacher === "none") || busy} onClick={() => act(() => {
            const r = ratios.split("/").map((x) => Number(x) / 100);
            return post(`/missions/${missionId}/learning/datasets`, { name, ratios: r, block_days: blockDays, teacher });
          }, (r) => { setName(`Version of ${today()}`); return r.teaching ? "SAM 3.1 is labelling what nobody reviewed. The version is frozen when it ends."
            : `Dataset version “${r.name}” frozen: ${r.stats.images} ${r.stats.frames ? "frames" : "images"} in ${r.stats.groups} groups.`; })}>Freeze a new version</button>
        </div>
        {teacher === "sam3" && <p className="muted">SAM 3.1 labels every {s.video ? "recording you did not approve (a frame every 3 seconds)" : "image you did not approve one by one"},
          once; later versions reuse its labels. Wherever you confirmed, corrected, removed or rejected something, your decision
          wins over SAM's. Boxes SAM is unsure of are left out rather than taught as empty road. Its labels go to training and
          validation only: the test set stays your own reviews, so a model is always judged against you.
          {e.eligible === 0 && " With no reviews at all there is no test set, so a model can be trained but not judged; approve a few to fix that."}</p>}
        <p className="muted">Images are split by camera view and date block, so frames of one view on one day never sit on both
          sides. Groups that were once in a test set stay in test in every later version.</p>
        {s.datasets.length === 0 ? <div className="muted">No dataset versions yet.</div> : (
          <table className="t">
            <thead><tr><th>#</th><th>Name</th><th>Images</th><th>Train</th><th>Validation</th><th>Test</th><th>Duplicates dropped</th><th>By</th><th>Created (UTC)</th><th></th></tr></thead>
            <tbody>{s.datasets.map((d: any) => {
              const sp = d.stats.splits ?? {};
              const cell = (k: string) => sp[k] ? `${sp[k].images} img · ${sp[k].objects} obj · ${sp[k].groups} grp${sp[k].sam ? ` · ${sp[k].sam} by SAM` : ""}` : "–";
              return (
                <tr key={d.id}>
                  <td>{d.id}</td><td className="bidi">{d.name}</td><td>{d.stats.images}</td>
                  <td>{cell("train")}</td><td>{cell("val")}</td><td>{cell("test")}</td><td>{d.stats.duplicates_dropped}</td>
                  <td>{d.author}</td><td className="mono">{d.created_at}</td>
                  <td><button onClick={() => act(() => post(`/missions/${missionId}/learning/datasets/${d.id}/export`),
                    (r) => `Exported to ${r.folder}`)} title="A copy of the images and labels, for training on another computer with trafficwb-train">Export</button></td>
                </tr>);
            })}</tbody>
          </table>)}
      </div>

      {/* Rounds and evaluations made on this mission before training had its own page (and full-auto rounds, which run
          inside the mission): kept visible here, with Save model and the advice as before. */}
      {(s.training_runs?.length ?? 0) > 0 && <RoundsCard s={s} missionId={missionId} act={act} modelLabel={modelLabel} dataLabel={dataLabel} />}
      {evals.length > 0 && <details className="card">
        <summary>Evaluations made in this mission ({evals.length})</summary>
        <table className="t" style={{ marginTop: 8 }}>
          <thead><tr><th>#</th><th>Data</th><th>Split</th><th>Model</th><th>State</th><th>Precision</th><th>Recall</th><th>F1</th><th>AP50</th><th>Count error</th></tr></thead>
          <tbody>{evals.map((ev: any) => { const o = ev.report?.overall; return (
            <tr key={ev.id}><td>{ev.id}</td><td className="bidi" style={{ maxWidth: 220, whiteSpace: "normal" }}>{dataLabel(ev.sources)}</td><td>{ev.split}</td>
              <td className="bidi">{modelLabel(ev.model?.model ?? {})}</td><td>{ev.state}{ev.error ? `: ${ev.error}` : ""}</td>
              <td>{pct(o?.precision)}</td><td>{pct(o?.recall)}</td><td>{pct(o?.f1)}</td><td>{pct(o?.ap50)}</td><td>{num(o?.count_mae)}</td></tr>); })}</tbody>
        </table>
      </details>}
    </>
  );
}

function EvalDetail({ report }: { report: any }) {
  const rows = (title: string, groups: Record<string, any>) => Object.entries(groups).map(([k, o]) => (
    <tr key={title + k}><td>{title}</td><td>{k}</td><td>{o.images} ({o.full_images} full)</td><td>{o.references}</td>
      <td>{pct(o.precision)}</td><td>{pct(o.recall)}</td><td>{pct(o.ap50)}</td><td>{num(o.count_mae)}</td><td>{num(o.count_bias)}</td><td>{pct(o.class_agreement)}</td></tr>));
  return (
    <div>
      <table className="t">
        <thead><tr><th></th><th></th><th>Images</th><th>Vehicles</th><th>Precision</th><th>Recall</th><th>AP50</th><th>Count error</th><th>Count bias</th><th>Class agrees</th></tr></thead>
        <tbody>{rows("All", { all: report.overall })}{rows("Light", report.by_condition)}{rows("View", report.by_view)}</tbody>
      </table>
      <ul className="muted">{report.notes.map((n: string, i: number) => <li key={i}>{n}</li>)}<li>Match rule: IoU at least {report.iou}.</li></ul>
    </div>
  );
}

function TrainCard({ missionId, s, act }: { missionId: string; s: any; act: Act }) {
  const t = s.training ?? { state: "checking" };
  const job = t.job;
  const active = job && ["running", "paused"].includes(job.state);
  const trainable = (s.models as any[]).filter((md) => md.trainable);
  const prodKey = s.production ? `${s.production.name}/${s.production.version}` : "";
  const [refs, setRefs] = useState<Ref[] | null>(null);
  const ds = refs ?? defaultRefs(s, missionId);
  const [start, setStart] = useState<string>("");
  const [epochs, setEpochs] = useState<number | "">("");
  const [cmpWith, setCmpWith] = useState("");
  const rec: Record<string, string | null> = t.recommended?.sizes ?? {};
  const yw: string[] = t.yolox_weights ?? (t.coco_weights ? ["s"] : []);
  const recNote = (fam: string, sz: string) => (rec[fam] === sz ? " (recommended for this computer)" : "");
  const autoStart = rec.yolox && yw.includes(rec.yolox) ? `yolox:${rec.yolox}` : (yw[0] ? `yolox:${yw[0]}` : "");
  const startFrom = start || (trainable.some((md) => `${md.name}/${md.version}` === prodKey) ? prodKey : (autoStart || (trainable[0] ? `${trainable[0].name}/${trainable[0].version}` : "")));
  const ep = epochs === "" ? (t.suggested_epochs ?? 20) : epochs;
  const control = (a: string) => act(() => post(`/missions/${missionId}/learning/train/${a}`));
  const pct = job && job.total ? Math.round((100 * job.done) / job.total) : 0;
  const r = job?.result ?? {};
  const cpu = t.device_type === "cpu";
  return (
    <div className="card">
      <h2 style={{ marginTop: 0 }}>Train a new vehicle detector here</h2>
      {t.state === "checking" && <p className="muted">Checking what this computer can train on…</p>}
      {t.state === "unavailable" && <div className="msg err">{t.reason}</div>}
      {t.state === "ready" && <>
        <p style={{ marginTop: 0 }}>Training runs on this computer: <b>{t.device}</b>.{" "}
          {cpu ? "On a processor without a supported GPU it is slow: for a few hundred images, expect a night. Processing of new images continues meanwhile, more slowly."
            : "For a few hundred images, expect roughly one to two hours."}</p>
        {t.gpu_note && <div className="msg err">{t.gpu_note}</div>}
        {!active && <div className="row">
          <DatasetPicker s={s} missionId={missionId} value={ds} onChange={setRefs} label="Dataset versions to train on" />
          <label>Start from
            <select value={startFrom} onChange={(ev) => setStart(ev.target.value)}>
              {yw.map((sz: string) => <option key={`yolox:${sz}`} value={`yolox:${sz}`}>the released YOLOX-{sz}{recNote("yolox", sz)}</option>)}
              {t.rfdetr && (t.rfdetr_weights ?? []).map((sz: string) => <option key={sz} value={`rf-detr:${sz}`}>the released RF-DETR {sz} (more accurate, slower to train){recNote("rf-detr", sz)}</option>)}
              {Object.entries(t.detr ?? {}).filter(([, d]: [string, any]) => d.ok).flatMap(([a, d]: [string, any]) => (d.weights ?? []).map((sz: string) =>
                <option key={`${a}:${sz}`} value={`${a}:${sz}`}>the released {d.title} {sz} (transformer, slower to train){recNote(a, sz)}</option>))}
              {trainable.map((md: any) => <option key={`${md.name}/${md.version}`} value={`${md.name}/${md.version}`}>{md.saved_as ? `${md.saved_as} (${md.name} ${md.version})` : `${md.name} ${md.version}`}{md.trained_on ? `, trained on “${md.trained_on}”` : ""}{`${md.name}/${md.version}` === prodKey ? " (in use)" : ""}</option>)}
            </select>
          </label>
          <label>Epochs
            <Choice label="Epochs" value={ep} onChange={setEpochs}
              options={[...new Set([...EPOCHS, t.suggested_epochs ?? 20])].sort((a, b) => a - b).map((n): [number, string] => [n, n === (t.suggested_epochs ?? 20) ? `${n} (suggested)` : String(n)])} />
          </label>
          {s.workspace && <label>Compare the new model with
            <select value={cmpWith} onChange={(ev) => setCmpWith(ev.target.value)}>
              <option value="">the model in production use{s.in_use ? ` (${s.in_use.name} ${s.in_use.version})` : ""}</option>
              {(s.models as any[]).filter((md) => !md.evaluation_only).map((md: any) => <option key={`${md.name}/${md.version}`} value={`${md.name}/${md.version}`}>
                {md.saved_as ? `${md.saved_as} (${md.name} ${md.version})` : `${md.name} ${md.version}`}</option>)}
            </select>
          </label>}
          <button className="primary" disabled={ds.length === 0 || !startFrom || !!t.busy_mission} onClick={() => act(
            () => post(`/missions/${missionId}/learning/train`, /^(yolox|rf-detr|d-fine|rt-detr):/.test(startFrom)
              ? { datasets: ds, epochs: ep, start_from: "coco", arch: startFrom.split(":")[0], size: startFrom.split(":")[1], compare_with: cmpWith || null }
              : { datasets: ds, epochs: ep, start_from: startFrom, compare_with: cmpWith || null }),
            () => "Training started. You can close the browser; it continues on this computer.")}>Train</button>
        </div>}
        {!active && !s.workspace && <p className="muted" style={{ marginTop: 6 }}>To train on several missions at once (still images and
          video together) and choose afterwards which missions use the model, use the <a href="#/training">Training page</a>.</p>}
        {!active && t.recommended?.why && <p className="muted" style={{ marginTop: 6 }}>Recommended sizes are chosen for training on {t.recommended.why}.</p>}
        {!active && (s.carry_over?.runs?.length ?? 0) > 0 && refs === null && <div className="msg warn">
          {s.carry_over.runs.length === 1 ? "The last training round" : `The last ${s.carry_over.runs.length} training rounds`}{" "}
          ({s.carry_over.runs.map((r: number) => `#${r}`).join(", ")}) did not improve on the model they started from, so their data is
          chosen again together with the newest dataset version: {ds.map((r) => dsLabel(s, missionId, r)).join(", ")}. Change it with the
          dataset button.</div>}
        {!active && t.busy_mission && t.busy_mission !== missionId && <p className="muted">Another mission is training a model on this computer; one training runs at a time.</p>}
        <p className="muted" style={{ marginBottom: 0 }}>Each epoch goes once through the training images; the epoch with the lowest validation
          loss is kept. The new model is then added and evaluated on the test images, beside the model it started from, so you
          can see whether it improved. If it did not, its data is offered again for the next round. The model in use does
          not change until you promote or save the new one.</p>
      </>}
      {job && <div style={{ marginTop: 10 }}>
        <div className="row" style={{ justifyContent: "space-between" }}>
          <b>{job.state === "paused" ? "Paused" : job.state === "running" ? job.stage : job.state === "finished" ? "Training finished" : `Training ${job.state}`}</b>
          {active && job.total > 0 && <span className="muted">{job.done} of {job.total} steps{r.epochs ? ` · epoch ${Math.min((r.epoch ?? 0) + 1, r.epochs)} of ${r.epochs}` : ""}</span>}
        </div>
        {active && <div className="progress" style={{ margin: "6px 0" }}><div style={{ width: `${pct}%` }} /></div>}
        {active && <div className="muted">Elapsed {fmtDuration(job.elapsed_s)} · remaining {job.eta_s != null ? `about ${fmtDuration(job.eta_s)}` : "–"} ({job.eta_basis}){r.device ? ` · on ${r.device}` : ""}</div>}
        {job.state === "finished" && r.model && <div className="msg ok">New model {r.model.name} {r.model.version} added
          {r.evaluation ? `, and evaluated as evaluation ${r.evaluation} below. Compare it with the model in use and promote it if it is better.`
            : r.evaluation_error ? `. Evaluating it failed (${r.evaluation_error}); evaluate it below by hand.` : ". Evaluate it below, then promote it if it is better."}</div>}
        {job.state === "finished" && r.improved === true && <div className="msg ok">It is better than the model it started from on the same test images. Promote it, or save it by name below.</div>}
        {job.state === "finished" && r.improved === false && <div className="msg warn">It did not improve on the model it started from. Its data is kept for the next round: add more reviewed images, freeze a new dataset version and train again.</div>}
        {job.state === "finished" && (r.advice || r.training_run) && <AdviceCard s={s} missionId={missionId} act={act}
          run={(s.training_runs as any[] ?? []).find((x) => x.id === r.training_run) ?? { id: r.training_run, ...r.model && { model_name: r.model.name, model_version: r.model.version } }}
          live={r.advice} />}
        {job.error && <div className="msg err">{job.error}</div>}
        {job.state === "cancelled" && <div className="muted">Stopped; no model was added.</div>}
        {active && <div className="row" style={{ marginTop: 6 }}>
          {job.state === "running" && <button onClick={() => control("pause")}>Pause</button>}
          {job.state === "paused" && <button className="primary" onClick={() => control("resume")}>Resume</button>}
          <button className="danger" onClick={() => { if (window.confirm("Stop training? What it learned so far is discarded.")) control("cancel"); }}>Stop training</button>
        </div>}
        {r.history?.length > 0 && <div style={{ marginTop: 10 }}>
          <LossChart history={r.history} />
          <details style={{ marginTop: 6 }}><summary className="muted">Loss per epoch as numbers</summary>
            <table className="t"><thead><tr><th>Epoch</th><th>Training loss</th><th>Validation loss</th></tr></thead>
              <tbody>{r.history.map((h: any) => <tr key={h.epoch}><td>{h.epoch}</td><td>{h.train_loss}</td><td>{h.val_loss ?? "–"}</td></tr>)}</tbody></table>
          </details></div>}
      </div>}
    </div>
  );
}

/** After a training round: what the loss curves say would help, and whether to replace the model this mission uses
 *  with the new one (recall first). Both are advice: the model changes only when the operator presses Replace. */
function AdviceCard({ run, s, missionId, act, live }: { run: any; s: any; missionId: string; act: Act; live?: any }) {
  const [using, setUsing] = useState(false);
  const a = run?.advice ?? live;
  if (!a) return null;
  const ws = !!s.workspace;
  const c = a.curves ?? { items: [] };
  const w = a.swap;
  const f = w?.figures ?? {};
  const dec = a.decision;
  const saved = (s.saved_models as any[]).find((x) => x.model_name === run?.model_name && x.model_version === run?.model_version);
  const inUse = !!saved && s.mission_model === saved.name;
  const level: Record<string, string> = { warn: "warn", tip: "", ok: "ok" };
  const replace = () => act(async () => {
    let name = saved?.name;
    if (!name) {
      name = `Round ${run.id} (${run.model_name} ${run.model_version})`.slice(0, 80);
      await post("/models/saved", { name, description: `Trained in round #${run.id}; chosen from its replace-or-keep advice.`,
        model_name: run.model_name, model_version: run.model_version, mission_id: missionId, evaluation_id: run.evaluation_id ?? null });
    }
    await api(`/missions/${missionId}/vehicle-model`, { method: "PUT", body: { saved: name } });
    await post(`/missions/${missionId}/learning/rounds/${run.id}/decision`, { decision: "replaced" });
    return name;
  }, (name) => `This mission now uses “${name}”. The model before it is still installed; choose it again in mission setup to go back.`);
  const keep = () => act(() => post(`/missions/${missionId}/learning/rounds/${run.id}/decision`, { decision: "kept" }),
    () => "Kept the model in use. The new model stays installed; you can still save or use it later.");
  const row = (label: string, n: any, cur: any, fmt: (v: any) => string, higher = true) => {
    const d = n != null && cur != null ? n - cur : null;
    const good = d == null || Math.abs(d) < 1e-9 ? "" : (d > 0) === higher ? "up" : "down";
    return <tr><td>{label}</td><td className={`adv-${good}`}>{fmt(n)}</td><td>{fmt(cur)}</td></tr>;
  };
  return (
    <div className="advice">
      <h3>What would improve the model</h3>
      <p className="advice-summary">{c.summary}</p>
      {c.items?.length > 0 && <ul className="advice-list">{c.items.map((x: any, i: number) =>
        <li key={i} className={`advice-item ${level[x.level] ?? ""}`}><b>{x.title}.</b> {x.text}</li>)}</ul>}
      {w && <>
        <h3>{ws ? "Use the new model, or keep the one compared?" : "Replace the model in use, or keep it?"}</h3>
        <div className={`msg ${w.verdict === "replace" ? "ok" : w.verdict === "keep" ? "warn" : ""}`} style={{ marginTop: 4 }}>
          <b>{w.headline}</b>
          {w.reasons?.map((t: string, i: number) => <div key={i} style={{ marginTop: 4 }}>{t}</div>)}
          {w.cautions?.map((t: string, i: number) => <div key={`c${i}`} style={{ marginTop: 4 }}>⚠ {t}</div>)}
        </div>
        {f.references > 0 && <table className="t advice-table">
          <thead><tr><th>Same {f.references} test vehicles</th><th>New model</th><th>{ws ? "Compared with" : "In use now"}</th></tr></thead>
          <tbody>
            {row("Vehicles found (recall, decides first)", f.recall_new, f.recall_current, (v) => (v == null ? "–" : `${pct(v)}`))}
            {row("Found boxes that are vehicles (precision)", f.precision_new, f.precision_current, pct)}
            {row("Wrong boxes on fully reviewed images", f.false_alarms_new, f.false_alarms_current, (v) => (v == null ? "–" : String(v)), false)}
            {row("F1", f.f1_new, f.f1_current, pct)}
            {row("AP at IoU 0.5", f.ap50_new, f.ap50_current, pct)}
          </tbody></table>}
        <div className="row" style={{ marginTop: 8, gap: 8, alignItems: "center" }}>
          {dec ? <span className="muted">{dec.choice === "replaced" ? "Replaced" : "Kept the model in use"} by {dec.author} on {String(dec.at).slice(0, 16).replace("T", " ")}.</span>
            : inUse ? <span className="muted">This mission already uses the new model.</span>
            : run?.model_name && w.verdict !== "unclear" ? <>
              <button className={w.verdict === "replace" ? "primary" : ""} onClick={() => {
                if (ws) setUsing(true);
                else if (window.confirm("Use the new model for this mission from now on? It is saved by name first; the model in use stays installed.")) replace();
              }}>{ws ? "Use the new model in missions…" : "Replace with the new model"}</button>
              <button className={w.verdict === "keep" ? "primary" : ""} onClick={keep}>{ws ? "Keep the one compared" : "Keep the model in use"}</button>
              <span className="muted">Nothing changes until you choose.</span>
            </> : null}
        </div>
        {ws && using && !dec && <UseInMissions s={s} act={act} onDone={(ok) => {
          setUsing(false);
          if (ok) post(`/missions/${missionId}/learning/rounds/${run.id}/decision`, { decision: "replaced" }).catch(() => undefined);
        }} model={saved ? { saved: saved.name } : { name: run.model_name, version: run.model_version, missionId,
          evaluationId: run.evaluation_id, saveAs: `Round ${run.id} (${run.model_name} ${run.model_version})`.slice(0, 80) }} />}
      </>}
    </div>
  );
}

/** One evaluation beside another, as bars: overall measures, and F1 by light condition. */
/** Phase 1c: every installed vehicle detector on the same images, side by side, so the standard one can be picked
 * from the numbers. */
function BenchmarkCard({ s, missionId, act, job, load, modelLabel }: {
  s: any; missionId: string; act: (fn: () => Promise<any>, ok?: (r: any) => string) => void; job: any; load: () => Promise<void>;
  modelLabel: (md: any) => string;
}) {
  const [refs, setRefs] = useState<Ref[] | null>(null);
  const [split, setSplit] = useState("test");
  const value = refs ?? defaultRefs(s, missionId);
  const running = job?.kind === "benchmark" && ["running", "paused"].includes(job.state);
  useEffect(() => { if (job?.kind === "benchmark" && !running) load().catch(() => undefined); }, [job?.state, job?.kind, running, load]);
  const same = (ev: any) => ev.state === "completed" && ev.split === split && (ev.report?.iou ?? 0.5) === 0.5
    && ev.sources.length === value.length
    && value.every((r) => ev.sources.some((x: Ref) => x.mission_id === r.mission_id && x.dataset_id === r.dataset_id));
  const byModel = new Map<string, any>();
  for (const ev of s.evaluations as any[]) {                     // newest first: keep each model's newest result
    const md = ev.model?.model ?? {};
    const k = `${md.name}/${md.version}`;
    if (same(ev) && !byModel.has(k)) byModel.set(k, ev);
  }
  const rows = [...byModel.values()].sort((a, b) => (b.report.overall?.f1 ?? -1) - (a.report.overall?.f1 ?? -1));
  const card = (md: any) => (s.models as any[]).find((x) => x.name === md.name && x.version === md.version);
  const best = (f: (o: any) => number | null | undefined, low = false) => {
    const v = rows.map((r) => f(r.report.overall ?? {})).filter((x): x is number => x != null);
    return v.length ? (low ? Math.min(...v) : Math.max(...v)) : null;
  };
  const top = { f1: best((o) => o.f1), recall: best((o) => o.recall), precision: best((o) => o.precision), ap50: best((o) => o.ap50),
    count: best((o) => (o.count_mae == null ? null : Math.abs(o.count_mae)), true), ms: (() => { const v = rows.map((r) => r.report.ms_per_image).filter((x) => x != null); return v.length ? Math.min(...v) : null; })() };
  const mark = (v: number | null | undefined, b: number | null) => (v != null && b != null && v === b ? { fontWeight: 600 } : undefined);
  const skipped = job?.kind === "benchmark" ? Object.entries(job.result?.skipped ?? {}) : [];
  return (
    <div className="card">
      <h2 style={{ marginTop: 0 }}>Compare detectors</h2>
      <p className="muted" style={{ marginTop: 0 }}>Every vehicle detector installed here ({s.models.length}) on the same reviewed images: how many
        vehicles each finds and misses, and how long it takes per image on this computer. The best of each column is in bold.</p>
      <div className="row">
        <DatasetPicker s={s} missionId={missionId} value={value} onChange={setRefs} split={split} />
        <select value={split} onChange={(ev) => setSplit(ev.target.value)} aria-label="Benchmark split">
          <option value="test">test</option><option value="val">validation</option>
        </select>
        <button className="primary" disabled={value.length === 0 || running || s.models.length === 0}
          onClick={() => act(() => post(`/missions/${missionId}/learning/benchmark`, { datasets: value, split }), () => "Comparing the detectors…")}>
          Compare every detector</button>
        {running && <span className="muted">{job.stage}: {job.done} of {job.total || "?"} images…</span>}
      </div>
      {skipped.length > 0 && <div className="msg err" style={{ marginTop: 8 }}>Left out: {skipped.map(([k, v]) => `${k} (${v})`).join("; ")}</div>}
      {rows.length > 0 ? (
        <table className="t" style={{ marginTop: 8 }}>
          <thead><tr><th>Detector</th><th>Family</th><th>Licence</th><th>Precision</th><th>Recall</th><th>F1</th><th>AP50</th><th>Count error</th><th>Time per image</th><th></th></tr></thead>
          <tbody>{rows.map((ev) => {
            const md = ev.model.model; const o = ev.report.overall ?? {}; const c = card(md);
            const inUse = s.in_use?.name === md.name && s.in_use?.version === md.version;
            return (<tr key={ev.id}>
              <td className="bidi">{modelLabel(md)}</td>
              <td>{(c?.family ?? md.family ?? "yolox").toUpperCase()}</td><td>{c?.license ?? "–"}</td>
              <td style={mark(o.precision, top.precision)}>{pct(o.precision)}</td>
              <td style={mark(o.recall, top.recall)}>{pct(o.recall)}</td>
              <td style={mark(o.f1, top.f1)}>{pct(o.f1)}</td>
              <td style={mark(o.ap50, top.ap50)}>{pct(o.ap50)}</td>
              <td style={mark(o.count_mae == null ? null : Math.abs(o.count_mae), top.count)}>{num(o.count_mae)}</td>
              <td style={mark(ev.report.ms_per_image, top.ms)}>{ev.report.ms_per_image == null ? "–" : `${Math.round(ev.report.ms_per_image)} ms`}</td>
              <td>{inUse ? <span className="badge">Standard now</span> :
                <button onClick={() => {
                  if (!window.confirm(`Make ${md.name} ${md.version} the standard vehicle detector? It will process every new image and video.`)) return;
                  act(() => post("/models/promote", { name: md.name, version: md.version, mission_id: missionId, evaluation_id: ev.id, note: `Chosen from the detector comparison (evaluation #${ev.id})` }),
                    () => `${md.name} ${md.version} is now the standard vehicle detector.`);
                }}>Make standard…</button>}</td>
            </tr>);
          })}</tbody>
        </table>) : <p className="muted">No detector has been compared on these images yet.</p>}
    </div>
  );
}

function EvalCompare({ evals, cmp, setCmp, modelLabel, dataLabel }: {
  evals: any[]; cmp: { cur: number | null; prev: number | null }; setCmp: (c: { cur: number | null; prev: number | null }) => void;
  modelLabel: (md: any) => string; dataLabel: (ev: any) => string;
}) {
  const done = evals.filter((x) => x.state === "completed" && x.report);
  const cur = done.find((x) => x.id === cmp.cur) ?? done[0];
  const older = done.filter((x) => x.id < cur.id);
  const md = (x: any) => x.model?.model ?? {};
  const sameModel = (a: any, b: any) => md(a).name === md(b).name && md(a).version === md(b).version;
  // The previous one: the last evaluation of another model on exactly the same images, else the last on the same images.
  const auto = older.find((x) => x.data_key === cur.data_key && !sameModel(x, cur)) ?? older.find((x) => x.data_key === cur.data_key) ?? older[0];
  const prev = done.find((x) => x.id === cmp.prev) ?? auto;
  const label = (x: any) => `#${x.id} · ${modelLabel(md(x))}`;
  if (!prev) return null;
  const a = prev.report.overall, b = cur.report.overall;
  const conds = [...new Set([...Object.keys(prev.report.by_condition ?? {}), ...Object.keys(cur.report.by_condition ?? {})])]
    .filter((k) => k !== "unknown");
  const diff = (x: number | null | undefined, y: number | null | undefined, lowerBetter = false) => {
    if (x == null || y == null) return "–";
    const d = y - x;
    if (Math.abs(d) < 0.005) return <span className="muted">same</span>;
    const good = lowerBetter ? d < 0 : d > 0;
    return <span className={good ? "delta-up" : "delta-down"}>{d > 0 ? "+" : ""}{d.toFixed(2)} {good ? "better" : "worse"}</span>;
  };
  return (
    <div style={{ marginTop: 16, paddingTop: 14, borderTop: "1px solid var(--line)" }}>
      <div className="row" style={{ justifyContent: "space-between" }}>
        <h3 style={{ margin: 0 }}>Compare evaluations</h3>
        <div className="row">
          <label>Current <select value={cur.id} onChange={(e) => setCmp({ cur: Number(e.target.value), prev: null })}>
            {done.map((x) => <option key={x.id} value={x.id}>{label(x)}</option>)}</select></label>
          <label>Previous <select value={prev.id} onChange={(e) => setCmp({ cur: cur.id, prev: Number(e.target.value) })}>
            {done.filter((x) => x.id !== cur.id).map((x) => <option key={x.id} value={x.id}>{label(x)}{x.data_key === cur.data_key ? "" : " (other images)"}</option>)}</select></label>
        </div>
      </div>
      {prev.data_key !== cur.data_key && <div className="msg warn">These two looked at different images ({dataLabel(prev)}, {prev.split}; and {dataLabel(cur)}, {cur.split}),
        so the difference is partly the images, not only the model.</div>}
      <div className="grid" style={{ gridTemplateColumns: "repeat(auto-fit, minmax(300px, 1fr))", gap: 16, marginTop: 8 }}>
        <div>
          <div className="muted" style={{ fontSize: 12.5 }}>All images</div>
          <CompareBars prevName={label(prev)} curName={label(cur)} groups={[
            { label: "Precision", prev: a.precision, cur: b.precision }, { label: "Recall", prev: a.recall, cur: b.recall },
            { label: "F1", prev: a.f1, cur: b.f1 }, { label: "AP50", prev: a.ap50, cur: b.ap50 },
            { label: "Class agrees", prev: a.class_agreement, cur: b.class_agreement }]} />
        </div>
        {conds.length > 0 && <div>
          <div className="muted" style={{ fontSize: 12.5 }}>F1 by light</div>
          <CompareBars prevName={label(prev)} curName={label(cur)} groups={conds.map((k) => ({
            label: k[0].toUpperCase() + k.slice(1), prev: prev.report.by_condition?.[k]?.f1, cur: cur.report.by_condition?.[k]?.f1 }))} />
        </div>}
      </div>
      <table className="t" style={{ marginTop: 8 }}>
        <thead><tr><th></th><th>Previous</th><th>Current</th><th>Change</th></tr></thead>
        <tbody>
          <tr><td>Vehicles found (recall)</td><td>{a.true_positives} of {a.references}</td><td>{b.true_positives} of {b.references}</td><td>{a.recall == null || b.recall == null ? "–" : Math.abs(b.recall - a.recall) < 0.0005 ? <span className="muted">same</span>
            : <span className={b.recall > a.recall ? "delta-up" : "delta-down"}>{b.recall > a.recall ? "+" : ""}{((b.recall - a.recall) * 100).toFixed(1)} pts</span>}</td></tr>
          <tr><td>Wrong boxes on fully reviewed images</td><td>{a.false_positives_full}</td><td>{b.false_positives_full}</td><td>{diff(a.false_positives_full, b.false_positives_full, true)}</td></tr>
          <tr><td>Count error per image</td><td>{num(a.count_mae)}</td><td>{num(b.count_mae)}</td><td>{diff(a.count_mae, b.count_mae, true)}</td></tr>
        </tbody>
      </table>
    </div>
  );
}

/** Every training round: what it trained on, whether it beat the model it started from, and its loss per epoch. */
function RoundsCard({ s, missionId, act, modelLabel, dataLabel }: {
  s: any; missionId: string; act: Act; modelLabel: (md: any) => string; dataLabel: (r: Ref[]) => string;
}) {
  const runs: any[] = s.training_runs ?? [];
  const [sel, setSel] = useState<number | null>(null);
  const [saving, setSaving] = useState<any | null>(null);
  if (!runs.length) return null;
  const ev = new Map<number, any>((s.evaluations as any[]).map((x) => [x.id, x]));
  const shown = runs.find((r) => r.id === sel) ?? runs.find((r) => r.history?.length);
  return (
    <div className="card">
      <h2 style={{ marginTop: 0 }}>Training rounds</h2>
      <table className="t">
        <thead><tr><th>Round</th><th>Trained on</th><th>Started from</th><th>Epochs</th><th>New model</th><th>F1: start → new</th><th>Result</th><th>Advice</th><th></th></tr></thead>
        <tbody>{runs.map((r) => {
          const n = ev.get(r.evaluation_id)?.report?.overall, b = ev.get(r.baseline_evaluation_id)?.report?.overall;
          const saved = (s.saved_models as any[]).find((x) => x.model_name === r.model_name && x.model_version === r.model_version);
          return <tr key={r.id} className={shown?.id === r.id ? "sel" : ""}>
            <td>#{r.id}</td><td className="bidi" style={{ maxWidth: 240, whiteSpace: "normal" }}>{dataLabel(r.sources)}</td>
            <td className="bidi">{r.start_from === "coco" ? "YOLOX-s" : modelLabel({ name: r.start_from.split("/")[0], version: r.start_from.split("/")[1] })}</td>
            <td>{r.epochs}</td><td className="bidi">{r.model_name ? modelLabel({ name: r.model_name, version: r.model_version }) : "–"}</td>
            <td>{b || n ? `${pct(b?.f1)} → ${pct(n?.f1)}` : "–"}</td>
            <td className="round-result">{r.state !== "finished" ? <span className={`badge ${r.state === "failed" ? "failed" : ""}`}>{r.state}</span>
              : r.improved === true ? <span className="badge ok">▲ improved</span>
              : r.improved === false ? <span className="badge failed">did not improve</span> : <span className="badge">not compared</span>}
              {saved && <> <span className="badge">saved as {saved.name}</span></>}</td>
            <td>{r.advice?.swap ? <span className={`badge ${r.advice.swap.verdict === "replace" ? "ok" : ""}`}>
              {r.advice.decision ? (r.advice.decision.choice === "replaced" ? "replaced" : "kept")
                : r.advice.swap.verdict === "replace" ? "replace advised" : r.advice.swap.verdict === "keep" ? "keep advised" : "unclear"}</span> : "–"}</td>
            <td className="row" style={{ gap: 4 }}>
              {r.history?.length > 0 && <button onClick={() => setSel(r.id)} disabled={shown?.id === r.id}>{r.advice ? "Graph and advice" : "Loss graph"}</button>}
              {r.model_name && !saved && <button onClick={() => setSaving(r)}>Save model…</button>}
            </td>
          </tr>;
        })}</tbody>
      </table>
      {saving && <SaveForm s={s} missionId={missionId} act={act} model={{ name: saving.model_name, version: saving.model_version }}
        evaluationId={saving.evaluation_id} onDone={() => setSaving(null)} />}
      {shown?.history?.length > 0 && <div style={{ marginTop: 12 }}>
        <div className="muted" style={{ fontSize: 12.5, marginBottom: 4 }}>Round #{shown.id}: loss per epoch</div>
        <LossChart history={shown.history} />
        {shown.advice && <AdviceCard run={shown} s={s} missionId={missionId} act={act} />}
      </div>}
    </div>
  );
}

const MODEL_USES = ["Daytime images", "Night images", "Day and night images", "Fixed cameras", "Moving cameras",
  "Highway traffic", "City junctions", "Trucks and buses", "Testing only"];

function SaveForm({ s, missionId, act, model, evaluationId, onDone }: {
  s: any; missionId: string; act: Act; model?: { name: string; version: string } | null; evaluationId?: number | null; onDone?: () => void;
}) {
  const unsaved = (s.models as any[]).filter((md) => !md.saved_as && !md.evaluation_only);
  const [pick, setPick] = useState(model ? `${model.name}/${model.version}` : (unsaved.length ? `${unsaved[unsaved.length - 1].name}/${unsaved[unsaved.length - 1].version}` : ""));
  const [n, v] = pick.split("/");
  const trainedOn = (s.models as any[]).find((md) => md.name === n && md.version === v)?.trained_on as string | undefined;
  const nameIdeas = [trainedOn ? `${trainedOn} detector` : "", `Vehicles, ${thisMonth()}`, `Day vehicles, ${thisMonth()}`,
    `Night vehicles, ${thisMonth()}`, `Day and night, ${thisMonth()}`, n && v ? `${n} ${v}` : ""].filter(Boolean);
  const [name, setName] = useState(nameIdeas[0]);
  const [desc, setDesc] = useState("");
  const ev = evaluationId ?? (s.evaluations as any[]).find((x) => x.state === "completed" && x.model?.model?.name === n && x.model?.model?.version === v)?.id;
  return (
    <div className="card" style={{ background: "var(--panel-2)", marginTop: 10 }}>
      <div className="row">
        {!model && <select value={pick} onChange={(e) => setPick(e.target.value)} aria-label="Model to save">
          <option value="">Model…</option>
          {unsaved.map((md) => <option key={`${md.name}/${md.version}`} value={`${md.name}/${md.version}`}>{md.name} {md.version}{md.trained_on ? `, trained on “${md.trained_on}”` : ""}</option>)}
        </select>}
        {model && <span className="mono">{model.name} {model.version}</span>}
        <NamePick label="Name" value={name} onChange={setName} suggestions={nameIdeas} />
        <NamePick optional label="What it is for" value={desc} onChange={setDesc} suggestions={MODEL_USES} />
        <button className="primary" disabled={!pick || !name.trim()} onClick={() => act(
          () => post("/models/saved", { name, description: desc || null, model_name: n, model_version: v, mission_id: ev ? missionId : null, evaluation_id: ev ?? null }),
          (r) => { onDone?.(); setDesc(""); return `Saved and frozen as “${r.name}”. Any mission can now use it.`; })}>Save and freeze</button>
        {onDone && <button onClick={onDone}>Cancel</button>}
      </div>
      <p className="muted" style={{ margin: "8px 0 0", fontSize: 12.5 }}>Saving freezes the model: its files become read-only and are checked
        every time it is used. Training from it later makes a new model and never changes this one.</p>
    </div>
  );
}

/** Models kept by name, and which one this mission uses to find vehicles. */
function SavedModelsCard({ s, missionId, act }: { s: any; missionId: string; act: Act }) {
  const [adding, setAdding] = useState(false);
  const [usingIn, setUsingIn] = useState<string | null>(null);
  const ws = !!s.workspace;
  const saved: any[] = s.saved_models ?? [];
  const use = (name: string | null) => act(() => api(`/missions/${missionId}/vehicle-model`, { method: "PUT", body: { saved: name } }),
    () => name ? `This mission now finds vehicles with “${name}” in new images.` : "This mission now uses the model in production use.");
  return (
    <div className="card">
      <div className="row" style={{ justifyContent: "space-between" }}>
        <h2 style={{ margin: 0 }}>Saved models</h2>
        {!adding && <button onClick={() => setAdding(true)}>Save a model…</button>}
      </div>
      <p className="muted">When a model is good enough and you do not need to keep training it, save it by name. Any mission can then
        process its images with it, so you can keep one model for cars at night, another for a busy junction, and so on.
        {!ws && <>This mission uses: <b>{s.mission_model ?? "the model in production use"}</b>.</>}</p>
      {adding && <SaveForm s={s} missionId={missionId} act={act} onDone={() => setAdding(false)} />}
      {usingIn && <UseInMissions s={s} act={act} model={{ saved: usingIn }} onDone={() => setUsingIn(null)} />}
      {saved.length === 0 ? <div className="muted">No saved models yet.</div> : (
        <div className="savedgrid" style={{ marginTop: 10 }}>
          {saved.map((x) => {
            const o = x.summary?.overall;
            const mine = s.mission_model && s.mission_model.toLowerCase() === x.name.toLowerCase();
            return <div key={x.id} className="card">
              <div className="row" style={{ justifyContent: "space-between", alignItems: "flex-start" }}>
                <h3 className="bidi">{x.name}</h3>
                <span className="badge" title="Read-only files, checked by checksum every time it is used">🔒 frozen</span>
              </div>
              {x.description && <div className="bidi" style={{ fontSize: 13, marginBottom: 4 }}>{x.description}</div>}
              <div className="muted" style={{ fontSize: 12.5 }}>{x.model_name} {x.model_version}{x.summary?.trained_on ? ` · trained on “${x.summary.trained_on}”` : ""}</div>
              {o && <div style={{ fontSize: 12.5, marginTop: 4 }}>F1 {pct(o.f1)} · precision {pct(o.precision)} · recall {pct(o.recall)} · AP50 {pct(o.ap50)}</div>}
              <div className="muted" style={{ fontSize: 12, marginTop: 4 }}>Saved by {x.author}, {x.created_at.slice(0, 10)}</div>
              {!x.installed && <div className="msg err" style={{ margin: "6px 0 0" }}>Its files are missing or changed; it cannot be used.</div>}
              {x.history?.length > 0 && <details style={{ marginTop: 6 }}><summary className="muted" style={{ fontSize: 12.5 }}>Loss per epoch</summary>
                <LossChart history={x.history} height={180} /></details>}
              <div className="row" style={{ marginTop: 8 }}>
                {ws ? <>
                  {(s.missions as any[]).filter((mm) => mm.vehicle_model === x.name).length > 0 && <span className="badge ok">
                    Used by {(s.missions as any[]).filter((mm) => mm.vehicle_model === x.name).map((mm) => mm.name).join(", ")}</span>}
                  <button className="primary" disabled={!x.installed} onClick={() => setUsingIn(x.name)}>Use in missions…</button></>
                  : mine ? <><span className="badge ok">Used by this mission</span><button onClick={() => use(null)}>Stop using</button></>
                  : <button className="primary" disabled={!x.installed} onClick={() => use(x.name)}>Use for this mission</button>}
                <button className="danger" onClick={() => {
                  if (window.confirm(`Take “${x.name}” off the saved list? Its files stay on this computer.`))
                    act(() => api(`/models/saved/${encodeURIComponent(x.name)}`, { method: "DELETE" }), () => `“${x.name}” is no longer saved.`);
                }}>Remove</button>
              </div>
            </div>;
          })}
        </div>)}
    </div>
  );
}

/** The run mode card on its own, for the mission's setup page: chosen once, before the learning runs. */
export function MissionRunMode({ missionId }: { missionId: string }) {
  const [s, setS] = useState<any>(null);
  const [msg, setMsg] = useState<{ kind: string; text: string } | null>(null);
  const load = useCallback(async () => setS(await api(`/missions/${missionId}/learning`)), [missionId]);
  useEffect(() => { load().catch(() => undefined); }, [load]);
  const act: Act = async (fn, ok) => {
    setMsg(null);
    try { const r = await fn(); if (ok) setMsg({ kind: "ok", text: ok(r) }); await load(); }
    catch (e) { setMsg({ kind: "err", text: (e as ApiError).message }); }
  };
  if (!s) return null;
  return <div className="grid" style={{ gap: 8 }}><RunModeCard s={s} missionId={missionId} act={act} />{msg && <div className={`msg ${msg.kind}`}>{msg.text}</div>}</div>;
}

/** Run mode: the operator decides each step, or the automatic loop runs rounds and adopts a better model by itself. */
function RunModeCard({ s, missionId, act }: { s: any; missionId: string; act: Act }) {
  const a = s.auto ?? { run_mode: "manual", auto_min_reviews: 20, auto_epochs: 30, new_reviews: 0, history: [] };
  const [mode, setMode] = useState<string>(a.run_mode);
  const [need, setNeed] = useState<number>(a.auto_min_reviews);
  const [epochs, setEpochs] = useState<number>(a.auto_epochs);
  const [fresh, setFresh] = useState<boolean>(!!a.analyse_new);
  const [teach, setTeach] = useState<string>(a.teacher ?? "none");
  const reset = () => { setMode(a.run_mode); setNeed(a.auto_min_reviews); setEpochs(a.auto_epochs); setFresh(!!a.analyse_new); setTeach(a.teacher ?? "none"); };
  useEffect(reset, [a.run_mode, a.auto_min_reviews, a.auto_epochs, a.analyse_new, a.teacher]);
  const changed = mode !== a.run_mode || need !== a.auto_min_reviews || epochs !== a.auto_epochs || fresh !== !!a.analyse_new
    || teach !== (a.teacher ?? "none");
  const save = () => act(() => api(`/missions/${missionId}/run-mode`, { method: "PUT", body: {
    run_mode: mode, auto_min_reviews: need, auto_epochs: epochs, teacher: teach, ...(s.video ? { analyse_new: fresh } : {}) } }),
    (r) => (r.run_mode === "auto" ? `Full auto is on. ${AUTO_STATE[r.status?.state] ?? ""}` : "Manual decisions: nothing trains or changes model by itself.")
      + (s.video ? (r.analyse_new || r.run_mode === "auto" ? " New videos in the input folder are analysed as they arrive, with this mission's model."
        : " New videos wait in the catalog until you tick them.") : ""));
  return (
    <div className="card runmode">
      <h2 style={{ marginTop: 0 }}>Run mode</h2>
      <div className="seg" role="radiogroup" aria-label="Run mode">
        {[["manual", "Manual decisions", "You freeze datasets, train, compare and choose the model."],
          ["auto", "Full auto", "Rounds run by themselves; a new model is used only if it clearly did better."]].map(([k, t, d]) => (
          <button key={k} role="radio" aria-checked={mode === k} className={mode === k ? "on" : ""} onClick={() => setMode(k)}>
            <strong>{t}</strong><small>{d}</small></button>))}
      </div>
      {mode === "auto" && (
        <div className="row" style={{ marginTop: 8 }}>
          <label>Start a round after
            <select value={need} onChange={(e) => setNeed(Number(e.target.value))}>
              {withValue([5, 10, 20, 50, 100, 200, 500], need).map((n) => <option key={n} value={n}>{n} new review decisions</option>)}
            </select></label>
          <label>Each round trains
            <select value={epochs} onChange={(e) => setEpochs(Number(e.target.value))}>
              {withValue([10, 20, 30, 50, 100], epochs).map((n) => <option key={n} value={n}>{n} epochs{n === 30 ? " (recommended)" : ""}</option>)}
            </select></label>
          <label>Learn from
            <select value={teach} onChange={(e) => setTeach(e.target.value)}>
              {TEACHERS.map(([k, t]) => <option key={k} value={k}>{t}</option>)}
            </select></label>
        </div>)}
      {mode === "auto" && teach === "sam3" && <p className="muted">SAM 3.1 labels new {s.video ? "recordings" : "images"} nobody
        approved (up to 600 {s.video ? "frames" : "images"} a round), then the model trains on them together with your reviews. A round
        also starts when new {s.video ? "recordings arrive" : `images (${need}) arrive`}, not only after reviews. Your decisions always win over SAM's, and
        the model is judged on your own reviews only.</p>}
      {s.video && (
        <div className="row" style={{ marginTop: 8 }}>
          <label>New videos in the input folder
            <select value={mode === "auto" || fresh ? "auto" : "wait"} disabled={mode === "auto"} onChange={(e) => setFresh(e.target.value === "auto")}>
              <option value="auto">Analyse them as they arrive, with this mission's model</option>
              <option value="wait">Wait until I tick them in the catalog</option>
            </select></label>
          {mode === "auto" && <span className="muted small">Always so in full auto.</span>}
        </div>)}
      {mode === "auto" && <p className="muted">In full auto, once enough new decisions have built up (confirmed or rejected events,
        approved images or recordings, corrected boxes), a dataset version is frozen, the model this mission uses is trained further
        and both are tested on the same test images. The mission switches to the new model only if it scored clearly better than the one in use; otherwise
        it keeps its model and the data carries over to the next round. The model in production use for other missions never
        changes by itself. To undo a switch, choose the earlier model under Saved models.</p>}
      {a.run_mode === "auto" && !changed && <p><strong>{a.new_reviews}</strong> of {a.auto_min_reviews} new decisions toward the next round.</p>}
      {changed && <div className="row"><button className="primary" onClick={save}>Save run mode</button>
        <button onClick={reset}>Cancel</button></div>}
      {a.history.length > 0 && (
        <details style={{ marginTop: 8 }}>
          <summary>What the automatic loop did ({a.history.length})</summary>
          <table className="t"><thead><tr><th>When (UTC)</th><th>What</th></tr></thead>
            <tbody>{a.history.map((h: any) => <tr key={h.id}><td className="mono">{h.created_at.replace("T", " ").replace("Z", "")}</td><td>{autoText(h)}</td></tr>)}</tbody></table>
        </details>)}
    </div>
  );
}

/** The choices, plus the value saved earlier when it is not one of them. */
const withValue = (opts: number[], v: number) => (opts.includes(v) ? opts : [...opts, v].sort((a, b) => a - b));

const AUTO_STATE: Record<string, string> = {
  waiting: "It waits for more review decisions before the first round.", teaching: "SAM 3.1 is labelling; a round trains after it.", busy: "It starts a round when the current job ends.",
  blocked: "Training is not available on this computer yet; see the training card.", training: "A round has started.",
  skipped: "The new dataset version has no training frames yet.", failed: "The last step failed; see what the loop did.",
};

function autoText(h: any): string {
  const d = h.detail ?? {};
  switch (h.action) {
    case "mode": return d.run_mode === "auto" ? `Full auto turned on by ${d.author}` : `Manual decisions chosen by ${d.author}`;
    case "waiting": return `Waiting: ${d.reason}`;
    case "train": return `Round started on dataset version ${d.dataset_id} (${d.epochs} epochs, from ${d.start_from === "coco" ? "the released YOLOX-s" : d.start_from})`;
    case "adopted": return `Better: the mission now uses “${d.saved_as}”${d.previous_model ? ` instead of “${d.previous_model}”` : ""}${d.reason ? ` (${d.reason})` : ""}`;
    case "kept": return `Kept the model in use: ${d.reason}`;
    case "teach": return `SAM 3.1 started labelling what nobody reviewed (${d.untaught} new ${d.untaught === 1 ? "item" : "items"})`;
    case "taught": return `SAM 3.1 labelled ${d.labelled}${d.left ? `; ${d.left} left for the next rounds` : ""}`;
    case "skipped": return `Skipped: ${d.reason}`;
    case "failed": return `Failed (${d.step}): ${d.reason}`;
    default: return h.action;
  }
}
