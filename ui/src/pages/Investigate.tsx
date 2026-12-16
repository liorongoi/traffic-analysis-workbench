import { useCallback, useEffect, useRef, useState } from "react";
import { api, ApiError, Box, Candidate, Item, Obj, Position, post, REVIEW_LABEL } from "../api";
import { go } from "../router";
import { useZoom } from "../components/zoom";
import { loadQuery } from "./Mission";

const VEHICLE_CLASSES = ["car", "truck", "bus", "motorcycle", "bicycle"];
type Sel = { kind: "obj" | "cand"; uid: string } | null;

// Machine, human and candidate marks differ by line style and label, not by colour alone (UX-01).
const STYLE = {
  machine: { stroke: "var(--machine)", dash: "" },
  human: { stroke: "var(--human)", dash: "8 4" },
  candidate: { stroke: "var(--candidate)", dash: "2 4" },
  change: { stroke: "var(--change)", dash: "5 2 1 2" },
  confirmed: { stroke: "var(--human)", dash: "10 3 2 3" },
  plate: { stroke: "var(--plate)", dash: "" },
  plateHuman: { stroke: "var(--plate)", dash: "6 3" },
  fixed: { stroke: "var(--exclude)", dash: "1 3" },
};
const PLATE_REVIEW: Record<string, string> = {
  pending: "not reviewed", confirmed: "confirmed", corrected: "corrected", unreadable: "unreadable (operator)", no_plate: "no plate (operator)",
};

// One letter per origin on the image and in the list: Model, Human, V = differs from the empty road (Vehicle by change).
const LETTER: Record<Obj["origin"], string> = { machine: "M", human: "H", change: "V" };
const ORIGIN_TEXT: Record<Obj["origin"], string> = { machine: "detected", human: "added by operator", change: "found against the empty road" };

const BAND_HINT: Record<string, string> = {
  far: "a vehicle shows as one light with a glow",
  middle: "one light or two lights close together",
  close: "a vehicle's shape should be visible",
};

export default function Investigate({ missionId, versionId }: { missionId: string; versionId: number }) {
  const [item, setItem] = useState<Item | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [sel, setSel] = useState<Sel>(null);
  const [overlays, setOverlays] = useState(true);
  const [showRemoved, setShowRemoved] = useState(false);
  const [drawing, setDrawing] = useState(false);
  const [drawCls, setDrawCls] = useState("car");
  const [drag, setDrag] = useState<{ x0: number; y0: number; x1: number; y1: number } | null>(null);
  const [pickedLights, setPickedLights] = useState<number[]>([]);
  const [help, setHelp] = useState(false);
  // The side panel folds away so the image can take the whole width; the choice is remembered on this computer.
  const [panel, setPanel] = useState<boolean>(() => { try { return localStorage.getItem("twb.inv-panel") !== "off"; } catch { return true; } });
  const togglePanel = () => setPanel((p) => { try { localStorage.setItem("twb.inv-panel", p ? "off" : "on"); } catch { /* this visit only */ } return !p; });
  const [plates, setPlates] = useState<Record<string, any>>({});
  const [drawPlate, setDrawPlate] = useState(false);
  const [plateBox, setPlateBox] = useState<number[] | null>(null);
  const [plateText, setPlateText] = useState("");
  const svgRef = useRef<SVGSVGElement>(null);
  // Space held down turns any drag on the image into panning, as in most image tools.
  const [spaceHeld, setSpaceHeld] = useState(false);
  const [panning, setPanning] = useState(false);
  const panRef = useRef<{ x: number; y: number; moved: boolean } | null>(null);
  const { stageRef, view, size, zoomAt, panBy, centerOn, fit } = useZoom(item != null);
  const q = loadQuery(missionId);

  // The marks of an image come on their own, quickly; where it sits in the list (which takes the whole mission to work
  // out) comes after. An answer for an image no longer shown is dropped, so the marks never sit on another image.
  const shown = useRef(versionId);
  shown.current = versionId;
  const cache = useRef(new Map<number, Item>());
  const [posOf, setPosOf] = useState<{ v: number; p: Position } | null>(null);
  const fetchItem = (v: number) => post<Item>(`/missions/${missionId}/items/${v}?position=false`);
  const fetchPos = (v: number) => post<Position>(`/missions/${missionId}/items/${v}/position?sort=${q.sort}&desc=${q.desc}`, q.filter);
  const keep = (it: Item) => {
    const c = cache.current;
    c.delete(it.id);
    c.set(it.id, it);
    while (c.size > 24) c.delete(c.keys().next().value!);
  };
  const load = useCallback(async () => {
    const v = versionId;
    try {
      const it = await fetchItem(v);
      keep(it);
      if (shown.current !== v) return;
      setItem(it);
      setErr(null);
    } catch (e) { if (shown.current === v) setErr((e as ApiError).message); }
  }, [missionId, versionId]);
  const loadPos = useCallback(async () => {
    const v = versionId;
    try {
      const p = await fetchPos(v);
      // An answer for an image already left still helps while keys are pressed fast (its neighbours are known), but
      // never replaces the answer for the image shown.
      setPosOf((was) => (was && was.v === shown.current && v !== shown.current ? was : { v, p }));
    } catch { /* the buttons stay as they were */ }
  }, [missionId, versionId]);
  // Until the new place in the list arrives, the one before it still knows the images either side of this one.
  const pos: Position | null = (() => {
    if (!posOf) return null;
    if (posOf.v === versionId) return posOf.p;
    const a = posOf.p.around ?? [];
    const i = a.findIndex((x) => x.id === versionId);
    if (i < 0) return null;
    return { ...posOf.p, index: a[i].index, prev: a[i - 1]?.id ?? null, next: a[i + 1]?.id ?? null, next_unreviewed: undefined };
  })();
  const loadPlates = useCallback(async () => {
    try {
      const r = await api(`/missions/${missionId}/plates?version_id=${versionId}&limit=500`);
      setPlates(Object.fromEntries(r.plates.map((p: any) => [p.object_uid, p])));
    } catch { setPlates({}); }        // not a plate recognition mission
  }, [missionId, versionId]);
  useEffect(() => {
    setSel(null); setPickedLights([]); setDrag(null); fit();
    // An image already fetched (the one before or after, fetched ahead) shows its marks at once; a fresh copy follows.
    const ready = cache.current.get(versionId);
    if (ready) setItem(ready);
    load(); loadPos(); loadPlates();
  }, [load, loadPos, loadPlates, fit]);
  // Fetch the images either side ahead of time, marks and picture both, so the next key press shows them together.
  useEffect(() => {
    if (!pos || posOf?.v !== versionId) return;
    for (const v of [pos.next, pos.prev, pos.next_unreviewed]) {
      if (!v || v === versionId || cache.current.has(v)) continue;
      fetchItem(v).then(keep).catch(() => { /* fetched when opened */ });
      new Image().src = `/api/missions/${missionId}/images/${v}`;
    }
  }, [posOf]);
  useEffect(() => {
    setDrawPlate(false); setPlateBox(null); setPlateText("");
    // Bring the selected object's panel into view when it was picked from a long list or the image.
    if (sel) requestAnimationFrame(() => document.querySelector(".side .selcard")?.scrollIntoView({ block: "nearest", behavior: "smooth" }));
  }, [sel?.uid]);

  const run = async (fn: () => Promise<unknown>) => {
    try { await fn(); await load(); loadPos(); } catch (e) { setErr((e as ApiError).message); }
  };
  const base = `/missions/${missionId}/items/${versionId}`;
  const objAct = (uid: string, body: object) => run(() => api(`${base}/objects/${uid}`, { method: "PATCH", body }));
  const candAct = (uid: string, body: object) => run(() => post(`${base}/candidates/${uid}`, body));
  // Approve moves straight on to the next image still to review, so a review is one key per image.
  const [doneMsg, setDoneMsg] = useState<string | null>(null);
  const approve = async () => {
    try {
      await post(`${base}/decision/approve`);
      const next = (posOf?.v === versionId ? posOf.p : await fetchPos(versionId)).next_unreviewed;
      if (next && next !== versionId) go(`/m/${missionId}/i/${next}`);
      else { await load(); loadPos(); setDoneMsg("Every image in this list is reviewed."); }
    } catch (e) { setErr((e as ApiError).message); }
  };
  const markEmpty = (empty: boolean) => run(() => api(`${base}/empty`, { method: "PUT", body: { empty } }));
  const plateAct = (pid: number, body: object) => run(async () => { await post(`/missions/${missionId}/plates/${pid}/revise`, body); await loadPlates(); });

  const CLASSES = item?.classes ?? VEHICLE_CLASSES;
  const selObj = item?.objects.find((o) => sel?.kind === "obj" && o.uid === sel.uid);
  const selCand = item?.candidates.find((c) => sel?.kind === "cand" && c.uid === sel.uid);
  const selPlate = selObj ? plates[selObj.uid] : undefined;
  const drawAny = drawing || drawPlate;

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement).tagName;
      if (!item || tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA" || e.ctrlKey || e.metaKey || e.altKey) return;
      const k = e.key.toLowerCase();
      if (k === " ") { if (!e.repeat) setSpaceHeld(true); }
      else if (k === "+" || k === "=") zoomAt(1.5);
      else if (k === "-" || k === "_") zoomAt(1 / 1.5);
      else if (k === "0") fit();
      else if (k === "k" && pos?.next) go(`/m/${missionId}/i/${pos.next}`);   // K forward, J back
      else if (k === "j" && pos?.prev) go(`/m/${missionId}/i/${pos.prev}`);
      else if (k === "a") approve();
      else if (k === "b") setDrawing((d) => !d);
      else if (k === "h") setOverlays((o) => !o);
      else if (k === "escape") { setDrag(null); setDrawing(false); setDrawPlate(false); setPlateBox(null); setSel(null); setPickedLights([]); setHelp(false); }
      else if (k === "?") setHelp((h) => !h);
      else if (k === "]" || k === "p") togglePanel();
      else if ((k === "delete" || k === "backspace") && selObj) objAct(selObj.uid, { action: selObj.status === "removed" ? "restore" : "remove" });
      else if ((k === "delete" || k === "backspace") && selCand) candAct(selCand.uid, { action: "reject" });
      else if (k === "c" && selCand) candAct(selCand.uid, { action: "confirm", cls: drawCls });
      else if (k === "f" && selCand) candAct(selCand.uid, { action: "persistent" });
      else if (k === "f" && selObj && selObj.origin !== "human" && selObj.status === "present" && !selObj.fixed_target_id) objAct(selObj.uid, { action: "fixed" });
      else if (k === "g" && pickedLights.length) run(() => post(`${base}/regroup`, { light_ids: pickedLights })).then(() => setPickedLights([]));
      else if (/^[1-9]$/.test(k) && Number(k) <= CLASSES.length) {
        const cls = CLASSES[Number(k) - 1];
        setDrawCls(cls);
        if (selObj && selObj.cls !== cls) objAct(selObj.uid, { action: "reclass", cls });
      } else return;
      e.preventDefault();
    };
    const onKeyUp = (e: KeyboardEvent) => { if (e.key === " ") setSpaceHeld(false); };
    const onBlur = () => setSpaceHeld(false);
    window.addEventListener("keydown", onKey);
    window.addEventListener("keyup", onKeyUp);
    window.addEventListener("blur", onBlur);
    return () => { window.removeEventListener("keydown", onKey); window.removeEventListener("keyup", onKeyUp); window.removeEventListener("blur", onBlur); };
  });

  // Screen point to image pixels. Works out the letterboxed, zoomed image area from the drawn size of the layer.
  const toImage = (e: React.PointerEvent) => {
    const r = svgRef.current!.getBoundingClientRect();
    const iw = item!.width ?? 1280, ih = item!.height ?? 720;
    const s = Math.min(r.width / iw, r.height / ih);
    const x = (e.clientX - r.left - (r.width - iw * s) / 2) / s, y = (e.clientY - r.top - (r.height - ih * s) / 2) / s;
    return { x: Math.max(0, Math.min(iw, x)), y: Math.max(0, Math.min(ih, y)) };
  };

  if (err && !item) return <div className="page"><div className="msg err">{err}</div></div>;
  if (!item) return <div className="page muted">Loading…</div>;
  // The marks of the image before stay off this one until its own arrive.
  const current = item.id === versionId;
  const marks = overlays && current;
  const W = item.width ?? 1280, H = item.height ?? 720;
  // Line widths and labels keep their size on screen at every zoom, so a close look shows the pixels, not thicker lines.
  const sw = Math.max(1.5, W / 640) / view.z;
  const zoomed = view.z > 1.001;
  const canPan = spaceHeld || (zoomed && !drawAny);
  // The image area inside the stage at fit, and what part of it is on screen now, both in image pixels.
  const fitScale = size.w && size.h ? Math.min(size.w / W, size.h / H) : 1;
  const imgLeft = (size.w - W * fitScale) / 2, imgTop = (size.h - H * fitScale) / 2;
  const seen = {
    x0: Math.max(0, (-view.tx / view.z - imgLeft) / fitScale), y0: Math.max(0, (-view.ty / view.z - imgTop) / fitScale),
    x1: Math.min(W, ((size.w - view.tx) / view.z - imgLeft) / fitScale), y1: Math.min(H, ((size.h - view.ty) / view.z - imgTop) / fitScale),
  };
  const finishDrag = () => {
    if (!drag) return;
    const box = [Math.min(drag.x0, drag.x1), Math.min(drag.y0, drag.y1), Math.max(drag.x0, drag.x1), Math.max(drag.y0, drag.y1)];
    setDrag(null);
    // The smallest box is measured on screen, so a tiny vehicle can be drawn when zoomed in.
    const min = 3 / view.z;
    if (drawPlate) { if (box[2] - box[0] > min && box[3] - box[1] > min / 3) { setPlateBox(box.map((v) => Math.round(v * 10) / 10)); setDrawPlate(false); } }
    else if (box[2] - box[0] > min && box[3] - box[1] > min) run(() => post(`${base}/objects`, { box: box.map((v) => Math.round(v * 10) / 10), cls: drawCls }));
  };

  const counted = item.objects.filter((o) => o.counted).length + item.candidates.filter((c) => c.status === "confirmed").length;
  const open = item.candidates.filter((c) => c.status === "unresolved");
  const cmin = open.reduce((a, c) => a + c.count_min, 0), cmax = open.reduce((a, c) => a + c.count_max, 0);

  const rect = (b: Box, s: { stroke: string; dash: string }, label: string, selected: boolean, onClick: () => void, faint = false) => (
    <g onClick={(e) => { e.stopPropagation(); if (!drawAny) onClick(); }} style={{ cursor: drawAny ? "crosshair" : "pointer" }} opacity={faint ? 0.45 : 1}>
      <rect x={b[0]} y={b[1]} width={b[2] - b[0]} height={b[3] - b[1]} fill="transparent" stroke={s.stroke}
        strokeWidth={selected ? sw * 2.2 : sw} strokeDasharray={s.dash ? s.dash.split(" ").map((n) => Number(n) * sw).join(" ") : undefined} />
      <text x={b[0]} y={b[1] - 3 * sw} fill={s.stroke} fontSize={11 * sw} paintOrder="stroke" stroke="#000" strokeWidth={2.5 * sw}>{label}</text>
    </g>
  );

  return (
    <div className="page workspace">
      {err && <div className="msg err ws-float">{err}</div>}
      {doneMsg && <div className="msg ok ws-float" role="status">{doneMsg} <a href={`#/m/${missionId}/results`}>Back to results</a></div>}
      <div className={`inv${panel ? "" : " no-panel"}`}>
        <div className="inv-main">
        <div ref={stageRef} className={`stage zoomable${canPan ? " can-pan" : ""}${spaceHeld ? " space" : ""}${panning ? " panning" : ""}`}>
          <div className="stage-layer" style={{ transform: `translate(${view.tx}px, ${view.ty}px) scale(${view.z})` }}>
          <img src={`/api/missions/${missionId}/images/${versionId}`} alt={item.file} draggable={false} />
          <svg ref={svgRef} viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="xMidYMid meet"
            style={{ cursor: canPan ? undefined : drawAny ? "crosshair" : "default" }}
            onPointerDown={(e) => {
              // Pointer capture keeps the drag ours until the button is released, even outside the image,
              // and preventDefault stops the browser from selecting box labels as text and then dragging that text.
              const background = e.target === e.currentTarget || (e.target as Element).tagName === "polygon";
              if (e.button === 1 || (e.button === 0 && (spaceHeld || (zoomed && !drawAny && background)))) {
                e.preventDefault();
                e.currentTarget.setPointerCapture(e.pointerId);
                panRef.current = { x: e.clientX, y: e.clientY, moved: false };
                setPanning(true);
              } else if (e.button === 0 && drawAny) {
                e.preventDefault();
                e.currentTarget.setPointerCapture(e.pointerId);
                const p = toImage(e);
                setDrag({ x0: p.x, y0: p.y, x1: p.x, y1: p.y });
              }
            }}
            onPointerMove={(e) => {
              const pan = panRef.current;
              if (pan) {
                const dx = e.clientX - pan.x, dy = e.clientY - pan.y;
                if (Math.abs(dx) + Math.abs(dy) > 2) pan.moved = true;
                panRef.current = { ...pan, x: e.clientX, y: e.clientY };
                panBy(dx, dy);
              } else if (drag) { const p = toImage(e); setDrag({ ...drag, x1: p.x, y1: p.y }); }
            }}
            onPointerUp={() => { if (panRef.current) setPanning(false); else finishDrag(); }}
            onPointerCancel={() => { panRef.current = null; setPanning(false); setDrag(null); }}
            onClick={() => {
              const pan = panRef.current;
              panRef.current = null;
              if (!drawAny && !pan?.moved) setSel(null);
            }}>
            <defs>
              <pattern id="hatch" width={10 * sw} height={10 * sw} patternTransform="rotate(45)" patternUnits="userSpaceOnUse">
                <line x1="0" y1="0" x2="0" y2={10 * sw} stroke="var(--exclude)" strokeWidth={sw} />
              </pattern>
            </defs>
            {marks && item.regions.map((r) => (
              <polygon key={r.uid} points={r.polygon.map((p) => p.join(",")).join(" ")}
                fill={r.kind === "exclude" ? "url(#hatch)" : "rgba(90,150,255,0.10)"}
                stroke={r.kind === "exclude" ? "var(--exclude)" : "var(--include)"} strokeWidth={sw} pointerEvents="none" />
            ))}
            {marks && item.bands?.rows && [["far", 0, item.bands.rows.far_until_row], ["middle", item.bands.rows.far_until_row, item.bands.rows.close_from_row],
              ["close", item.bands.rows.close_from_row, H]].map(([name, y0, y1]) => {
              const a = Math.max(0, Math.min(H, y0 as number)), b = Math.max(0, Math.min(H, y1 as number));
              if (b - a < 1) return null;
              return <g key={name as string} pointerEvents="none">
                {a > 0 && <line x1={0} x2={W} y1={a} y2={a} stroke="var(--band)" strokeWidth={sw} strokeDasharray={`${10 * sw} ${6 * sw}`} />}
                <text x={W - 6 * sw} y={a + 14 * sw} textAnchor="end" fill="var(--band)" fontSize={12 * sw} paintOrder="stroke" stroke="#000" strokeWidth={2.5 * sw}>{name as string}</text>
              </g>;
            })}
            {marks && (item.fixed_targets ?? []).map((t) => (
              <g key={`ft${t.id}`} pointerEvents="none">
                <rect x={t.box[0]} y={t.box[1]} width={t.box[2] - t.box[0]} height={t.box[3] - t.box[1]} fill="transparent"
                  stroke={STYLE.fixed.stroke} strokeWidth={sw} strokeDasharray={`${1 * sw} ${3 * sw}`} />
                <text x={t.box[0]} y={t.box[3] + 11 * sw} fill={STYLE.fixed.stroke} fontSize={10 * sw} paintOrder="stroke" stroke="#000" strokeWidth={2.5 * sw}>fixed</text>
              </g>
            ))}
            {marks && item.objects.filter((o) => o.status === "present" || showRemoved).map((o: Obj) => rect(
              o.box, STYLE[o.origin],
              `${LETTER[o.origin]} ${o.cls}${o.score != null && o.correction === "none" ? " " + o.score.toFixed(2) : ""}${o.status === "removed" ? " removed" : ""}${o.in_region === 0 ? " (outside region)" : ""}`,
              sel?.kind === "obj" && sel.uid === o.uid, () => setSel({ kind: "obj", uid: o.uid }), o.status === "removed" || o.in_region === 0))}
            {marks && item.candidates.filter((c) => c.status === "unresolved" || c.status === "confirmed").map((c: Candidate) => rect(
              c.box, c.status === "confirmed" ? STYLE.confirmed : STYLE.candidate,
              c.status === "confirmed" ? `C ${c.cls ?? "car"}` : `? ${c.count_min === c.count_max ? c.count_min : `${c.count_min}–${c.count_max}`}`,
              sel?.kind === "cand" && sel.uid === c.uid, () => setSel({ kind: "cand", uid: c.uid })))}
            {marks && Object.values(plates).filter((p: any) => (p.operator_box || p.box) && p.review !== "no_plate").map((p: any) => {
              const b = p.operator_box ?? p.box;
              const label = p.readability === "unreadable" ? "plate unreadable" : p.text ?? p.machine_display ?? "";
              return <g key={`pl${p.id}`} pointerEvents="none">
                <rect x={b[0]} y={b[1]} width={b[2] - b[0]} height={b[3] - b[1]} fill="transparent" stroke={STYLE.plate.stroke} strokeWidth={sw}
                  strokeDasharray={p.operator_box ? `${6 * sw} ${3 * sw}` : undefined} />
                <text x={b[0]} y={b[3] + 11 * sw} fill={STYLE.plate.stroke} fontSize={11 * sw} paintOrder="stroke" stroke="#000" strokeWidth={2.5 * sw} direction="ltr" unicodeBidi="plaintext">{label}</text>
              </g>;
            })}
            {plateBox && <rect x={plateBox[0]} y={plateBox[1]} width={plateBox[2] - plateBox[0]} height={plateBox[3] - plateBox[1]} fill="rgba(255,216,77,.15)"
              stroke={STYLE.plate.stroke} strokeWidth={sw * 1.5} strokeDasharray={`${6 * sw} ${3 * sw}`} pointerEvents="none" />}
            {marks && selCand && item.lights.map((l) => (
              <circle key={l.id} cx={l.cx} cy={l.cy} r={Math.max(4 * sw, Math.sqrt(l.area))} fill="none"
                stroke={pickedLights.includes(l.id) ? "var(--human)" : selCand.member_ids.includes(l.id) ? "var(--candidate)" : "rgba(255,255,255,.5)"}
                strokeWidth={sw} style={{ cursor: "pointer" }}
                onClick={(e) => { e.stopPropagation(); setPickedLights((p) => p.includes(l.id) ? p.filter((x) => x !== l.id) : [...p, l.id]); }} />
            ))}
            {drag && <rect x={Math.min(drag.x0, drag.x1)} y={Math.min(drag.y0, drag.y1)} width={Math.abs(drag.x1 - drag.x0)} height={Math.abs(drag.y1 - drag.y0)}
              fill={drawPlate ? "rgba(255,216,77,.15)" : "rgba(90,208,138,.15)"} stroke={drawPlate ? "var(--plate)" : "var(--human)"} strokeWidth={sw} strokeDasharray={`${8 * sw} ${4 * sw}`} />}
          </svg>
          </div>
          {overlays && !current && <div className="stage-note quiet" role="status">Loading this image's results…</div>}
          {!overlays && <div className="stage-note quiet" role="status">Results hidden <span className="muted">press</span> <kbd>H</kbd> <span className="muted">to show</span></div>}
          {zoomed && size.w > 0 && (
            <div className="minimap" title="Where you are in the image. Click to move there."
              style={{ width: 168, height: 168 * H / W }}
              onPointerDown={(e) => {
                e.stopPropagation();
                const r = e.currentTarget.getBoundingClientRect();
                const ix = (e.clientX - r.left) / r.width * W, iy = (e.clientY - r.top) / r.height * H;
                centerOn(imgLeft + ix * fitScale, imgTop + iy * fitScale);
              }}>
              <img src={`/api/missions/${missionId}/images/${versionId}`} alt="" draggable={false} />
              <div className="minimap-view" style={{
                left: `${seen.x0 / W * 100}%`, top: `${seen.y0 / H * 100}%`,
                width: `${Math.max(0, seen.x1 - seen.x0) / W * 100}%`, height: `${Math.max(0, seen.y1 - seen.y0) / H * 100}%`,
              }} />
            </div>
          )}
          <div className="zoombar" role="toolbar" aria-label="Zoom">
            <button className="icon" onClick={() => zoomAt(1 / 1.5)} disabled={!zoomed} title="Zoom out (−)" aria-label="Zoom out">
              <svg viewBox="0 0 16 16" width="14" height="14" aria-hidden="true"><path d="M3 8h10" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" /></svg>
            </button>
            <button className="zoom-level" onClick={fit} disabled={!zoomed} title="Fit the whole image (0)">{Math.round(view.z * 100)}%</button>
            <button className="icon" onClick={() => zoomAt(1.5)} disabled={view.z >= 9.99} title="Zoom in (+)" aria-label="Zoom in">
              <svg viewBox="0 0 16 16" width="14" height="14" aria-hidden="true"><path d="M3 8h10M8 3v10" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" /></svg>
            </button>
            <span className="zoombar-sep" aria-hidden="true" />
            <button className={`icon${overlays ? "" : " off"}`} onClick={() => setOverlays(!overlays)} aria-pressed={!overlays}
              title={`${overlays ? "Hide" : "Show"} results (H)`} aria-label={`${overlays ? "Hide" : "Show"} results`}>
              {overlays
                ? <svg viewBox="0 0 16 16" width="15" height="15" aria-hidden="true"><path d="M1.5 8s2.4-4.5 6.5-4.5S14.5 8 14.5 8 12.1 12.5 8 12.5 1.5 8 1.5 8Z" fill="none" stroke="currentColor" strokeWidth="1.4" /><circle cx="8" cy="8" r="2" fill="currentColor" /></svg>
                : <svg viewBox="0 0 16 16" width="15" height="15" aria-hidden="true"><path d="M1.5 8s2.4-4.5 6.5-4.5S14.5 8 14.5 8 12.1 12.5 8 12.5 1.5 8 1.5 8Z" fill="none" stroke="currentColor" strokeWidth="1.4" /><path d="M2.5 13.5l11-11" stroke="currentColor" strokeWidth="1.4" strokeLinecap="round" /></svg>}
            </button>
          </div>
          {zoomed && !panning && <div className="zoom-hint muted">{drawAny ? <>Hold <kbd>Space</kbd> and drag to move</> : <>Drag to move, scroll to zoom</>}</div>}
        </div>
        {(pos?.around?.length ?? 0) > 1 && (
          <nav className="film" aria-label="Nearby images">
            {pos!.around!.map((a) => (
              <a key={a.id} href={`#/m/${missionId}/i/${a.id}`} className={a.id === versionId ? "cur" : ""} aria-current={a.id === versionId ? "true" : undefined}
                title={`Image ${a.index}: ${a.processing_state !== "done" ? a.processing_state : REVIEW_LABEL[a.review_status as keyof typeof REVIEW_LABEL] ?? a.review_status}`}>
                <img src={`/api/missions/${missionId}/thumbs/${a.id}?w=192`} alt={`Image ${a.index}`} loading="lazy" draggable={false} />
                <i className={a.processing_state !== "done" ? "wait" : a.review_status === "unreviewed" ? "" : "done"} aria-hidden="true" />
                <span aria-hidden="true">{a.index}</span>
              </a>
            ))}
          </nav>
        )}
        </div>
        {panel && <aside className="side">
          <div className="card">
            <div className="mono bidi" style={{ wordBreak: "break-all" }}>{item.file}</div>
            {/* Local time first, as people think; the UTC the app keeps is one hover away. */}
            <div className="muted" style={{ marginTop: 4 }} title={`UTC ${item.capture_utc} (${item.capture_precision} precision) · ${item.zone}`}>
              <span className="mono">{item.local?.time.replace("T", " ").slice(0, 19)}</span> {item.local?.abbreviation} · view <b>{item.view.name ?? "none"}</b>
              {item.view.regions_applied === false ? " (regions not applied)" : ""} · {item.condition?.condition ?? ""}
            </div>
            {item.view_assignment_history.length > 0 && <details style={{ marginTop: 6 }}>
              <summary>View assignment history</summary>
              <ul className="muted">{item.view_assignment_history.map((entry, i) => <li key={`${entry.created_at}-${i}`}>
                {entry.created_at} · {entry.method} · {entry.view_id == null ? "unassigned" : `view ${entry.view_id}`} · {entry.author} · {entry.reason}
              </li>)}</ul>
            </details>}
            <div className="row" style={{ marginTop: 8 }}>
              <span className={`badge ${item.review_status}`}>{REVIEW_LABEL[item.review_status]}</span>
              <span className="badge">{item.processing_state}</span>
            </div>
            {item.error && <div className="msg err">{item.error}</div>}
            {item.runs && item.runs.length > 0 && <div className="muted" style={{ marginTop: 6 }}>
              Found by <b>{item.runs[0].detector.label}</b> (run {item.runs[0].run_id}{item.runs[0].model ? `, ${item.runs[0].model}` : ""})
              {item.runs.length > 1 && <details style={{ marginTop: 4 }}>
                <summary>{item.runs.length - 1} earlier run{item.runs.length > 2 ? "s" : ""} of this image</summary>
                <ul>{item.runs.slice(1).map((r) => <li key={r.run_id}>Run {r.run_id} · {r.detector.label}: {r.detections} box{r.detections === 1 ? "" : "es"}
                  {r.detections > 0 ? ` (${Object.entries(r.by_class).map(([c, n]) => `${n} ${c}`).join(", ")})` : ""}</li>)}</ul>
              </details>}
            </div>}
            {item.view.id != null && item.processing_state === "done" && (
              <div className="empty-toggle">
                <label className="row">
                  <input type="checkbox" checked={item.empty_background} onChange={(e) => markEmpty(e.target.checked)} />
                  <span>Empty road: use as this view's {item.condition?.condition ?? ""} background</span>
                </label>
                {item.empty_background && <a href={`#/m/${missionId}/regions/${item.view.id}`} className="muted">See the backgrounds →</a>}
              </div>
            )}
          </div>
          <div className="card grid cols-2" style={{ gridTemplateColumns: cmax || item.candidates.length ? "1fr 1fr" : "1fr" }}>
            <div className="stat"><div className="n">{counted}</div><div className="l">vehicles in this image</div></div>
            {(cmax > 0 || item.candidates.length > 0) && <div className="stat"><div className="n">{cmax ? `${cmin}–${cmax}` : 0}</div><div className="l">unresolved night candidates (not counted)</div></div>}
          </div>
          {selObj && (
            <div className="card selcard">
              <h3>Selected: {ORIGIN_TEXT[selObj.origin]} {selObj.cls}</h3>
              {selObj.found_by && <div className="muted">Found by {selObj.found_by}{selObj.score != null ? `, score ${selObj.score.toFixed(2)}` : ""}</div>}
              {selObj.machine_cls && selObj.machine_cls !== selObj.cls && <div className="muted">{selObj.origin === "change" ? "Found as" : "Detector said"} {selObj.machine_cls}</div>}
              {selObj.origin === "change" && <div className="muted">This part of the road differs from the view's empty background{selObj.machine_cls === "vehicle" ? "; SAM 3.1 did not tell its type, so choose one if you can" : ""}.</div>}
              <div className="row" style={{ marginTop: 6 }}>
                <select value={selObj.cls} onChange={(e) => { objAct(selObj.uid, { action: "reclass", cls: e.target.value }); e.target.blur(); }}>{CLASSES.map((c) => <option key={c}>{c}</option>)}</select>
                <button className="danger" onClick={() => objAct(selObj.uid, { action: selObj.status === "removed" ? "restore" : "remove" })}>
                  {selObj.status === "removed" ? "Restore" : "Not a vehicle"} <kbd>Del</kbd></button>
              </div>
              {selObj.fixed_target_id ? (
                <div className="muted" style={{ marginTop: 6 }}>Left out: this place is marked as a fixed target. “Restore” keeps this one box;
                  {" "}<button className="linkish" onClick={() => run(() => api(`/missions/${missionId}/fixed-targets/${selObj.fixed_target_id}`, { method: "DELETE" }))}>
                    remove the fixed target</button> to bring back every box there.</div>
              ) : selObj.origin !== "human" && selObj.status === "present" && (
                <div className="row" style={{ marginTop: 6 }}>
                  <button title="A street light, a sign or anything else that never moves: boxes at this place are left out in every image of this camera, now and in later runs"
                    onClick={() => objAct(selObj.uid, { action: "fixed" })}>Fixed target (street light, sign) <kbd>F</kbd></button>
                </div>
              )}
            </div>
          )}
          {selObj && selPlate && (
            <div className="card">
              <h3>Plate</h3>
              {(selPlate.operator_box || selPlate.box) && <img className="pl" style={{ maxWidth: "100%" }} alt="plate"
                src={selPlate.operator_box ? `/api/missions/${missionId}/crops/${versionId}?box=${selPlate.operator_box.join(",")}&h=56` : `/api/missions/${missionId}/plates/${selPlate.id}/crop?h=56`} />}
              <div className="row" style={{ marginTop: 4 }}>
                <span className="platetext"><bdi>{selPlate.readability === "unreadable" ? "unreadable" : selPlate.text ?? "–"}</bdi></span>
                {selPlate.readability && <span className="badge">{selPlate.readability}</span>}
                <span className="badge">{PLATE_REVIEW[selPlate.review]}</span>
                {selPlate.evaluation_only && <span className="badge flag">evaluation only</span>}
              </div>
              <div className="muted" style={{ fontSize: 12.5 }}>
                {selPlate.outcome === "read" ? <>Machine: <bdi className="mono">{selPlate.machine_display ?? "–"}</bdi> ({selPlate.machine_readability})</> :
                  selPlate.outcome === "no_plate_found" ? "The plate finder found no plate on this vehicle." :
                  selPlate.outcome === "vehicle_too_small" ? "The vehicle is too small; no plate was looked for." : "The plate is too small to read."}
                {selPlate.operator_box && " Box drawn by an operator."}
              </div>
              {selPlate.reasons.length > 0 && <ul className="reasons" style={{ margin: "4px 0" }}>{selPlate.reasons.map((r: string, i: number) => <li key={i}>{r}</li>)}</ul>}
              <div className="row" style={{ gap: 4, marginTop: 6 }}>
                <button disabled={selPlate.machine_readability !== "full"} onClick={() => plateAct(selPlate.id, { action: "confirm" })}>Confirm</button>
                <button onClick={() => plateAct(selPlate.id, { action: "unreadable" })}>Unreadable</button>
                <button onClick={() => plateAct(selPlate.id, { action: "no_plate" })}>No plate</button>
                {selPlate.review !== "pending" && <button onClick={() => plateAct(selPlate.id, { action: "reopen" })}>Reopen</button>}
              </div>
              <div className="row" style={{ gap: 4, marginTop: 6 }}>
                <button className={drawPlate ? "primary" : ""} onClick={() => { setDrawing(false); setDrawPlate(!drawPlate); }}>
                  {drawPlate ? "Drag around the plate…" : plateBox ? "Redraw plate box" : "Draw plate box"}</button>
                {plateBox && <button onClick={() => setPlateBox(null)}>Clear box</button>}
              </div>
              <div className="row" style={{ gap: 4, marginTop: 6 }}>
                <input dir="auto" placeholder="Type the plate as read" value={plateText} onChange={(e) => setPlateText(e.target.value)} style={{ width: 170 }} />
                <button className="primary" disabled={!plateText.trim()} onClick={() => {
                  plateAct(selPlate.id, { action: "correct", text: plateText, ...(plateBox ? { box: plateBox } : {}) });
                  setPlateText(""); setPlateBox(null);
                }}>Save{plateBox ? " with box" : ""}</button>
              </div>
              <span className="muted" style={{ fontSize: 12 }}>Type only what you can read. If a character is unclear, mark the plate unreadable.</span>
            </div>
          )}
          {selCand && (
            <div className="card selcard">
              <h3>Night candidate: {selCand.kind} of lights</h3>
              <div className="muted">Counts as {selCand.count_min}–{selCand.count_max}. {selCand.alternatives.join("; ")}</div>
              {(selCand.band || selCand.recurrence != null) && <div className="muted" style={{ marginTop: 4 }}>
                {selCand.band && <>Distance: <b>{selCand.band}</b>{BAND_HINT[selCand.band] ? ` (${BAND_HINT[selCand.band]})` : ""}. </>}
                {selCand.recurrence != null && <>Lit at this place in {Math.round(selCand.recurrence * 100)}% of this view's night images.</>}
              </div>}
              {selCand.flags.length > 0 && <div className="row" style={{ marginTop: 4 }}>{selCand.flags.map((f) => <span key={f} className="badge flag">{f.replace(/_/g, " ")}</span>)}</div>}
              <div className="row" style={{ marginTop: 8 }}>
                <button className="primary" onClick={() => candAct(selCand.uid, { action: "confirm", cls: drawCls })}>Vehicle ({drawCls}) <kbd>C</kbd></button>
                <button onClick={() => candAct(selCand.uid, { action: "reject" })}>Not a vehicle <kbd>Del</kbd></button>
                <button onClick={() => candAct(selCand.uid, { action: "persistent" })}
                  title="Lights at this place are left out in every night and dusk image of this camera, lit or not">Fixed light (lamp, sign) <kbd>F</kbd></button>
              </div>
              <p className="muted">To regroup, click lights on the image (circles), then press <kbd>G</kbd>. {pickedLights.length > 0 && `${pickedLights.length} chosen.`}</p>
            </div>
          )}
          <div className="card">
            <div className="row" style={{ justifyContent: "space-between" }}><h3>Objects</h3>
              <label className="row muted"><input type="checkbox" checked={showRemoved} onChange={(e) => setShowRemoved(e.target.checked)} /> show removed</label></div>
            {item.objects.filter((o) => o.status === "present" || showRemoved).map((o) => (
              <div key={o.uid} className={`objrow ${sel?.uid === o.uid ? "sel" : ""}`} onClick={() => setSel({ kind: "obj", uid: o.uid })}>
                <span className="k">{LETTER[o.origin]}</span><span>{o.cls}</span>
                <span className="muted">{o.score != null ? o.score.toFixed(2) : ""} {o.correction !== "none" ? o.correction.replace("_", " ") : ""} {o.in_region === 0 ? "outside region" : ""}</span>
              </div>
            ))}
            {item.candidates.map((c) => (
              <div key={c.uid} className={`objrow ${sel?.uid === c.uid ? "sel" : ""}`} onClick={() => setSel({ kind: "cand", uid: c.uid })}>
                <span className="k">{c.status === "confirmed" ? "C" : "?"}</span><span>{c.kind} of lights</span>
                <span className="muted">{c.status === "unresolved" ? `${c.count_min}–${c.count_max}` : c.status.replace("_", " ")}</span>
              </div>
            ))}
          </div>
          <details className="card legend">
            <summary><h3 style={{ display: "inline" }}>Legend</h3></summary>
            {([["machine", "M  detected by the model"], ["human", "H  drawn by an operator"],
              ...(item.objects.some((o) => o.origin === "change") ? [["change", "V  differs from the empty road (lights count)"]] as const : []),
              ["candidate", "?  night candidate, not counted"], ["confirmed", "C  candidate confirmed by an operator"]] as const).map(([k, l]) => (
              <div key={k}><svg width="36" height="10"><line x1="0" y1="5" x2="36" y2="5" stroke={STYLE[k].stroke} strokeWidth="2" strokeDasharray={STYLE[k].dash} /></svg> {l}</div>
            ))}
            {Object.keys(plates).length > 0 && <div><svg width="36" height="10"><line x1="0" y1="5" x2="36" y2="5" stroke="var(--plate)" strokeWidth="2" /></svg> plate found by the model (dashed: drawn by an operator)</div>}
            <div><svg width="36" height="10"><rect width="36" height="10" fill="url(#hatch)" stroke="var(--exclude)" /></svg> excluded area</div>
            {item.bands?.rows && <div><svg width="36" height="10"><line x1="0" y1="5" x2="36" y2="5" stroke="var(--band)" strokeWidth="2" strokeDasharray="6 4" /></svg> night distance bands: far, middle, close</div>}
          </details>
        </aside>}
      </div>
      <div className="actionbar ws-bar">
        <a className="ws-back" href={`#/m/${missionId}/results`} title="Back to the results table">‹ Results</a>
        <span className="ws-pos"><b>{pos?.index ?? "–"}</b> / {pos?.total ?? "…"}
          {(pos?.unreviewed ?? 0) > 0 && <span className="attn"> · {pos!.unreviewed} to review</span>}</span>
        <span className="sep" aria-hidden="true" />
        <button disabled={!pos?.prev} onClick={() => go(`/m/${missionId}/i/${pos!.prev}`)}>‹ Prev <kbd>J</kbd></button>
        <button disabled={!pos?.next} onClick={() => go(`/m/${missionId}/i/${pos!.next}`)}>Next <kbd>K</kbd> ›</button>
        <span className="sep" aria-hidden="true" />
        <button className={drawing ? "primary" : ""} onClick={() => setDrawing(!drawing)}>{drawing ? "Drag a box…" : "Draw missed"} <kbd>B</kbd></button>
        <select aria-label="Class for a drawn box" value={drawCls} onChange={(e) => { setDrawCls(e.target.value); e.target.blur(); }}>{CLASSES.map((c, i) => <option key={c} value={c}>{i + 1} {c}</option>)}</select>
        <span className="grow" />
        <button className="iconbtn" aria-pressed={!overlays} title="Show or hide the marks on the image (H)" onClick={() => setOverlays(!overlays)}>{overlays ? "Hide marks" : "Show marks"}</button>
        <button className="iconbtn" aria-pressed={panel} title="Show or hide the details panel (])" onClick={togglePanel}>{panel ? "Hide details" : "Details"}</button>
        <button className="iconbtn" onClick={() => setHelp(true)} aria-label="Keyboard shortcuts"><kbd>?</kbd></button>
        <span className="sep" aria-hidden="true" />
        <button className="primary big" onClick={approve} disabled={item.processing_state !== "done"}
          title="Approve means every vehicle inside the included regions is marked correctly. The image can then train and test models, and unmarked areas count as road with no vehicle.">{pos?.next_unreviewed && pos.next_unreviewed !== versionId ? "Approve and next" : "Approve"} <kbd>A</kbd></button>
      </div>
      {help && (
        <div className="dialog-bg" onClick={() => setHelp(false)}>
          <div className="dialog" onClick={(e) => e.stopPropagation()}>
            <h2>Keyboard shortcuts</h2>
            <table className="t"><tbody>
              {[["K / J", "Next / previous image"], ["A", "Approve this image and move on to the next one to review"], ["B", "Draw a box for a missed vehicle"], ["Del", "Reject the selected object or candidate"],
                ["C", "Confirm the selected candidate as a vehicle"],
                ["F", "Mark the selected box or lights as a fixed target (street light, sign): left out at this place in every image of this camera"], ["G", "Group the chosen lights into one candidate"], ["1–" + CLASSES.length, "Set class: " + CLASSES.join(", ")],
                ["H", "Hide or show results on the image"], ["Scroll, + / −", "Zoom in or out around the pointer"], ["0", "Fit the whole image"],
                ["Space + drag", "Move around when zoomed in (or drag with the middle button)"], ["Esc", "Cancel drawing or selection"], ["?", "This help"]].map(([k, v]) => <tr key={k}><td><kbd>{k}</kbd></td><td>{v}</td></tr>)}
            </tbody></table>
          </div>
        </div>
      )}
    </div>
  );
}
