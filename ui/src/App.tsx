import { lazy, Suspense, useEffect, useState } from "react";
import { useRoute } from "./router";
import { api } from "./api";
import Logo from "./Logo";
import JumpBar from "./components/JumpBar";
import PasswordButton from "./components/PasswordButton";
import Missions from "./pages/Missions";
// Each screen loads when it is first opened, so the app starts with the missions list alone.
const Wizard = lazy(() => import("./pages/Wizard"));
const QuickStart = lazy(() => import("./pages/QuickStart"));
const MissionPage = lazy(() => import("./pages/Mission"));
const Investigate = lazy(() => import("./pages/Investigate"));
const RegionEditor = lazy(() => import("./pages/RegionEditor"));
const Settings = lazy(() => import("./pages/Settings"));
const GeoPlace = lazy(() => import("./pages/GeoPlace"));
const Training = lazy(() => import("./pages/Training"));

export default function App() {
  const route = useRoute();
  const [section, id, sub, extra] = route;
  const inSettings = section === "settings" || section === "formats" || section === "workers";
  let body;
  if (section === "new" && id === "full") body = <Wizard />;
  else if (section === "new") body = <QuickStart />;
  else if (section === "settings") body = <Settings section={id} />;
  else if (section === "training") body = <Training dataFrom={id} />;
  // A mission's Learning tab is gone: everything it did is on the Training page, with that mission chosen.
  else if (section === "m" && id && sub === "learning") body = <Redirect to={`training/${id}`} />;
  // Older links: these pages now live in Settings.
  else if (section === "formats" || section === "workers") body = <Settings section={section} />;
  else if (section === "m" && id && sub === "i" && extra) body = <Investigate missionId={id} versionId={Number(extra)} />;
  else if (section === "m" && id && sub === "map" && extra) body = <GeoPlace key={`${id}-${extra}`} missionId={id} versionId={Number(extra)} />;
  else if (section === "m" && id && sub === "regions" && extra) body = <RegionEditor missionId={id} viewId={Number(extra)} />;
  else if (section === "m" && id) body = <MissionPage missionId={id} tab={sub ?? "overview"} extra={extra} />;
  else body = <Missions />;

  return (
    <>
      <a className="skip-link" href="#main-content">Skip to content</a>
      <header className="top">
        <a className="brand" href="#/" aria-label="LanePulse home">
          <Logo />
          <span className="brand-wordmark"><strong>LanePulse</strong><small>Traffic intelligence</small></span>
        </a>
        <a className={`gear${inSettings ? " on" : ""}`} href="#/settings" title="Settings: one-time setup for this workstation"
          aria-label="Settings" aria-current={inSettings ? "page" : undefined}><GearIcon /></a>
        <div id="top-slot" className="top-slot" />
        <nav className="top-nav" aria-label="Main navigation">
          <a href="#/" aria-current={section === "m" ? "true" : section !== "new" && section !== "training" && !inSettings ? "page" : undefined}>Missions</a>
          <a href="#/training" aria-current={section === "training" ? "page" : undefined}>Training</a>
          <a href="#/new" aria-current={section === "new" ? "page" : undefined}>New mission</a>
        </nav>
        <div className="top-tools">
          <JumpBar />
          <Status />
          <Clock />
          <Version />
          <PasswordButton />
        </div>
      </header>
      <main id="main-content"><Suspense fallback={<div className="page muted">Loading…</div>}>{body}</Suspense></main>
    </>
  );
}

const ACCEL: Record<string, string> = { cuda: "GPU ready", directml: "GPU ready", coreml: "Apple GPU ready", cpu: "Running on CPU" };

/** Where models run, and whether any mission is processing right now. */
function Status() {
  const [text, setText] = useState<{ label: string; busy: boolean } | null>(null);
  useEffect(() => {
    let live = true;
    const load = () => Promise.all([api("/system"), api("/missions?brief=true")]).then(([sys, ms]) => {
      if (!live) return;
      const busy = (ms.missions as any[]).filter((m) => m.job?.state === "running").length;
      const where = sys.runtime ? ACCEL[sys.runtime.accelerator] ?? sys.runtime.accelerator : "Detector idle";
      setText({ label: busy ? `${busy} processing · ${where}` : where, busy: busy > 0 });
    }).catch(() => { if (live) setText(null); });
    load();
    const t = window.setInterval(() => { if (!document.hidden) load(); }, 15000);
    return () => { live = false; window.clearInterval(t); };
  }, []);
  if (!text) return null;
  return <span className={`status-dot${text.busy ? " busy" : ""}`} role="status"><i aria-hidden="true" />{text.label}</span>;
}

/** Local time and UTC side by side: capture times in this app are in UTC, and people think in local time. */
function Clock() {
  const [now, setNow] = useState(() => new Date());
  useEffect(() => { const t = window.setInterval(() => setNow(new Date()), 15000); return () => window.clearInterval(t); }, []);
  const hm = (d: Date, utc: boolean) => d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", hour12: false, ...(utc ? { timeZone: "UTC" } : {}) });
  return <span className="clock" aria-label={`Local time ${hm(now, false)}, UTC ${hm(now, true)}`}>{hm(now, false)} <span>local</span> · {hm(now, true)} <span>UTC</span></span>;
}

/** A small cog, drawn in the line style of the rest of the top bar. */
function GearIcon() {
  return (
    <svg viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <circle cx="12" cy="12" r="3.2" />
      <path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 1 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 1 1-4 0v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 1 1-2.83-2.83l.06-.06A1.65 1.65 0 0 0 4.68 15a1.65 1.65 0 0 0-1.51-1H3a2 2 0 1 1 0-4h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 1 1 2.83-2.83l.06.06A1.65 1.65 0 0 0 9 4.68a1.65 1.65 0 0 0 1-1.51V3a2 2 0 1 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 1 1 2.83 2.83l-.06.06A1.65 1.65 0 0 0 19.4 9a1.65 1.65 0 0 0 1.51 1H21a2 2 0 1 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1z" />
    </svg>
  );
}

/** The build this server runs, so whoever tests can tell which version is on screen. */
function Version() {
  const [v, setV] = useState<string | null>(null);
  useEffect(() => { api("/health").then((h) => setV(h.version)).catch(() => setV(null)); }, []);
  if (!v) return null;
  return <span className="build-version" title={`LanePulse version ${v}`}>v{v}</span>;
}

/** Sends an old link on to where its page lives now, replacing it in the history so Back does not bounce. */
function Redirect({ to }: { to: string }) {
  useEffect(() => { window.location.replace(`#/${to}`); }, [to]);
  return null;
}
