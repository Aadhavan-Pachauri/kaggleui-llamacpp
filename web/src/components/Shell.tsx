import { Boxes, Braces, Gauge, GraduationCap, KeyRound, LayoutGrid, LogOut, MessageSquare, Moon, Plus, Power, Search, Server, Snowflake, Sun, Download, CornerDownLeft } from "lucide-react";
import { useEffect, useRef, useState, type ReactNode } from "react";
import { Link, NavLink, useLocation, useNavigate } from "react-router";

import { api } from "../lib/api";
import { bytes, cx, duration, memoryPool } from "../lib/format";
import { useLive } from "../lib/live";
import { useTheme } from "../lib/theme";
import { CommunityLinks } from "./CommunityLinks";
import { UpdateNotice } from "./Updates";
import { Button, Input, Toggle } from "./ui";

const NAV = [
  { to: "/", label: "Overview", icon: LayoutGrid, end: true },
  { to: "/models", label: "Models", icon: Boxes },
  { to: "/imports", label: "Imports", icon: Download },
  { to: "/deployments", label: "Deployments", icon: Server },
  { to: "/studio", label: "Studio", icon: MessageSquare },
  { to: "/train", label: "Train", icon: GraduationCap },
  { to: "/api-docs", label: "API", icon: Braces },
  { to: "/access", label: "Access & API", icon: KeyRound },
  { to: "/system", label: "System", icon: Gauge },
];

/** Wordmark: three level bars, the shortest lit, like a meter at rest. */
export function Brand({ small }: { small?: boolean }) {
  return (
    <div className="flex items-center gap-2.5">
      <svg viewBox="0 0 28 28" className={small ? "size-7" : "size-8"} aria-hidden>
        <rect width="28" height="28" rx="8" fill="var(--fg)" />
        <rect x="7" y="8" width="3" height="12" rx="1.5" fill="var(--bg)" />
        <rect x="12.5" y="12" width="3" height="8" rx="1.5" fill="var(--bg)" opacity=".7" />
        <rect x="18" y="16" width="3" height="4" rx="1.5" fill="var(--good)" />
      </svg>
      <span className="text-[16px] font-semibold tracking-[-0.03em]">KaggleUI</span>
    </div>
  );
}

function QuickJump({ open, close }: { open: boolean; close: () => void }) {
  const { overview } = useLive();
  const [query, setQuery] = useState("");
  const [index, setIndex] = useState(0);
  const ref = useRef<HTMLDialogElement>(null);
  const nav = useNavigate();
  useEffect(() => {
    if (open) {
      setQuery("");
      setIndex(0);
      ref.current?.showModal();
    } else ref.current?.close();
  }, [open]);
  const options = [
    ...NAV.map((n) => ({ ...n, group: "Go to" })),
    { to: "/deploy/new", label: "New deployment", icon: Plus, group: "Do" },
    ...(overview?.deployments
      .filter((d) => d.status === "ready")
      .map((d) => ({ to: `/studio/${d.id}`, label: `Open ${d.name}`, icon: MessageSquare, group: "Running models" })) ?? []),
  ].filter((option) => option.label.toLowerCase().includes(query.toLowerCase()));
  const go = (to: string) => {
    nav(to);
    close();
  };
  return (
    <dialog
      aria-label="Quick navigation"
      ref={ref}
      onClose={close}
      onClick={(e) => {
        if (e.target === e.currentTarget) close();
      }}
      className="command-dialog"
    >
      <form
        method="dialog"
        onSubmit={(e) => {
          e.preventDefault();
          if (options[index]) go(options[index].to);
        }}
      >
        <div className="flex items-center gap-3 border-b border-line px-4">
          <Search className="size-4 shrink-0 text-fg-3" />
          <input
            autoFocus
            value={query}
            onChange={(e) => {
              setQuery(e.target.value);
              setIndex(0);
            }}
            onKeyDown={(e) => {
              if (e.key === "ArrowDown") {
                e.preventDefault();
                setIndex((i) => Math.min(i + 1, options.length - 1));
              } else if (e.key === "ArrowUp") {
                e.preventDefault();
                setIndex((i) => Math.max(i - 1, 0));
              }
            }}
            placeholder="Jump to a page or a running model"
            aria-label="Quick navigation"
            className="h-14 min-w-0 flex-1 bg-transparent text-[15px] text-fg placeholder:text-fg-3 focus:outline-none focus-visible:outline-none"
          />
          <span className="kbd">esc</span>
        </div>
        <nav className="max-h-80 overflow-y-auto p-1.5 scroll-thin">
          {options.map(({ to, label, icon: Icon }, i) => (
            <Link
              key={to + label}
              to={to}
              onClick={close}
              onMouseEnter={() => setIndex(i)}
              className={cx(
                "flex items-center gap-3 rounded-lg px-3 py-2.5 text-[13.5px] transition-colors",
                i === index ? "bg-panel-3 text-fg" : "text-fg-2",
              )}
            >
              <Icon className="size-4 text-fg-3" />
              <span className="flex-1">{label}</span>
              {i === index && <CornerDownLeft className="size-3.5 text-fg-3" />}
            </Link>
          ))}
          {!options.length && <p className="px-3 py-6 text-center text-[13px] text-fg-3">Nothing matches “{query}”.</p>}
        </nav>
      </form>
    </dialog>
  );
}

function MachineChip() {
  const { overview, connected, error } = useLive();
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    const t = window.setInterval(() => setNow(Date.now()), 1000);
    return () => window.clearInterval(t);
  }, []);
  const system = overview?.system;
  if (!system) return null;
  const pool = memoryPool(system);
  const remaining = Math.max(0, system.session_started + system.session_limit - now / 1000);
  const low = remaining < system.session_limit * 0.1;
  const label = connected ? "Live" : error ? "Connection interrupted" : "Reconnecting";
  return (
    <Link to="/system" className="machine-chip" title={`${label} · ${system.accelerator_label} · session time left`}>
      <span className={cx("dot", connected ? "dot-live" : "dot-warn")} aria-label={label} />
      <b className="hide-xs">{system.accelerator_label.replace("GPU ", "")}</b>
      <span className="sep hide-sm" />
      <span className="hide-sm">{bytes(pool.free)} free</span>
      <span className="sep hide-xs" />
      <span className={cx(low && "text-worst")}>{duration(remaining)}</span>
    </Link>
  );
}

export function Shell({ children }: { children: ReactNode }) {
  const [theme, toggle] = useTheme();
  const [jump, setJump] = useState(false);
  const [suspendOpen, setSuspendOpen] = useState(false);
  const [suspendBusy, setSuspendBusy] = useState(false);
  const [suspendMsg, setSuspendMsg] = useState("");
  const [suspendErr, setSuspendErr] = useState("");
  const [backupSystem, setBackupSystem] = useState("");
  const [backupModels, setBackupModels] = useState("");
  const [stopOpen, setStopOpen] = useState(false);
  const [stopSystem, setStopSystem] = useState(() => {
    try { return (JSON.parse(localStorage.getItem("kaggleui-backup-datasets") ?? "{}") as { system?: string }).system ?? ""; } catch { return ""; }
  });
  const [stopModels, setStopModels] = useState(() => {
    try { return (JSON.parse(localStorage.getItem("kaggleui-backup-datasets") ?? "{}") as { models?: string }).models ?? ""; } catch { return ""; }
  });
  const [stopS3, setStopS3] = useState(false);
  const [stopSubmitted, setStopSubmitted] = useState(false);
  const [stopDone, setStopDone] = useState(false);
  const [stopErr, setStopErr] = useState("");

  useEffect(() => {
    if (!stopOpen) return;
    let alive = true;
    const poll = async () => {
      try {
        const s = await api.suspendBackupStatus();
        if (!alive) return;
        setBackup(s);
        if (s.state === "done") window.setTimeout(() => { if (alive) setStopDone(true); }, 1200);
      } catch {
        if (alive && stopSubmitted) setStopDone(true);
      }
    };
    poll();
    const timer = window.setInterval(poll, 2000);
    return () => { alive = false; window.clearInterval(timer); };
  }, [stopOpen, stopSubmitted]);

  async function doStop(localOnly: boolean) {
    setStopErr("");
    setStopSubmitted(true);
    try {
      const saved = JSON.stringify({ system: stopSystem.trim(), models: stopModels.trim() });
      try { localStorage.setItem("kaggleui-backup-datasets", saved); } catch { /* storage unavailable */ }
      if (localOnly) {
        await api.stopAndSave({ local_only: true });
        window.setTimeout(() => setStopDone(true), 2500);
        return;
      }
      const res = await api.stopAndSave({
        system_dataset: stopSystem.trim() || undefined,
        models_dataset: stopModels.trim() || undefined,
        s3: stopS3,
      });
      setBackup(res as unknown as Awaited<ReturnType<typeof api.suspendBackupStatus>>);
    } catch (e) {
      setStopSubmitted(false);
      setStopErr(e instanceof Error ? e.message : "Stop & save failed to start");
    }
  }
  const [backup, setBackup] = useState<Awaited<ReturnType<typeof api.suspendBackupStatus>> | null>(null);
  const { overview, refresh } = useLive();
  const location = useLocation();

  useEffect(() => {
    if (!suspendOpen) return;
    let alive = true;
    const poll = () => api.suspendBackupStatus().then((s) => { if (alive) setBackup(s); }).catch(() => {});
    poll();
    const timer = window.setInterval(poll, 3000);
    return () => { alive = false; window.clearInterval(timer); };
  }, [suspendOpen]);

  async function doSuspend() {
    setSuspendBusy(true);
    setSuspendErr("");
    try {
      const r = await api.suspend();
      setSuspendMsg(`Snapshot saved: ${r.deployments} deployment(s), ${r.train_jobs} training job(s). run.sh written to ${r.script_path}. Nothing was stopped — stop/restart the Kaggle session whenever you're ready; the next launch restores everything.`);
      refresh();
    } catch (e) {
      setSuspendErr(e instanceof Error ? e.message : "Suspend failed");
    } finally {
      setSuspendBusy(false);
    }
  }

  async function doResume() {
    setSuspendBusy(true);
    setSuspendErr("");
    try {
      const r = await api.suspendResume();
      setSuspendMsg("resumed" in r && r.resumed === false
        ? "No saved snapshot found."
        : `Restored: ${r.deployments ?? 0} deployment(s), ${r.train_jobs ?? 0} training job(s) relaunched.`);
      refresh();
    } catch (e) {
      setSuspendErr(e instanceof Error ? e.message : "Resume failed");
    } finally {
      setSuspendBusy(false);
    }
  }
  useEffect(() => {
    const handler = (event: KeyboardEvent) => {
      if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "k") {
        event.preventDefault();
        setJump((value) => !value);
      }
    };
    window.addEventListener("keydown", handler);
    return () => window.removeEventListener("keydown", handler);
  }, []);
  const ready = overview?.deployments.filter((d) => d.status === "ready").length ?? 0;
  const busy = overview?.deployments.filter((d) => ["queued", "installing", "downloading", "loading"].includes(d.status)).length ?? 0;
  return (
    <div className="flex min-h-dvh flex-col">
      <a href="#main-content" className="skip-link">
        Skip to content
      </a>
      <header className="app-header">
        <div className="app-header-inner">
          <Link to="/" aria-label="KaggleUI overview">
            <Brand small />
          </Link>
          <nav className="app-nav" aria-label="Workspace">
            {NAV.map(({ to, label, end }) => (
              <NavLink key={to} to={to} end={end} className={({ isActive }) => cx("app-link", isActive && "is-active")}>
                {label}
                {to === "/deployments" && (ready > 0 || busy > 0) && (
                  <span className="nav-count" title={`${ready} ready${busy ? `, ${busy} starting` : ""}`}>
                    {busy ? `${ready}+${busy}` : ready}
                  </span>
                )}
              </NavLink>
            ))}
          </nav>
          <div className="app-tools">
            <MachineChip />
            <button onClick={() => setJump(true)} className="quick-jump hidden md:inline-flex" aria-label="Quick navigation (Control or Command K)">
              <Search className="size-3.5" />
              <span className="kbd">⌘K</span>
            </button>
            <button onClick={toggle} className="toolbar-icon" aria-label={theme === "dark" ? "Switch to light theme" : "Switch to dark theme"}>
              {theme === "dark" ? <Sun className="size-4" /> : <Moon className="size-4" />}
            </button>
            <button onClick={() => api.logout().then(() => window.location.assign("/login"))} className="toolbar-icon hidden sm:inline-grid" aria-label="Sign out">
              <LogOut className="size-4" />
            </button>
            <button onClick={() => setStopOpen(true)} className="toolbar-icon hidden sm:inline-grid !text-worst" aria-label="Stop & save everything" title="Stop & save everything, then turn off the notebook">
              <Power className="size-4" />
            </button>
            <button onClick={() => setSuspendOpen(true)} className="toolbar-icon hidden sm:inline-grid" aria-label="Suspend session (freeze a restorable snapshot)" title="Suspend: freeze a restorable snapshot">
              <Snowflake className="size-4" />
            </button>
            <Link to="/deploy/new" className="ml-1 hidden sm:block">
              <Button size="sm" variant="primary">
                <Plus className="size-3.5" />
                Deploy
              </Button>
            </Link>
          </div>
        </div>
      </header>
      <main id="main-content" tabIndex={-1} className="app-main flex-1 focus:outline-none">
        <UpdateNotice />
        <div key={location.pathname} className="page-enter">
          {children}
        </div>
      </main>
      <footer className="app-footer">
        <span className="font-mono">KaggleUI {__APP_VERSION__}</span>
        {overview?.mock && <span className="text-tight">Demo engines: nothing runs on a GPU</span>}
        <a href="https://github.com/UltraFEmotes/KaggleUI" target="_blank" rel="noreferrer">
          Source & help ↗
        </a>
        <button type="button" className="sm:hidden" onClick={() => api.logout().then(() => window.location.assign("/login"))}>
          Sign out
        </button>
        <CommunityLinks />
      </footer>
      <QuickJump open={jump} close={() => setJump(false)} />
      {stopOpen && (
        <div className="fixed inset-0 z-50 grid place-items-center bg-black/50 p-4" onClick={() => { if (!stopSubmitted) setStopOpen(false); }}>
          <div className="w-full max-w-md rounded-2xl border border-line bg-panel p-5 shadow-xl" onClick={(e) => e.stopPropagation()} role="dialog" aria-modal="true" aria-label="Stop and save everything">
            <div className="flex items-center gap-2">
              <Power className="size-5 text-worst" />
              <h2 className="text-[16px] font-semibold">Stop &amp; save everything</h2>
            </div>
            {stopDone ? (
              <div className="mt-3">
                <p className="rounded-xl border border-signal/40 bg-signal-soft px-4 py-3 text-[13.5px] text-fg">
                  Everything is saved and the server has stopped. <b>Turn off the notebook now.</b>
                </p>
                <p className="mt-3 text-[13px] text-fg-2">
                  Next time — same or new notebook — run one command and it all comes back:
                </p>
                <p className="mt-1 rounded-lg bg-panel-3 px-3 py-2 font-mono text-[12.5px]">
                  {stopS3 && !stopSystem.trim() ? "bash restore.sh"
                    : `bash restore.sh ${stopSystem.trim()} ${stopModels.trim()}`}
                </p>
                <div className="mt-4 flex justify-end">
                  <Button size="sm" variant="primary" onClick={() => setStopOpen(false)}>Done</Button>
                </div>
              </div>
            ) : (
              <>
                <p className="mt-2 text-[13px] leading-relaxed text-fg-2">
                  Saves a full snapshot (settings, deployments, training + checkpoints, compiled engines),
                  uploads it to your backup storage with a live progress bar, <b>then stops this server</b>.
                  After that, just turn the notebook off. Next start: one <code className="font-mono">bash restore.sh</code> command.
                </p>
                <div className="mt-3 grid gap-2">
                  <Input value={stopSystem} onChange={(e) => setStopSystem(e.target.value)}
                    placeholder="your-kaggle-username/kaggleui-system" className="font-mono" />
                  <Input value={stopModels} onChange={(e) => setStopModels(e.target.value)}
                    placeholder="your-kaggle-username/kaggleui-models" className="font-mono" />
                  <Toggle checked={stopS3} onChange={setStopS3}
                    label={<span className="text-[12px] font-normal">Also upload to S3-compatible storage (keys in Access &amp; API → Keys &amp; tokens)</span>} />
                </div>
                {stopSubmitted && backup && (
                  <div className="mt-3">
                    <div className="h-2 overflow-hidden rounded-full bg-panel-3">
                      <div className={cx("h-full rounded-full transition-all", backup.state === "failed" ? "bg-worst" : "bg-signal")}
                        style={{ width: `${backup.state === "done" ? 100 : backup.phase === "uploading models" || backup.phase === "uploading s3" ? 85 : backup.phase === "uploading system" ? 65 : backup.phase === "zipping" ? 45 : backup.phase === "fingerprints" ? 25 : 12}%` }} />
                    </div>
                    <p className="mt-1 text-[12px] text-fg-2">
                      {backup.state}{backup.phase ? ` · ${backup.phase}` : ""}{backup.message ? ` · ${backup.message}` : ""}
                    </p>
                    {backup.logs?.length > 0 && (
                      <pre className="mt-1 max-h-28 overflow-auto rounded-lg bg-panel-3 p-2 font-mono text-[10.5px] leading-relaxed text-fg-2">
                        {backup.logs.slice(-10).join("\n")}
                      </pre>
                    )}
                  </div>
                )}
                {stopErr && <p className="mt-3 text-[13px] text-worst">{stopErr}</p>}
                <div className="mt-4 flex flex-wrap justify-end gap-2">
                  <Button size="sm" variant="ghost" onClick={() => setStopOpen(false)} disabled={stopSubmitted}>Cancel</Button>
                  <Button size="sm" variant="outline" onClick={() => doStop(true)} disabled={stopSubmitted}>
                    Snapshot only &amp; stop
                  </Button>
                  <Button size="sm" variant="primary" onClick={() => doStop(false)}
                    disabled={stopSubmitted || (!stopS3 && !stopSystem.trim()) || (!stopS3 && !stopModels.trim())}>
                    <Power className="size-3.5" /> Save everywhere &amp; stop
                  </Button>
                </div>
              </>
            )}
          </div>
        </div>
      )}
      {suspendOpen && (
        <div className="fixed inset-0 z-50 grid place-items-center bg-black/50 p-4" onClick={() => setSuspendOpen(false)}>
          <div className="w-full max-w-md rounded-2xl border border-line bg-panel p-5 shadow-xl" onClick={(e) => e.stopPropagation()} role="dialog" aria-modal="true" aria-label="Suspend session">
            <div className="flex items-center gap-2">
              <Snowflake className="size-5 text-signal" />
              <h2 className="text-[16px] font-semibold">Suspend session</h2>
            </div>
            <p className="mt-2 text-[13px] leading-relaxed text-fg-2">
              Freezes a snapshot into persistent storage: settings, running deployments and training jobs
              (with their last checkpoint). <b>Nothing is stopped</b> — this session keeps running.
              The generated <code className="font-mono">run.sh</code> embeds the snapshot itself, so in a fresh
              session <code className="font-mono">bash run.sh</code> restores everything in one command.
              Tip: enable the notebook&apos;s <b>Session Persistence → Files</b> (or Save Version with output)
              so the files themselves survive a stopped session — otherwise models/engines are re-fetched
              only as needed by run.sh.
            </p>
            {overview?.suspended && (
              <p className="mt-2 rounded-lg border border-line bg-bg-2 px-3 py-2 text-[12.5px] text-fg-2">
                Saved snapshot: {overview.suspended.deployments} deployment(s), {overview.suspended.train_jobs} training job(s)
                {overview.suspended.created_at ? ` · ${new Date(overview.suspended.created_at * 1000).toLocaleString()}` : ""}.
              </p>
            )}
            {suspendMsg && <p className="mt-3 text-[13px] text-signal">{suspendMsg}</p>}
            {suspendErr && <p className="mt-3 text-[13px] text-worst">{suspendErr}</p>}
            <div className="mt-4 rounded-xl border border-line bg-bg-2 p-3">
              <div className="text-[13px] font-medium">Permanent backup — two Kaggle Datasets</div>
              <p className="mt-1 text-[12px] leading-relaxed text-fg-3">
                Zips the persistent home into <code className="font-mono">app.zip</code> (settings, compiled engines,
                venvs, state) and <code className="font-mono">models.zip</code> (models + checkpoints) and publishes
                each as a new version (latest only) of your two datasets. Restore in any fresh session with one command;
                models unzip in the background while KaggleUI starts, and resumed training waits for them.
                Needs a <code className="font-mono">KAGGLE_API_TOKEN</code> Kaggle Secret.
              </p>
              <div className="mt-2 grid gap-2">
                <Input value={backupSystem} onChange={(e) => setBackupSystem(e.target.value)}
                  placeholder="your-kaggle-username/kaggleui-system" className="font-mono" />
                <Input value={backupModels} onChange={(e) => setBackupModels(e.target.value)}
                  placeholder="your-kaggle-username/kaggleui-models" className="font-mono" />
                <div>
                  <Button size="sm" variant="outline"
                    disabled={!backupSystem.trim() || !backupModels.trim() || backup?.state === "running" || backup?.state === "queued"}
                    onClick={() => api.suspendBackup(backupSystem.trim(), backupModels.trim()).then(setBackup).catch((e) => setSuspendErr(e instanceof Error ? e.message : "Backup failed"))}>
                    Zip + upload both datasets
                  </Button>
                </div>
              </div>
              {backup && backup.state !== "idle" && (
                <div className="mt-2">
                  <p className="text-[12px] text-fg-2">
                    {backup.state}{backup.phase ? ` · ${backup.phase}` : ""}
                  </p>
                  {backup.logs?.length > 0 && (
                    <pre className="mt-1 max-h-28 overflow-auto rounded-lg bg-panel-3 p-2 font-mono text-[10.5px] leading-relaxed text-fg-2">
                      {backup.logs.slice(-12).join("\n")}
                    </pre>
                  )}
                  {backup.state === "done" && backup.system_dataset && (
                    <p className="mt-1 font-mono text-[12px] text-signal">Restore with: bash restore.sh {backup.system_dataset} {backup.models_dataset}</p>
                  )}
                </div>
              )}
            </div>
            <div className="mt-4 flex flex-wrap justify-end gap-2">
              <Button size="sm" variant="ghost" onClick={() => setSuspendOpen(false)}>Close</Button>
              {overview?.suspended && (
                <Button size="sm" variant="outline" onClick={doResume} disabled={suspendBusy}>Resume now</Button>
              )}
              <Button size="sm" variant="primary" onClick={doSuspend} disabled={suspendBusy}>
                <Snowflake className="size-3.5" /> {suspendBusy ? "Freezing…" : "Freeze snapshot"}
              </Button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
