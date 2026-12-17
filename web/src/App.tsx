import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { ApiError, clearLogs, connectWs, getLogs, getState, postAction, setSource } from "./api/client";
import { ActivityLog } from "./components/ActivityLog";
import { StatusChips } from "./components/StatusChips";
import { ToastStack } from "./components/ToastStack";
import { CalibratePage } from "./pages/Calibrate";
import { LabelPage } from "./pages/Label";
import { LivePage } from "./pages/Live";
import { SettingsPage } from "./pages/Settings";
import { SetupPage } from "./pages/Setup";
import { TrainPage } from "./pages/Train";
import type { LogEntry, SessionState, TabId, Toast } from "./types";

const TABS: { id: TabId; label: string }[] = [
  { id: "live", label: "Watch" },
  { id: "setup", label: "Setup" },
  { id: "label", label: "Clips" },
  { id: "train", label: "Train" },
  { id: "settings", label: "Settings" },
];

function b64ToBlobUrl(b64: string) {
  if (!b64) return "";
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return URL.createObjectURL(new Blob([bytes], { type: "image/jpeg" }));
}

function revokeLater(url: string) {
  if (!url.startsWith("blob:")) return;
  window.setTimeout(() => URL.revokeObjectURL(url), 400);
}

function setupDoneFlag(): boolean {
  try {
    return localStorage.getItem("wreneye_setup_done") === "1";
  } catch {
    return false;
  }
}

export default function App() {
  const [tab, setTab] = useState<TabId>(() => (setupDoneFlag() ? "live" : "setup"));
  const [showAdvancedCalib, setShowAdvancedCalib] = useState(false);
  const [state, setState] = useState<SessionState | null>(null);
  const [leftSrc, setLeftSrc] = useState("");
  const [rightSrc, setRightSrc] = useState("");
  const [logs, setLogs] = useState<LogEntry[]>([]);
  const [logOpen, setLogOpen] = useState(false);
  const [wsStatus, setWsStatus] = useState("connecting");
  const [toasts, setToasts] = useState<Toast[]>([]);
  const leftRef = useRef("");
  const rightRef = useRef("");

  const pushToast = useCallback((t: Omit<Toast, "id">) => {
    const id = `t${Date.now()}_${Math.random().toString(36).slice(2, 7)}`;
    setToasts((prev) => [...prev.slice(-4), { ...t, id }]);
    window.setTimeout(() => {
      setToasts((prev) => prev.filter((x) => x.id !== id));
    }, t.kind === "error" ? 9000 : 4500);
  }, []);

  const appendLog = useCallback((entry: LogEntry) => {
    setLogs((prev) => {
      if (prev.some((p) => p.id === entry.id)) return prev;
      return [...prev.slice(-199), entry];
    });
  }, []);

  useEffect(() => {
    void getState().then(setState).catch(() => undefined);
    void getLogs().then(setLogs).catch(() => undefined);

    const sock = connectWs({
      onState: setState,
      onFrames: (l, r) => {
        if (l) {
          const next = b64ToBlobUrl(l);
          if (!next) return;
          const prev = leftRef.current;
          leftRef.current = next;
          setLeftSrc(next);
          revokeLater(prev);
        }
        if (r) {
          const next = b64ToBlobUrl(r);
          if (!next) return;
          const prev = rightRef.current;
          rightRef.current = next;
          setRightSrc(next);
          revokeLater(prev);
        }
      },
      onLog: appendLog,
      onError: (err) =>
        pushToast({ kind: "error", title: err.title, detail: err.detail, hint: err.hint }),
      onStatus: setWsStatus,
    });
    return () => {
      sock.close();
      if (leftRef.current.startsWith("blob:")) URL.revokeObjectURL(leftRef.current);
      if (rightRef.current.startsWith("blob:")) URL.revokeObjectURL(rightRef.current);
    };
  }, [appendLog, pushToast]);

  // Auto-open first demo once when idle (Watch only — Setup opens cams itself)
  const autoOpened = useRef(false);
  useEffect(() => {
    if (tab === "setup") return;
    if (autoOpened.current) return;
    if (!state || state.source_ready || state.switching) return;
    if (state.mode === "demo" && state.phase === "idle") {
      autoOpened.current = true;
      void setSource("demo").catch((e) => {
        autoOpened.current = false;
        if (e instanceof ApiError && e.body.code !== "SOURCE_BUSY") {
          pushToast({ kind: "warn", title: e.body.title, detail: e.body.detail, hint: e.body.hint });
        }
      });
    }
  }, [state, pushToast, tab]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement) return;
      if (tab !== "live") return;
      if (e.key === " " || e.key === "Spacebar") return;
      if (e.repeat) return;
      const key = e.key.toLowerCase();
      if (state?.phase === "replay" || state?.phase === "deciding") {
        if (key === "escape") void postAction("close_call").catch(() => undefined);
        return;
      }
      if (key === "a") {
        e.preventDefault();
        if (state?.phase === "align") return;
        void (async () => {
          try {
            if (state?.detect_armed) await postAction("disarm");
            await postAction("align_start");
          } catch {
            /* toast comes from Live if needed */
          }
        })();
        return;
      }
      if (key === "d") void postAction(state?.detect_armed ? "disarm" : "arm").catch(() => undefined);
      if (key === "escape") {
        if (state?.phase === "align") {
          void postAction("close_call").catch(() => undefined);
          return;
        }
        void postAction("close_call").catch(() => undefined);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [tab, state?.detect_armed, state?.phase]);

  const page = useMemo(() => {
    if (showAdvancedCalib) {
      return (
        <div className="flex flex-col gap-3">
          <button
            type="button"
            className="btn-ghost self-start text-xs"
            onClick={() => setShowAdvancedCalib(false)}
          >
            ← Back to Settings
          </button>
          <CalibratePage state={state} leftSrc={leftSrc} rightSrc={rightSrc} onToast={pushToast} />
        </div>
      );
    }
    if (tab === "setup") {
      return (
        <SetupPage
          state={state}
          leftSrc={leftSrc}
          rightSrc={rightSrc}
          onToast={pushToast}
          onFinished={() => setTab("live")}
        />
      );
    }
    if (tab === "label") return <LabelPage onToast={pushToast} />;
    if (tab === "train") return <TrainPage onToast={pushToast} />;
    if (tab === "settings") {
      return (
        <div className="flex flex-col gap-3">
          <div className="panel p-3 text-sm text-mist-400">
            Everyday setup (cameras, centimetres, posts) lives under <strong className="text-mist-200">Setup</strong>.
            These options are for fine-tuning.
          </div>
          <div className="panel flex flex-wrap items-center justify-between gap-2 p-3">
            <div>
              <div className="text-sm font-medium">Optional: sharper lenses</div>
              <div className="text-xs text-mist-500">
                Print a board and calibrate each camera — only if you want extra accuracy.
              </div>
            </div>
            <button
              type="button"
              className="btn-secondary min-h-9 text-xs"
              onClick={() => setShowAdvancedCalib(true)}
            >
              Lens calibration…
            </button>
          </div>
          <SettingsPage onToast={pushToast} />
        </div>
      );
    }
    return (
      <LivePage
        state={state}
        leftSrc={leftSrc}
        rightSrc={rightSrc}
        onToast={pushToast}
        onOpenLabel={() => setTab("label")}
        onOpenSetup={() => setTab("setup")}
      />
    );
  }, [tab, state, leftSrc, rightSrc, pushToast, showAdvancedCalib]);

  const fullBleed = tab === "live" || (tab === "train" && !showAdvancedCalib);

  return (
    <div className="flex h-full flex-col">
      <header className="shrink-0 border-b border-ink-700 bg-ink-950">
        <div className="flex h-11 items-center gap-2 px-3">
          <div className="font-display text-base font-semibold tracking-tight">
            Wren<span className="text-steel-400">Eye</span>
          </div>
          <nav className="flex items-center">
            {TABS.map((t) => (
              <button
                key={t.id}
                className={`h-11 border-b-2 px-3 text-sm font-medium transition ${
                  tab === t.id && !showAdvancedCalib
                    ? "border-steel-500 text-mist-100"
                    : "border-transparent text-mist-500 hover:text-mist-100"
                }`}
                onClick={() => {
                  setShowAdvancedCalib(false);
                  setTab(t.id);
                }}
              >
                {t.label}
              </button>
            ))}
          </nav>
          <div className="ml-auto flex items-center gap-3">
            <StatusChips state={state} wsStatus={wsStatus} />
            <button
              className="font-mono text-[11px] uppercase tracking-wide text-mist-500 hover:text-mist-100"
              onClick={() => setLogOpen((o) => !o)}
            >
              Log
            </button>
          </div>
        </div>
      </header>

      {wsStatus !== "open" ? (
        <div className="shrink-0 border-b border-amber-warn/30 bg-amber-warn/10 px-4 py-1.5 text-center text-xs text-amber-warn">
          Connecting… Make sure Wreneye is running on this computer.
        </div>
      ) : null}

      <main
        className={`flex min-h-0 w-full flex-1 flex-col ${
          fullBleed
            ? "overflow-hidden"
            : "mx-auto max-w-[1400px] overflow-y-auto overflow-x-hidden p-3"
        } ${logOpen ? "pb-[36vh]" : ""}`}
      >
        {page}
      </main>

      <ToastStack
        toasts={toasts}
        onDismiss={(id) => setToasts((t) => t.filter((x) => x.id !== id))}
        onViewLog={() => setLogOpen(true)}
      />
      <ActivityLog
        open={logOpen}
        logs={logs}
        onClose={() => setLogOpen(false)}
        onClear={() => {
          void clearLogs();
          setLogs([]);
        }}
      />
    </div>
  );
}
