import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type MutableRefObject,
} from "react";
import { ApiError, getEvents, getSaved, putLabel, syncManifest } from "../api/client";
import { LABEL_BUTTONS, callTitle, normalizeCall } from "../callLabels";
import type { EventItem, Toast } from "../types";

const FOLDERS: { id: string; title: string }[] = [
  { id: "all", title: "All" },
  { id: "unlabeled", title: "Unlabeled" },
  { id: "goal", title: "Point" },
  { id: "wide", title: "Wide" },
  { id: "post", title: "Off the post" },
  { id: "no_cross", title: "Still in play" },
  { id: "no_ball", title: "No ball" },
  { id: "discard", title: "Skipped" },
];

const VERDICT_FILTERS: { id: string; title: string }[] = [
  { id: "all", title: "Any verdict" },
  { id: "correct", title: "Correct" },
  { id: "incorrect", title: "Wrong" },
  { id: "unsure", title: "Unsure" },
];

const LABEL_FPS = 15;

function clipTitle(item: EventItem): string {
  const t = (item.title || item.label?.title || item.note || "").trim();
  if (t) return t;
  return callTitle(item.banner || item.call) || item.id;
}

function PaneVideo({
  src,
  label,
  videoRef,
  onFail,
  onTime,
}: {
  src: string;
  label: string;
  videoRef: MutableRefObject<HTMLVideoElement | null>;
  onFail?: () => void;
  onTime?: () => void;
}) {
  // No SBS poster here — that still is both cams and looked stacked until play.
  // Reserve a pane so L|R stay side-by-side before the first frame decodes.
  return (
    <div className="relative flex h-[min(56vh,560px)] min-w-0 w-1/2 items-center justify-center overflow-hidden bg-black">
      <div className="pointer-events-none absolute left-1.5 top-1.5 z-10 bg-black/70 px-1.5 py-0.5 font-mono text-[10px] font-semibold tracking-widest text-mist-300">
        {label}
      </div>
      <video
        key={src}
        ref={videoRef}
        className="max-h-full max-w-full object-contain"
        playsInline
        muted
        preload="auto"
        src={src}
        onError={onFail}
        onTimeUpdate={onTime}
        onLoadedMetadata={(e) => {
          const v = e.currentTarget;
          try {
            if (v.currentTime < 0.001) v.currentTime = 0.001;
          } catch {
            /* ignore */
          }
          onTime?.();
        }}
        onLoadedData={onTime}
      />
    </div>
  );
}

/** Shared transport for L/R (or one SBS) — same idea as Live replay. */
function ClipTransport({
  leftSrc,
  rightSrc,
  singleSrc,
  nFramesHint,
  onLeftFail,
  onRightFail,
  onSingleFail,
}: {
  leftSrc?: string;
  rightSrc?: string;
  singleSrc?: string;
  nFramesHint?: number;
  onLeftFail?: () => void;
  onRightFail?: () => void;
  onSingleFail?: () => void;
}) {
  const leftRef = useRef<HTMLVideoElement | null>(null);
  const rightRef = useRef<HTMLVideoElement | null>(null);
  const singleRef = useRef<HTMLVideoElement | null>(null);
  const [playing, setPlaying] = useState(false);
  const [t, setT] = useState(0);
  const [dur, setDur] = useState(0);
  const [speed, setSpeed] = useState(0.5);
  const cmdLock = useRef(false);

  const dual = !!(leftSrc || rightSrc);
  const fps =
    nFramesHint && dur > 0.05
      ? Math.max(8, Math.min(60, nFramesHint / dur))
      : LABEL_FPS;
  const frameN = Math.max(1, Math.round(dur * fps) || nFramesHint || 1);
  const frameI = Math.max(0, Math.min(frameN - 1, Math.round(t * fps)));

  const primary = () =>
    dual ? leftRef.current || rightRef.current : singleRef.current;

  const applyAll = useCallback(
    (fn: (v: HTMLVideoElement) => void) => {
      const vids = dual
        ? [leftRef.current, rightRef.current]
        : [singleRef.current];
      for (const v of vids) {
        if (v) fn(v);
      }
    },
    [dual],
  );

  const refreshClock = useCallback(() => {
    const v = primary();
    if (!v) return;
    setT(v.currentTime || 0);
    if (v.duration && Number.isFinite(v.duration)) setDur(v.duration);
    setPlaying(!v.paused);
  }, [dual]);

  useEffect(() => {
    setPlaying(false);
    setT(0);
    setDur(0);
    applyAll((v) => {
      v.pause();
      v.currentTime = 0;
    });
  }, [leftSrc, rightSrc, singleSrc, applyAll]);

  useEffect(() => {
    applyAll((v) => {
      v.playbackRate = speed;
    });
  }, [speed, applyAll]);

  async function togglePlay() {
    if (cmdLock.current) return;
    cmdLock.current = true;
    try {
      const v = primary();
      if (!v) return;
      if (v.paused) {
        applyAll((x) => {
          x.currentTime = v.currentTime;
          x.playbackRate = speed;
        });
        await Promise.all(
          (dual ? [leftRef.current, rightRef.current] : [singleRef.current])
            .filter(Boolean)
            .map((x) => x!.play().catch(() => undefined)),
        );
        setPlaying(true);
      } else {
        applyAll((x) => x.pause());
        setPlaying(false);
      }
      refreshClock();
    } finally {
      cmdLock.current = false;
    }
  }

  function seekTo(time: number) {
    const v = primary();
    const d = v?.duration && Number.isFinite(v.duration) ? v.duration : dur;
    const next = Math.max(0, Math.min(d || 0, time));
    applyAll((x) => {
      x.currentTime = next;
    });
    setT(next);
  }

  function step(delta: number) {
    applyAll((x) => x.pause());
    setPlaying(false);
    const v = primary();
    const cur = v?.currentTime ?? t;
    seekTo(cur + delta / fps);
  }

  // Space / arrows — same as Live replay (ignore key-repeat + block keyup click)
  useEffect(() => {
    const isTyping = (t: EventTarget | null) => {
      if (t instanceof HTMLTextAreaElement || t instanceof HTMLSelectElement) return true;
      if (t instanceof HTMLInputElement) {
        // Range scrubbers must not eat Space / arrows
        return t.type !== "range" && t.type !== "button" && t.type !== "submit";
      }
      return false;
    };

    const onKeyDown = (e: KeyboardEvent) => {
      if (isTyping(e.target)) return;
      if (e.repeat) return;
      if (e.key === " " || e.key === "Spacebar") {
        e.preventDefault();
        e.stopPropagation();
        if (document.activeElement instanceof HTMLElement) document.activeElement.blur();
        void togglePlay();
        return;
      }
      if (e.key === "ArrowLeft") {
        e.preventDefault();
        e.stopPropagation();
        if (document.activeElement instanceof HTMLElement) document.activeElement.blur();
        step(-1);
        return;
      }
      if (e.key === "ArrowRight") {
        e.preventDefault();
        e.stopPropagation();
        if (document.activeElement instanceof HTMLElement) document.activeElement.blur();
        step(1);
        return;
      }
      if (e.key === "Home") {
        e.preventDefault();
        seekTo(0);
        return;
      }
      if (e.key === "End") {
        e.preventDefault();
        seekTo(dur || 1e9);
      }
    };
    const onKeyUp = (e: KeyboardEvent) => {
      if (isTyping(e.target)) return;
      if (e.key === " " || e.key === "Spacebar") {
        e.preventDefault();
        e.stopPropagation();
      }
    };
    window.addEventListener("keydown", onKeyDown, true);
    window.addEventListener("keyup", onKeyUp, true);
    return () => {
      window.removeEventListener("keydown", onKeyDown, true);
      window.removeEventListener("keyup", onKeyUp, true);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [dur, fps, t, speed, leftSrc, rightSrc, singleSrc]);

  return (
    <div className="overflow-hidden border border-ink-700 bg-black">
      {dual ? (
        <div className="flex flex-row gap-px">
          {leftSrc ? (
            <PaneVideo
              src={leftSrc}
              label="L"
              videoRef={leftRef}
              onFail={onLeftFail}
              onTime={refreshClock}
            />
          ) : (
            <div className="h-[min(56vh,560px)] w-1/2 bg-black" />
          )}
          {rightSrc ? (
            <PaneVideo
              src={rightSrc}
              label="R"
              videoRef={rightRef}
              onFail={onRightFail}
              onTime={refreshClock}
            />
          ) : (
            <div className="h-[min(56vh,560px)] w-1/2 bg-black" />
          )}
        </div>
      ) : singleSrc ? (
        <div className="relative flex h-[min(56vh,560px)] items-center justify-center bg-black">
          <video
            key={singleSrc}
            ref={singleRef}
            className="max-h-full max-w-full object-contain"
            playsInline
            muted
            preload="auto"
            src={singleSrc}
            onError={onSingleFail}
            onTimeUpdate={refreshClock}
            onLoadedMetadata={(e) => {
              const v = e.currentTarget;
              try {
                if (v.currentTime < 0.001) v.currentTime = 0.001;
              } catch {
                /* ignore */
              }
              refreshClock();
            }}
            onLoadedData={refreshClock}
          />
        </div>
      ) : null}

      <div className="flex h-10 items-center gap-2 border-t border-ink-700 bg-ink-950 px-2">
        <button
          type="button"
          className="btn-secondary min-h-7 shrink-0 px-3 text-xs"
          onMouseDown={(e) => e.preventDefault()}
          onClick={() => void togglePlay()}
          title="Space — play/pause both cams"
        >
          {playing ? "Pause" : "Play"}
        </button>
        <button
          type="button"
          className="btn-ghost min-h-7 shrink-0 px-1.5 text-xs"
          onMouseDown={(e) => e.preventDefault()}
          onClick={() => step(-1)}
          title="← one frame"
        >
          ‹
        </button>
        <button
          type="button"
          className="btn-ghost min-h-7 shrink-0 px-1.5 text-xs"
          onMouseDown={(e) => e.preventDefault()}
          onClick={() => step(1)}
          title="→ one frame"
        >
          ›
        </button>
        <input
          type="range"
          className="h-1 min-w-0 flex-1 cursor-pointer accent-steel-500"
          min={0}
          max={Math.max(0.001, dur || 1)}
          step={1 / fps}
          value={Math.min(t, dur || 0)}
          onChange={(e) => {
            applyAll((x) => x.pause());
            setPlaying(false);
            seekTo(Number(e.target.value));
          }}
        />
        <span
          className="w-16 shrink-0 text-right font-mono text-[11px] tabular-nums text-mist-500"
          title="Space play/pause · ← → one frame"
        >
          {frameI + 1}/{frameN}
        </span>
        <div className="flex shrink-0 border border-ink-700">
          {[1, 0.5, 0.25].map((sp) => (
            <button
              key={sp}
              type="button"
              className={`min-h-7 px-2 text-[11px] ${
                speed === sp ? "bg-ink-700 text-mist-100" : "text-mist-500 hover:text-mist-100"
              }`}
              onClick={() => setSpeed(sp)}
            >
              {sp === 1 ? "1×" : sp === 0.5 ? "½" : "¼"}
            </button>
          ))}
        </div>
      </div>
    </div>
  );
}

export function LabelPage({ onToast }: { onToast: (t: Omit<Toast, "id">) => void }) {
  const [tab, setTab] = useState<"event" | "saved">("saved");
  const [folder, setFolder] = useState("all");
  const [placeFilter, setPlaceFilter] = useState("all");
  const [verdictFilter, setVerdictFilter] = useState("all");
  const [events, setEvents] = useState<EventItem[]>([]);
  const [saved, setSaved] = useState<EventItem[]>([]);
  const [selected, setSelected] = useState<string | null>(null);
  const [progress, setProgress] = useState({ labeled: 0, total_entries: 0 });
  const [noteDraft, setNoteDraft] = useState("");
  const [correctDraft, setCorrectDraft] = useState<"yes" | "no" | "unsure">("unsure");

  const refresh = useCallback(async () => {
    try {
      const [e, s] = await Promise.all([getEvents(), getSaved()]);
      setEvents(e.events);
      setSaved(s.saved);
      setProgress(s.progress.total_entries ? s.progress : e.progress);
    } catch (err) {
      if (err instanceof ApiError) {
        onToast({ kind: "error", title: err.body.title, detail: err.body.detail, hint: err.body.hint });
      }
    }
  }, [onToast]);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  const library = tab === "event" ? events : saved;

  const places = useMemo(() => {
    const set = new Set<string>();
    for (const x of saved) {
      if (x.place) set.add(x.place);
    }
    return ["all", ...Array.from(set).sort()];
  }, [saved]);

  const folderCounts = useMemo(() => {
    const base =
      tab === "saved" && placeFilter !== "all"
        ? library.filter((x) => (x.place || "uncategorized") === placeFilter)
        : library;
    const counts: Record<string, number> = { all: base.length };
    for (const f of FOLDERS) {
      if (f.id === "all") continue;
      counts[f.id] = base.filter((x) => (x.folder || x.outcome || "unlabeled") === f.id).length;
    }
    return counts;
  }, [library, placeFilter, tab]);

  const list = useMemo(() => {
    let rows = library;
    if (tab === "saved" && placeFilter !== "all") {
      rows = rows.filter((x) => (x.place || "uncategorized") === placeFilter);
    }
    if (folder !== "all") {
      rows = rows.filter((x) => (x.folder || x.outcome || "unlabeled") === folder);
    }
    if (tab === "saved" && verdictFilter !== "all") {
      rows = rows.filter((x) => (x.verdict || "unsure") === verdictFilter);
    }
    return rows;
  }, [library, folder, placeFilter, verdictFilter, tab]);

  const current = list.find((x) => x.id === selected) || list[0] || null;

  useEffect(() => {
    if (current && selected !== current.id) setSelected(current.id);
  }, [current, selected]);

  useEffect(() => {
    if (!current) {
      setNoteDraft("");
      setCorrectDraft("unsure");
      return;
    }
    setNoteDraft(current.note || current.label?.note || "");
    const cc = current.call_correct ?? current.label?.call_correct;
    setCorrectDraft(cc === true ? "yes" : cc === false ? "no" : "unsure");
  }, [current?.id]);

  const stillUrl =
    current && tab === "saved" && current.has_still
      ? `/api/saved/${current.id}/media?which=still`
      : "";
  const leftUrl =
    current && tab === "saved" && current.has_video
      ? `/api/saved/${current.id}/media?which=left`
      : "";
  const rightUrl =
    current && tab === "saved" && current.has_video
      ? `/api/saved/${current.id}/media?which=right`
      : "";
  const eventUrl =
    current && tab === "event" && current.has_video ? `/api/events/${current.id}/media` : "";

  const [leftFailed, setLeftFailed] = useState(false);
  const [rightFailed, setRightFailed] = useState(false);
  const [eventFailed, setEventFailed] = useState(false);

  useEffect(() => {
    setLeftFailed(false);
    setRightFailed(false);
    setEventFailed(false);
  }, [current?.id, tab]);

  async function applyLabel(
    label: string,
    opts?: { callCorrect?: boolean | null; note?: string },
  ) {
    if (!current) return;
    const draftCorrect =
      correctDraft === "yes" ? true : correctDraft === "no" ? false : null;
    const callCorrect = opts?.callCorrect !== undefined ? opts.callCorrect : draftCorrect;
    try {
      await putLabel(
        tab === "saved" ? "saved" : "event",
        current.id,
        label,
        opts?.note ?? noteDraft,
        current.call,
        {
          call_correct: callCorrect,
          title: current.title || "",
        },
      );
      await refresh();
      const idx = list.findIndex((x) => x.id === current.id);
      const next = list[idx + 1];
      if (next) setSelected(next.id);
    } catch (err) {
      if (err instanceof ApiError) {
        onToast({ kind: "error", title: err.body.title, detail: err.body.detail, hint: err.body.hint });
      }
    }
  }

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement) return;
      const map: Record<string, string> = {
        "1": "goal",
        "2": "wide",
        "3": "post",
        "4": "no_cross",
        "5": "no_ball",
      };
      if (map[e.key]) {
        (document.querySelector(`[data-label="${map[e.key]}"]`) as HTMLButtonElement | null)?.click();
        return;
      }
      if (e.key === "s" || e.key === "S") {
        e.preventDefault();
        void applyLabel("discard");
        return;
      }
      if (e.key === "." || e.key === "]") {
        const idx = list.findIndex((x) => x.id === current?.id);
        if (list[idx + 1]) setSelected(list[idx + 1].id);
      }
      if (e.key === "," || e.key === "[") {
        const idx = list.findIndex((x) => x.id === current?.id);
        if (list[idx - 1]) setSelected(list[idx - 1].id);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [list, current]);

  const autoNorm = normalizeCall(current?.call);
  const youNorm = normalizeCall(current?.label?.label);

  return (
    <div className="flex flex-col gap-3 pb-10 lg:flex-row lg:items-start">
      <aside className="panel flex w-full shrink-0 flex-col lg:sticky lg:top-0 lg:max-h-[calc(100vh-4.5rem)] lg:w-[240px]">
        <div className="flex shrink-0 items-center gap-0.5 border-b border-ink-700 px-1.5 py-1">
          {(
            [
              ["saved", "Kept"],
              ["event", "Events"],
            ] as const
          ).map(([id, title]) => (
            <button
              key={id}
              type="button"
              className={`flex h-7 items-center gap-1 rounded px-2 text-[11px] font-medium tabular-nums ${
                tab === id ? "bg-ink-700 text-mist-100" : "text-mist-500 hover:text-mist-100"
              }`}
              onClick={() => {
                setTab(id);
                setFolder("all");
                setPlaceFilter("all");
                setVerdictFilter("all");
              }}
            >
              {title}
              <span className="text-mist-500">{id === "saved" ? saved.length : events.length}</span>
            </button>
          ))}
          <button
            type="button"
            className="ml-auto h-7 px-1.5 text-[10px] text-mist-500 hover:text-mist-100"
            onClick={() => void refresh()}
            title="Refresh"
          >
            ↻
          </button>
        </div>

        <div className="shrink-0 space-y-3 bg-ink-900/50 px-2 py-2.5">
          {tab === "saved" ? (
            <div>
              <div className="mb-1 text-[10px] font-semibold uppercase tracking-wider text-mist-500">
                Place
              </div>
              <div className="overflow-hidden rounded border border-ink-700">
                {places.map((p, i) => {
                  const count =
                    p === "all"
                      ? saved.length
                      : saved.filter((x) => (x.place || "uncategorized") === p).length;
                  const label =
                    p === "all"
                      ? "All"
                      : p === "uncategorized"
                        ? "Uncategorized"
                        : p.replace(/_/g, " ");
                  return (
                    <button
                      key={p}
                      type="button"
                      className={`flex h-7 w-full items-center justify-between gap-2 px-2.5 text-left text-[12px] ${
                        i > 0 ? "border-t border-ink-700" : ""
                      } ${
                        placeFilter === p
                          ? "bg-ink-700 text-mist-100"
                          : "text-mist-400 hover:bg-ink-800 hover:text-mist-100"
                      }`}
                      onClick={() => setPlaceFilter(p)}
                    >
                      <span className="min-w-0 truncate capitalize">{label}</span>
                      <span className="shrink-0 tabular-nums text-[11px] text-mist-500">{count}</span>
                    </button>
                  );
                })}
              </div>
            </div>
          ) : null}

          <div>
            <div className="mb-1 text-[10px] font-semibold uppercase tracking-wider text-mist-500">
              Outcome
            </div>
            <div className="overflow-hidden rounded border border-ink-700">
              {FOLDERS.filter((f) => {
                const c = folderCounts[f.id] ?? 0;
                return f.id === "all" || f.id === "unlabeled" || c > 0;
              }).map((f, i) => (
                <button
                  key={f.id}
                  type="button"
                  className={`flex h-7 w-full items-center justify-between gap-2 px-2.5 text-left text-[12px] ${
                    i > 0 ? "border-t border-ink-700" : ""
                  } ${
                    folder === f.id
                      ? "bg-ink-700 text-mist-100"
                      : "text-mist-400 hover:bg-ink-800 hover:text-mist-100"
                  }`}
                  onClick={() => setFolder(f.id)}
                >
                  <span className="min-w-0 truncate">{f.title}</span>
                  <span className="shrink-0 tabular-nums text-[11px] text-mist-500">
                    {folderCounts[f.id] ?? 0}
                  </span>
                </button>
              ))}
            </div>
          </div>

          {tab === "saved" ? (
            <div>
              <div className="mb-1 text-[10px] font-semibold uppercase tracking-wider text-mist-500">
                Verdict
              </div>
              <div className="grid grid-cols-4 overflow-hidden rounded border border-ink-700">
                {VERDICT_FILTERS.map((v, i) => (
                  <button
                    key={v.id}
                    type="button"
                    className={`h-7 text-[11px] ${i > 0 ? "border-l border-ink-700" : ""} ${
                      verdictFilter === v.id
                        ? "bg-ink-700 text-mist-100"
                        : "text-mist-500 hover:bg-ink-800 hover:text-mist-100"
                    }`}
                    onClick={() => setVerdictFilter(v.id)}
                  >
                    {v.id === "all" ? "Any" : v.title}
                  </button>
                ))}
              </div>
            </div>
          ) : null}
        </div>

        <div className="flex shrink-0 items-center justify-between border-y border-ink-600 bg-ink-950 px-2.5 py-1.5">
          <span className="text-[10px] font-semibold uppercase tracking-wider text-mist-400">
            Clips
          </span>
          <span className="tabular-nums text-[11px] text-mist-500">{list.length}</span>
        </div>

        <div className="min-h-0 flex-1 overflow-y-auto bg-ink-950">
          {list.length === 0 ? (
            <div className="p-3 text-[11px] text-mist-500">
              {tab === "saved"
                ? "No kept clips — Save a replay on Live."
                : "No events in this folder."}
            </div>
          ) : (
            list.map((item) => (
              <button
                key={item.id}
                type="button"
                className={`flex w-full items-center gap-2 border-b border-ink-800 px-2.5 py-2 text-left hover:bg-ink-800/80 ${
                  current?.id === item.id ? "bg-ink-800" : ""
                }`}
                onClick={() => setSelected(item.id)}
              >
                <div className="min-w-0 flex-1">
                  <div className="truncate text-[12px] font-medium leading-tight">{clipTitle(item)}</div>
                  <div className="truncate text-[10px] leading-tight text-mist-500">
                    {item.place && item.place !== "uncategorized"
                      ? `${item.place.replace(/_/g, " ")} · `
                      : ""}
                    {callTitle(item.outcome || item.folder || item.banner || item.call)}
                    {item.verdict === "correct"
                      ? " · ✓"
                      : item.verdict === "incorrect"
                        ? " · ✗"
                        : item.call_correct === true
                          ? " · ✓"
                          : item.call_correct === false
                            ? " · ✗"
                            : ""}
                  </div>
                </div>
                {item.label?.label ? (
                  <span className="shrink-0 text-[10px] text-pitch-400">{callTitle(item.label.label)}</span>
                ) : (
                  <span className="shrink-0 text-[10px] text-amber-warn">todo</span>
                )}
              </button>
            ))
          )}
        </div>
        <div className="flex shrink-0 items-center justify-between border-t border-ink-700 px-2 py-1 text-[10px] text-mist-500">
          <span className="tabular-nums">
            {progress.labeled}/{progress.total_entries || library.length}
          </span>
          <button
            type="button"
            className="hover:text-mist-100"
            onClick={async () => {
              try {
                await syncManifest();
                onToast({ kind: "success", title: "Synced to manifest" });
              } catch (err) {
                if (err instanceof ApiError) {
                  onToast({ kind: "error", title: err.body.title, detail: err.body.detail });
                }
              }
            }}
          >
            Sync
          </button>
        </div>
      </aside>

      <section className="panel min-w-0 flex-1 p-3">
        {current ? (
          <>
            <div className="mb-3 flex flex-wrap items-baseline justify-between gap-3">
              <div>
                <span className="font-display text-lg font-semibold">{clipTitle(current)}</span>
                <div className="mt-0.5 text-xs text-mist-500">
                  auto {callTitle(current.call) || "—"}
                  {youNorm ? ` · you ${callTitle(youNorm)}` : " · unlabeled"}
                  {current.call_correct === true
                    ? " · call correct"
                    : current.call_correct === false
                      ? " · call wrong"
                      : ""}
                </div>
                <div className="mt-0.5 font-mono text-[10px] text-mist-500">{current.id}</div>
              </div>
              <span className="text-[11px] text-mist-500">
                Call outcomes · Space/←→ scrub · 1–4 label · S skip · [ ] next clip
              </span>
            </div>

            <div className="mb-1">
              {tab === "saved" && current.has_video ? (
                leftFailed && rightFailed ? (
                  stillUrl ? (
                    <img
                      src={stillUrl}
                      alt={current.id}
                      className="mx-auto block max-h-[min(56vh,560px)] w-auto max-w-full border border-ink-700 bg-black"
                    />
                  ) : (
                    <div className="bg-ink-800 px-4 py-10 text-center text-sm text-mist-500">
                      Video could not play in this browser
                    </div>
                  )
                ) : (
                  <ClipTransport
                    leftSrc={leftFailed ? undefined : leftUrl}
                    rightSrc={rightFailed ? undefined : rightUrl}
                    nFramesHint={current.n_frames}
                    onLeftFail={() => setLeftFailed(true)}
                    onRightFail={() => setRightFailed(true)}
                  />
                )
              ) : tab === "event" && current.has_video && !eventFailed ? (
                <ClipTransport
                  singleSrc={eventUrl}
                  nFramesHint={current.n_frames}
                  onSingleFail={() => setEventFailed(true)}
                />
              ) : stillUrl ? (
                <img
                  src={stillUrl}
                  alt={current.id}
                  className="mx-auto block max-h-[min(56vh,560px)] w-auto max-w-full border border-ink-700 bg-black"
                />
              ) : (
                <div className="border border-ink-700 bg-ink-800 px-4 py-10 text-center text-sm text-mist-500">
                  No video
                </div>
              )}
            </div>

            <div className="mt-4 space-y-3 border-t border-ink-700 pt-3">
              <div>
                <div className="label">Was the auto call correct?</div>
                <div className="seg inline-flex">
                  {(
                    [
                      ["yes", "Yes"],
                      ["no", "No"],
                      ["unsure", "Unsure"],
                    ] as const
                  ).map(([id, title]) => (
                    <button
                      key={id}
                      type="button"
                      className={correctDraft === id ? "seg-item-on" : "seg-item"}
                      onClick={() => {
                        setCorrectDraft(id);
                        if (id === "yes" && autoNorm) {
                          // quick-path: mark same as auto
                        }
                      }}
                    >
                      {title}
                    </button>
                  ))}
                </div>
              </div>

              <div>
                <label className="label" htmlFor="label-note">
                  Note
                </label>
                <textarea
                  id="label-note"
                  className="field min-h-[3.5rem] resize-y"
                  value={noteDraft}
                  onChange={(e) => setNoteDraft(e.target.value)}
                  placeholder="Optional note…"
                />
              </div>

              <div className="flex flex-wrap gap-2">
                {LABEL_BUTTONS.map((l) => (
                  <button
                    key={l.id}
                    data-label={l.id}
                    className={`min-h-9 min-w-[5.5rem] text-xs ${
                      youNorm === l.id ? "btn-primary" : "btn-secondary"
                    }`}
                    onClick={() => {
                      let cc: boolean | null =
                        correctDraft === "yes" ? true : correctDraft === "no" ? false : null;
                      if (correctDraft === "unsure" && autoNorm) {
                        cc = l.id === autoNorm;
                        setCorrectDraft(cc ? "yes" : "no");
                      }
                      void applyLabel(l.id, { callCorrect: cc });
                    }}
                  >
                    {l.title}
                    <span className="opacity-60">{l.key}</span>
                  </button>
                ))}
                <button className="btn-ghost min-h-9 text-xs" onClick={() => void applyLabel("discard")}>
                  Skip
                </button>
              </div>
            </div>
          </>
        ) : (
          <div className="px-4 py-16 text-center text-mist-500">Select a clip</div>
        )}
      </section>
    </div>
  );
}
