import {
  useCallback,
  useEffect,
  useRef,
  useState,
  type MouseEvent as ReactMouseEvent,
  type PointerEvent as ReactPointerEvent,
} from "react";
import {
  ApiError,
  getTrainLabels,
  getTrainNextTodo,
  getTrainStatus,
  getTrainVideos,
  postTrainLabel,
  postTrainSkipStatic,
  startTrain,
  trainFrameUrl,
  type TrainStats,
  type TrainVideo,
} from "../api/client";
import type { Toast } from "../types";

type Box = { x: number; y: number; w: number; h: number };
type LabelMap = Record<number, string>;
type BoxMap = Record<number, number[][]>;

function statusColor(status: string) {
  if (status === "ball") return "bg-pitch-500";
  if (status === "negative") return "bg-coral-bad";
  if (status === "skip") return "bg-mist-600";
  return "bg-ink-800";
}

function statusHex(status: string) {
  if (status === "ball") return "#3dbf6e";
  if (status === "negative") return "#e85a5a";
  if (status === "skip") return "#6b7280";
  return "#1f2330";
}

function statusLetter(status: string) {
  if (status === "ball") return "B";
  if (status === "negative") return "N";
  if (status === "skip") return "S";
  return "·";
}

function statusWord(status: string) {
  if (status === "ball") return "Ball";
  if (status === "negative") return "No ball";
  if (status === "skip") return "Skipped";
  return "Todo";
}

function shortName(v: TrainVideo) {
  if (v.source === "saved" || v.source === "demo") return v.name;
  return (v.name || v.file || v.id).replace(/^football_/, "").replace(/\.mp4$/i, "");
}

function outcomeLabel(outcome?: string) {
  if (outcome === "no_ball") return "No ball";
  if (outcome === "goal") return "Point";
  if (outcome === "wide") return "Wide";
  if (outcome === "post") return "Post";
  if (outcome === "no_cross") return "Still in play";
  return "";
}

function placeLabel(place?: string) {
  if (!place || place === "uncategorized") return "";
  return place.replace(/_/g, " ");
}

const FOLDER_DATASET = "__dataset__";
const FOLDER_DEMOS = "__demos__";

function clipPlaceKey(v: TrainVideo): string {
  if (v.source === "demo") return FOLDER_DEMOS;
  if (v.source === "folder") return FOLDER_DATASET;
  return v.place || "uncategorized";
}

function folderTitle(key: string): string {
  if (key === FOLDER_DATASET) return "Dataset videos";
  if (key === FOLDER_DEMOS) return "Demos";
  if (key === "uncategorized") return "Uncategorized";
  return placeLabel(key) || key.replace(/_/g, " ");
}

function clipProgress(v: TrainVideo) {
  const n = v.n_frames || 0;
  const done = v.done || 0;
  const todo = v.todo ?? Math.max(0, n - done);
  const pct = n ? Math.round((100 * done) / n) : 0;
  const complete = n > 0 && todo === 0;
  const untouched = done === 0;
  return { n, done, todo, pct, complete, untouched };
}

/** Prefer same folder/source unfinished clip, then any unfinished. */
function pickNextUnfinishedClip(fromId: string, list: TrainVideo[]): TrainVideo | null {
  const others = list.filter((v) => v.id !== fromId);
  const unfinished = others.filter((v) => !clipProgress(v).complete);
  if (!unfinished.length) return null;
  const cur = list.find((v) => v.id === fromId);
  if (cur) {
    const samePlace = unfinished.find((v) => clipPlaceKey(v) === clipPlaceKey(cur));
    if (samePlace) return samePlace;
    const sameSource = unfinished.find((v) => (v.source || "") === (cur.source || ""));
    if (sameSource) return sameSource;
  }
  return unfinished[0] || null;
}

const SCRUB_FPS = 15;
const SCRUB_MS = 1000 / SCRUB_FPS;
const SCRUB_PREFETCH = 12;

/** Decode cache so hold-scrub can paint as soon as the next frame is ready. */
const frameImgCache = new Map<string, HTMLImageElement>();

function warmFrame(url: string): Promise<HTMLImageElement> {
  const hit = frameImgCache.get(url);
  if (hit?.complete && hit.naturalWidth > 0) return Promise.resolve(hit);
  return new Promise((resolve, reject) => {
    const img = hit ?? new Image();
    const finish = () => {
      frameImgCache.set(url, img);
      resolve(img);
    };
    img.onload = finish;
    img.onerror = () => reject(new Error("frame load failed"));
    frameImgCache.set(url, img);
    if (!hit) img.src = url;
    else if (img.complete && img.naturalWidth > 0) finish();
  });
}

function prefetch(url: string) {
  void warmFrame(url).catch(() => {});
}

export function TrainPage({ onToast }: { onToast: (t: Omit<Toast, "id">) => void }) {
  const [videos, setVideos] = useState<TrainVideo[]>([]);
  const [stats, setStats] = useState<TrainStats | null>(null);
  const [browsePlace, setBrowsePlace] = useState<string | null>(null);
  const [browseOutcome, setBrowseOutcome] = useState<string | null>(null);
  const [progressFilter, setProgressFilter] = useState<"all" | "todo" | "done">("all");
  const [clipsOpen, setClipsOpen] = useState(false);
  const [videoId, setVideoId] = useState("");
  const [frameI, setFrameI] = useState(0);
  const [nFrames, setNFrames] = useState(0);
  const [frameStatus, setFrameStatus] = useState("");
  const [savedBoxes, setSavedBoxes] = useState<number[][]>([]);
  const [labelMap, setLabelMap] = useState<LabelMap>({});
  const [boxMap, setBoxMap] = useState<BoxMap>({});
  const [labelCounts, setLabelCounts] = useState({
    ball: 0,
    negative: 0,
    skip: 0,
    todo: 0,
    done: 0,
  });
  const [bust, setBust] = useState(0);
  const stripRef = useRef<HTMLDivElement | null>(null);
  const timelineRef = useRef<HTMLCanvasElement | null>(null);
  const [busy, setBusy] = useState(false);
  const [paintSrc, setPaintSrc] = useState("");
  const [loadSrc, setLoadSrc] = useState("");
  /** Frame index that paintSrc actually shows (may lag frameI while scrubbing). */
  const [paintFrameI, setPaintFrameI] = useState(0);
  const [cursor, setCursor] = useState<{ x: number; y: number } | null>(null);
  const [trainRunning, setTrainRunning] = useState(false);
  const [trainLog, setTrainLog] = useState<string[]>([]);
  const [lastResult, setLastResult] = useState("");

  const stageRef = useRef<HTMLDivElement | null>(null);
  const imgRef = useRef<HTMLImageElement | null>(null);
  const [stageSize, setStageSize] = useState({ w: 0, h: 0 });
  const dragOrigin = useRef<{ x: number; y: number } | null>(null);
  const [draft, setDraft] = useState<Box | null>(null);
  const draftRef = useRef<Box | null>(null);
  const frameRef = useRef(0);
  const videoRef = useRef("");
  const busyRef = useRef(false);
  const nFramesRef = useRef(0);
  const scrubDirRef = useRef(0);
  const scrubTimerRef = useRef<number | null>(null);
  const scrubDelayRef = useRef<number | null>(null);
  const scrubEpochRef = useRef(0);
  const bustRef = useRef(0);
  const labelMapRef = useRef<LabelMap>({});
  const navFramesRef = useRef<number[]>([]);
  const labelTodoRef = useRef(0);
  const goNextClipRef = useRef<() => void>(() => {});
  draftRef.current = draft;
  frameRef.current = frameI;
  videoRef.current = videoId;
  busyRef.current = busy;
  nFramesRef.current = nFrames;
  bustRef.current = bust;
  labelMapRef.current = labelMap;
  labelTodoRef.current = labelCounts.todo;

  // Timeline / scrub only visit non-skip frames (Drop static removes blanks from the path)
  const navFrames = (() => {
    if (nFrames <= 0) return [] as number[];
    const out: number[] = [];
    for (let i = 0; i < nFrames; i++) {
      if (labelMap[i] !== "skip") out.push(i);
    }
    return out;
  })();
  navFramesRef.current = navFrames;
  const navPos = (() => {
    const exact = navFrames.indexOf(frameI);
    if (exact >= 0) return exact;
    // Sitting on a dropped frame — show nearest kept index for the slider
    for (let k = 0; k < navFrames.length; k++) {
      if (navFrames[k]! >= frameI) return k;
    }
    return Math.max(0, navFrames.length - 1);
  })();

  const refreshList = useCallback(async () => {
    try {
      const data = await getTrainVideos();
      setVideos(data.videos);
      setStats(data.stats);
      return data.videos;
    } catch (e) {
      if (e instanceof ApiError) {
        onToast({ kind: "error", title: e.body.title, detail: e.body.detail, hint: e.body.hint });
      }
      return [] as TrainVideo[];
    }
  }, [onToast]);

  const jumpTodo = useCallback(async (vid: string, after = -1) => {
    try {
      const res = await getTrainNextTodo(vid, after);
      if (res.frame_i != null) {
        setFrameI(res.frame_i);
        setDraft(null);
        setBust((b) => b + 1);
        return res.frame_i;
      }
    } catch {
      /* ignore */
    }
    setFrameI(0);
    return 0;
  }, []);

  const selectVideo = useCallback(
    async (id: string) => {
      setVideoId(id);
      setDraft(null);
      setSavedBoxes([]);
      setFrameStatus("");
      setLastResult("");
      setPaintSrc("");
      setLoadSrc("");
      setPaintFrameI(0);
      setCursor(null);
      const meta = videos.find((v) => v.id === id);
      setNFrames(meta?.n_frames || 0);
      await jumpTodo(id, -1);
      setBust((b) => b + 1);
    },
    [jumpTodo, videos],
  );

  useEffect(() => {
    void (async () => {
      const list = await refreshList();
      if (!videoId && list.length) {
        // Prefer an unfinished clip so labeling starts where work remains
        const first = list.find((v) => !clipProgress(v).complete) || list[0]!;
        setVideoId(first.id);
        setNFrames(first.n_frames);
        await jumpTodo(first.id, -1);
      }
    })();
  }, [refreshList, jumpTodo, videoId]);

  const current = videos.find((v) => v.id === videoId) || null;

  useEffect(() => {
    if (!current) {
      setNFrames(0);
      return;
    }
    setNFrames(current.n_frames);
  }, [current?.id, current?.n_frames]);

  const loadLabels = useCallback(async (vid: string) => {
    if (!vid) return;
    try {
      const data = await getTrainLabels(vid);
      const next: LabelMap = {};
      const boxes: BoxMap = {};
      for (const [k, v] of Object.entries(data.labels || {})) {
        next[Number(k)] = v;
      }
      for (const [k, v] of Object.entries(data.boxes || {})) {
        boxes[Number(k)] = v;
      }
      setLabelMap(next);
      setBoxMap(boxes);
      setLabelCounts(data.counts);
      if (data.n_frames > 0) setNFrames(data.n_frames);
    } catch {
      /* ignore */
    }
  }, []);

  useEffect(() => {
    if (!videoId) {
      setLabelMap({});
      setBoxMap({});
      return;
    }
    void loadLabels(videoId);
  }, [videoId, loadLabels]);

  useEffect(() => {
    setFrameStatus(labelMap[frameI] || "");
    setSavedBoxes(boxMap[frameI] || []);
  }, [labelMap, boxMap, frameI]);

  // Draw timeline over kept frames only (skipped/static removed from the strip)
  useEffect(() => {
    const canvas = timelineRef.current;
    if (!canvas || nFrames <= 0) return;
    const parent = canvas.parentElement;
    if (!parent) return;

    const paint = () => {
      const nav = navFramesRef.current;
      if (nav.length <= 0) return;
      const cssW = parent.clientWidth || 600;
      const cssH = 18;
      const dpr = window.devicePixelRatio || 1;
      canvas.width = Math.max(1, Math.floor(cssW * dpr));
      canvas.height = Math.floor(cssH * dpr);
      canvas.style.width = `${cssW}px`;
      canvas.style.height = `${cssH}px`;
      const ctx = canvas.getContext("2d");
      if (!ctx) return;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.fillStyle = "#1f2330";
      ctx.fillRect(0, 0, cssW, cssH);
      const colW = cssW / nav.length;
      const map = labelMapRef.current;
      for (let k = 0; k < nav.length; k++) {
        const i = nav[k]!;
        const st = map[i] || "";
        if (!st) continue;
        ctx.fillStyle = statusHex(st);
        ctx.fillRect(k * colW, 0, Math.max(1, colW), cssH);
      }
      let pos = nav.indexOf(frameRef.current);
      if (pos < 0) {
        pos = 0;
        for (let k = 0; k < nav.length; k++) {
          if (nav[k]! >= frameRef.current) {
            pos = k;
            break;
          }
          pos = k;
        }
      }
      const x = (pos + 0.5) * colW;
      ctx.fillStyle = "#ffffff";
      ctx.fillRect(Math.max(0, x - 1.5), 0, 3, cssH);
    };

    paint();
    const ro = new ResizeObserver(paint);
    ro.observe(parent);
    return () => ro.disconnect();
  }, [labelMap, nFrames, frameI]);

  // If Drop static (or Skip) left us on a removed frame, snap to the nearest kept one
  useEffect(() => {
    if (nFrames <= 0) return;
    if (labelMap[frameI] !== "skip") return;
    let snap: number | null = null;
    for (let i = frameI + 1; i < nFrames; i++) {
      if (labelMap[i] !== "skip") {
        snap = i;
        break;
      }
    }
    if (snap == null) {
      for (let i = frameI - 1; i >= 0; i--) {
        if (labelMap[i] !== "skip") {
          snap = i;
          break;
        }
      }
    }
    if (snap != null && snap !== frameI) {
      setFrameI(snap);
      setDraft(null);
    }
  }, [labelMap, frameI, nFrames]);

  // Keep nearby strip scrolled so current frame stays centered
  useEffect(() => {
    const root = stripRef.current;
    if (!root) return;
    const el = root.querySelector(`[data-frame="${frameI}"]`) as HTMLElement | null;
    el?.scrollIntoView({ inline: "center", block: "nearest", behavior: "smooth" });
  }, [frameI, nFrames]);

  // Stage bounds for letterboxing — full FOV, never crop
  useEffect(() => {
    const el = stageRef.current;
    if (!el) return;
    const measure = () => {
      const r = el.getBoundingClientRect();
      setStageSize({ w: Math.max(0, Math.floor(r.width)), h: Math.max(0, Math.floor(r.height)) });
    };
    measure();
    const ro = new ResizeObserver(measure);
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  // Queue next frame decode; keep paintSrc until it arrives (flip-book, no flash)
  useEffect(() => {
    if (!videoId || nFrames <= 0) return;
    const url = trainFrameUrl(videoId, frameI, bust);
    setLoadSrc(url);
    const dir = scrubDirRef.current || 1;
    const nav = navFramesRef.current;
    const pos = nav.indexOf(frameI);
    // Warm a runway ahead along kept frames so hold-scrub can keep up
    if (pos >= 0) {
      for (let k = 1; k <= SCRUB_PREFETCH; k++) {
        const i = nav[pos + dir * k];
        if (i != null) prefetch(trainFrameUrl(videoId, i, bust));
      }
      const back = nav[pos - dir];
      if (back != null) prefetch(trainFrameUrl(videoId, back, bust));
    }
  }, [videoId, frameI, nFrames, bust, labelMap]);

  // Drop decode cache when switching clips
  useEffect(() => {
    frameImgCache.clear();
  }, [videoId]);

  useEffect(() => {
    let alive = true;
    const tick = async () => {
      try {
        const st = await getTrainStatus();
        if (!alive) return;
        setTrainRunning(st.running);
        setTrainLog(st.log_tail || []);
        if (st.stats) setStats(st.stats);
        if (!st.running && st.last?.ok) {
          void refreshList();
        }
      } catch {
        /* ignore */
      }
    };
    void tick();
    const id = window.setInterval(tick, trainRunning ? 1500 : 10000);
    return () => {
      alive = false;
      window.clearInterval(id);
    };
  }, [trainRunning, refreshList]);

  function goFrame(i: number) {
    const n = nFramesRef.current;
    if (n <= 0) return;
    const next = Math.max(0, Math.min(n - 1, i));
    if (next === frameRef.current) return;
    setFrameI(next);
    setDraft(null);
  }

  /** Next kept (non-skip) frame in direction, or null at the end of the nav path. */
  function nextKept(from: number, dir: number): number | null {
    const n = nFramesRef.current;
    let i = from + dir;
    while (i >= 0 && i < n) {
      if (labelMapRef.current[i] !== "skip") return i;
      i += dir;
    }
    return null;
  }

  /** Advance `steps` kept frames (skips Drop-static / Skip frames). */
  function stepKept(from: number, dir: number, steps = 1): number | null {
    let cur = from;
    let last: number | null = null;
    for (let s = 0; s < steps; s++) {
      const nxt = nextKept(cur, dir);
      if (nxt == null) return last;
      last = nxt;
      cur = nxt;
    }
    return last;
  }

  function stopScrub() {
    scrubDirRef.current = 0;
    if (scrubDelayRef.current != null) {
      window.clearTimeout(scrubDelayRef.current);
      scrubDelayRef.current = null;
    }
    if (scrubTimerRef.current != null) {
      window.clearTimeout(scrubTimerRef.current);
      scrubTimerRef.current = null;
    }
  }

  function showScrubFrame(i: number, url: string) {
    frameRef.current = i;
    setFrameI(i);
    setDraft(null);
    setLoadSrc(url);
    setPaintSrc(url);
    setPaintFrameI(i);
  }

  function startScrub(dir: number) {
    if (
      scrubDirRef.current === dir &&
      (scrubTimerRef.current != null || scrubDelayRef.current != null)
    ) {
      return;
    }
    stopScrub();
    scrubDirRef.current = dir;
    // One press → exactly one kept frame
    const one = stepKept(frameRef.current, dir, 1);
    if (one != null) goFrame(one);
    // Continuous scrub only after a real hold (~280ms)
    scrubDelayRef.current = window.setTimeout(() => {
      scrubDelayRef.current = null;
      if (scrubDirRef.current !== dir) return;
      scrubEpochRef.current = performance.now();

      const loop = () => {
        if (scrubDirRef.current !== dir) return;
        const n = nFramesRef.current;
        const vid = videoRef.current;
        if (!vid || n <= 0) {
          stopScrub();
          return;
        }

        const now = performance.now();
        // Skip ahead if decode lagged so playback keeps up with the hold
        let steps = Math.round((now - scrubEpochRef.current) / SCRUB_MS);
        if (steps < 1) steps = 1;
        if (steps > 4) steps = 4;
        scrubEpochRef.current += steps * SCRUB_MS;
        if (scrubEpochRef.current < now - SCRUB_MS * 3) scrubEpochRef.current = now;

        const next = stepKept(frameRef.current, dir, steps);
        if (next == null || next === frameRef.current) {
          stopScrub();
          return;
        }

        const b = bustRef.current;
        const nav = navFramesRef.current;
        const pos = nav.indexOf(next);
        if (pos >= 0) {
          for (let k = 1; k <= SCRUB_PREFETCH; k++) {
            const i = nav[pos + dir * k];
            if (i != null) prefetch(trainFrameUrl(vid, i, b));
          }
        }

        const url = trainFrameUrl(vid, next, b);
        const t0 = performance.now();
        void warmFrame(url)
          .then(() => {
            if (scrubDirRef.current !== dir) return;
            showScrubFrame(next, url);
            const took = performance.now() - t0;
            scrubTimerRef.current = window.setTimeout(loop, Math.max(0, SCRUB_MS - took));
          })
          .catch(() => {
            if (scrubDirRef.current !== dir) return;
            // Still advance index so motion doesn't stall on a bad frame
            goFrame(next);
            scrubTimerRef.current = window.setTimeout(loop, SCRUB_MS);
          });
      };

      loop();
    }, 280);
  }

  useEffect(() => () => stopScrub(), []);

  const apply = useCallback(
    async (
      action: "ball" | "negative" | "skip" | "clear",
      box?: Box | null,
      advance = true,
    ) => {
      const vid = videoRef.current;
      const fi = frameRef.current;
      if (!vid || busyRef.current) return;
      // Fixing an already-labeled frame — stay put so you can confirm the change
      const fixing = Boolean(labelMapRef.current[fi]);
      const shouldAdvance = advance && action !== "clear" && !fixing;
      setBusy(true);
      try {
        const res = await postTrainLabel(vid, fi, action, box ?? null);
        const data = res.data;
        const st = data.status || "";
        setFrameStatus(st);
        setSavedBoxes(data.boxes || []);
        setDraft(null);
        // Optimistic timeline update — visible immediately
        setLabelMap((prev) => {
          const next = { ...prev };
          if (!st) delete next[fi];
          else next[fi] = st;
          return next;
        });
        setBoxMap((prev) => {
          const next = { ...prev };
          if (!data.boxes?.length) delete next[fi];
          else next[fi] = data.boxes;
          return next;
        });
        const clipFinished = shouldAdvance && data.next_todo == null;
        // Labels/boxes are already on disk (YOLO + annotate JSON) from this POST
        void refreshList();
        void loadLabels(vid);
        if (clipFinished) {
          setLastResult("Clip done");
          onToast({
            kind: "success",
            title: "Clip finished",
            detail: "Labels saved. Press Next clip, or Train when you’re ready.",
          });
        } else if (fixing && action === "clear") setLastResult("Cleared — relabel");
        else if (fixing && action === "ball") setLastResult("Fixed → Ball");
        else if (fixing && action === "negative") setLastResult("Fixed → No ball");
        else if (fixing && action === "skip") setLastResult("Fixed → Skip");
        else if (action === "ball") setLastResult("Ball — next");
        else if (action === "negative") setLastResult("No ball — next");
        else if (action === "skip") setLastResult("Skipped — next");
        else setLastResult("Cleared");
        if (shouldAdvance && !clipFinished) {
          const nxt =
            data.next_todo != null && data.next_todo !== fi
              ? data.next_todo
              : stepKept(fi, 1) ?? fi;
          setFrameI(nxt);
          setBust((b) => b + 1);
        } else {
          setBust((b) => b + 1);
        }
      } catch (e) {
        if (e instanceof ApiError) {
          onToast({ kind: "error", title: e.body.title, detail: e.body.detail || e.body.title });
        } else {
          onToast({ kind: "error", title: "Couldn’t save", detail: String(e) });
        }
      } finally {
        setBusy(false);
      }
    },
    [loadLabels, onToast, refreshList],
  );

  function clientToNorm(clientX: number, clientY: number): { x: number; y: number } | null {
    const img = imgRef.current;
    if (!img) return null;
    const rect = img.getBoundingClientRect();
    if (rect.width < 1 || rect.height < 1) return null;
    return {
      x: Math.max(0, Math.min(1, (clientX - rect.left) / rect.width)),
      y: Math.max(0, Math.min(1, (clientY - rect.top) / rect.height)),
    };
  }

  function onPointerDown(e: ReactPointerEvent) {
    if (e.button !== 0 || busyRef.current) return;
    // Only box on the frame that's actually painted (coords match full FOV jpeg)
    if (paintFrameI !== frameRef.current) return;
    const p = clientToNorm(e.clientX, e.clientY);
    if (!p) return;
    (e.currentTarget as HTMLElement).setPointerCapture(e.pointerId);
    dragOrigin.current = p;
    setCursor(p);
    setDraft({ x: p.x, y: p.y, w: 0, h: 0 });
  }

  function onPointerMove(e: ReactPointerEvent) {
    const p = clientToNorm(e.clientX, e.clientY);
    if (p) setCursor(p);
    if (!dragOrigin.current || !p) return;
    const o = dragOrigin.current;
    setDraft({
      x: Math.min(o.x, p.x),
      y: Math.min(o.y, p.y),
      w: Math.abs(p.x - o.x),
      h: Math.abs(p.y - o.y),
    });
  }

  function onPointerUp() {
    dragOrigin.current = null;
    const box = draftRef.current;
    // Assembly line: release a real box → save ball & advance
    if (box && box.w >= 0.008 && box.h >= 0.008) {
      void apply("ball", box);
      return;
    }
    if (box && (box.w > 0 || box.h > 0)) setDraft(null);
  }

  function onPointerLeave() {
    if (!dragOrigin.current) setCursor(null);
  }

  useEffect(() => {
    const isScrubKey = (key: string) =>
      key === "ArrowRight" ||
      key === "ArrowLeft" ||
      key === "ArrowUp" ||
      key === "ArrowDown" ||
      key === "d" ||
      key === "D" ||
      key === "a" ||
      key === "A";

    const onKeyDown = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement) return;
      const key = e.key;

      if (key === "ArrowRight" || key === "d" || key === "D") {
        e.preventDefault();
        if (e.repeat) return; // our interval handles hold
        startScrub(1);
        return;
      }
      if (key === "ArrowLeft" || key === "a" || key === "A") {
        e.preventDefault();
        if (e.repeat) return;
        startScrub(-1);
        return;
      }
      if (key === "ArrowUp") {
        e.preventDefault();
        if (e.repeat) return;
        startScrub(1);
        return;
      }
      if (key === "ArrowDown") {
        e.preventDefault();
        if (e.repeat) return;
        startScrub(-1);
        return;
      }

      if (e.repeat) return;

      if (key === "n" || key === "N") {
        e.preventDefault();
        stopScrub();
        void apply("negative");
        return;
      }
      if (key === "s" || key === "S" || key === " ") {
        e.preventDefault();
        stopScrub();
        void apply("skip");
        return;
      }
      if (key === "Enter" || key === "b" || key === "B") {
        e.preventDefault();
        stopScrub();
        const box = draftRef.current;
        if (!box || box.w < 0.008 || box.h < 0.008) {
          onToast({ kind: "warn", title: "Drag a box around the ball, then release" });
          return;
        }
        void apply("ball", box);
        return;
      }
      if (key === "Tab") {
        e.preventDefault();
        stopScrub();
        if (labelTodoRef.current < 1) {
          goNextClipRef.current();
          return;
        }
        void jumpTodo(videoRef.current, frameRef.current);
        return;
      }
      if (key === "Escape") {
        e.preventDefault();
        stopScrub();
        setDraft(null);
        setClipsOpen(false);
        return;
      }
      if (key === "Backspace" || key === "Delete") {
        e.preventDefault();
        stopScrub();
        void apply("clear", null, false);
      }
    };

    const onKeyUp = (e: KeyboardEvent) => {
      if (isScrubKey(e.key)) {
        e.preventDefault();
        stopScrub();
      }
    };

    window.addEventListener("keydown", onKeyDown);
    window.addEventListener("keyup", onKeyUp);
    window.addEventListener("blur", stopScrub);
    return () => {
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("keyup", onKeyUp);
      window.removeEventListener("blur", stopScrub);
      stopScrub();
    };
  }, [apply, jumpTodo, onToast]);

  async function onStartTrain() {
    try {
      const res = await startTrain();
      setTrainRunning(true);
      void refreshList();
      const n = res.data?.stats?.train_images ?? stats?.train_images ?? 0;
      onToast({
        kind: "success",
        title: "Training started",
        detail: `Training on all ${n} labeled frames · leave this tab open`,
      });
    } catch (e) {
      if (e instanceof ApiError) {
        onToast({ kind: "error", title: e.body.title, detail: e.body.detail });
      }
    }
  }

  async function onDropStatic() {
    const vid = videoRef.current;
    if (!vid || busyRef.current) return;
    setBusy(true);
    try {
      const res = await postTrainSkipStatic(vid);
      const d = res.data;
      await loadLabels(vid);
      void refreshList();
      setBust((b) => b + 1);
      if (d.kept_todo < 1 || d.next_todo == null) {
        setLastResult(`Dropped ${d.skipped} — clip done`);
        onToast({
          kind: "success",
          title: "Static dropped — clip done",
          detail: `Skipped ${d.skipped}. Press Next clip, or Train when you’re ready.`,
        });
      } else {
        setFrameI(d.next_todo);
        setDraft(null);
        setLastResult(`Dropped ${d.skipped} static`);
        onToast({
          kind: "success",
          title: "Static frames skipped",
          detail: `Skipped ${d.skipped} blank frames · ${d.kept_todo} left to label`,
        });
      }
    } catch (e) {
      if (e instanceof ApiError) {
        onToast({ kind: "error", title: e.body.title, detail: e.body.detail || e.body.title });
      } else {
        onToast({ kind: "error", title: "Couldn’t drop static frames", detail: String(e) });
      }
    } finally {
      setBusy(false);
    }
  }

  // Overlay boxes for the painted frame only — avoids mismatch while flip-book lags
  const paintBoxes: number[][] =
    paintFrameI === frameI ? savedBoxes : boxMap[paintFrameI] || [];
  const displayBoxes: Box[] =
    draft && paintFrameI === frameI
      ? [draft]
      : paintBoxes.map(([cx, cy, w, h]) => ({
          x: cx - w / 2,
          y: cy - h / 2,
          w,
          h,
        }));

  const clipFullyLabeled = nFrames > 0 && labelCounts.todo === 0;
  const nextUnfinishedClip = pickNextUnfinishedClip(videoId, videos);
  const nextAnyClip = videos.find((v) => v.id !== videoId) || null;

  function goNextClip() {
    const target = nextUnfinishedClip || nextAnyClip;
    if (target) {
      void selectVideo(target.id);
      setClipsOpen(false);
      return;
    }
    setClipsOpen(true);
  }
  goNextClipRef.current = goNextClip;

  const hint = draft
    ? frameStatus
      ? `Release to change ${statusWord(frameStatus)} → Ball`
      : "Release to save"
    : clipFullyLabeled
      ? nextUnfinishedClip
        ? "Clip done — press Next clip (Tab)"
        : "All clips done — press Train"
      : frameStatus
        ? `${statusWord(frameStatus)} — Skip / No ball / redraw to fix · Del clears`
        : "Drag box · N empty · Space skip · Drop static";

  const donePct = nFrames
    ? Math.round((100 * labelCounts.done) / nFrames)
    : 0;

  const matchesProgress = (v: TrainVideo) => {
    const prog = clipProgress(v);
    if (progressFilter === "todo" && prog.complete) return false;
    if (progressFilter === "done" && !prog.complete) return false;
    return true;
  };

  const sortClips = (list: TrainVideo[]) =>
    list.slice().sort((a, b) => {
      const pa = clipProgress(a);
      const pb = clipProgress(b);
      const rank = (p: ReturnType<typeof clipProgress>) => (p.complete ? 2 : p.untouched ? 0 : 1);
      const d = rank(pa) - rank(pb);
      if (d !== 0) return d;
      return shortName(a).localeCompare(shortName(b));
    });

  const rootFolders = (() => {
    const keys = new Set<string>();
    for (const v of videos) keys.add(clipPlaceKey(v));
    return Array.from(keys).sort((a, b) => folderTitle(a).localeCompare(folderTitle(b)));
  })();

  const placeClips = browsePlace
    ? videos.filter((v) => clipPlaceKey(v) === browsePlace && matchesProgress(v))
    : [];

  const outcomeFolders = (() => {
    if (!browsePlace || browsePlace === FOLDER_DATASET || browsePlace === FOLDER_DEMOS) return [];
    const keys = new Set<string>();
    for (const v of placeClips) keys.add(v.outcome || "uncategorized");
    return Array.from(keys).sort((a, b) =>
      (outcomeLabel(a) || a).localeCompare(outcomeLabel(b) || b),
    );
  })();

  const showOutcomeFolders =
    Boolean(browsePlace) &&
    browseOutcome == null &&
    outcomeFolders.length > 0 &&
    browsePlace !== FOLDER_DATASET &&
    browsePlace !== FOLDER_DEMOS;

  const fileClips = sortClips(
    !browsePlace
      ? []
      : browseOutcome != null
        ? placeClips.filter((v) => (v.outcome || "uncategorized") === browseOutcome)
        : showOutcomeFolders
          ? []
          : placeClips,
  );

  const todoClipCount = videos.filter((v) => !clipProgress(v).complete).length;
  const doneClipCount = videos.filter((v) => clipProgress(v).complete && v.n_frames > 0).length;
  const currentClip = videos.find((v) => v.id === videoId) || null;

  function openClipsBrowser() {
    if (currentClip) {
      const place = clipPlaceKey(currentClip);
      setBrowsePlace(place);
      if (place === FOLDER_DATASET || place === FOLDER_DEMOS) {
        setBrowseOutcome(null);
      } else {
        setBrowseOutcome(currentClip.outcome || "uncategorized");
      }
    } else {
      setBrowsePlace(null);
      setBrowseOutcome(null);
    }
    setClipsOpen(true);
  }

  function browseUp() {
    if (browseOutcome != null) setBrowseOutcome(null);
    else if (browsePlace != null) setBrowsePlace(null);
  }

  const nearbyFrames = (() => {
    if (navFrames.length <= 0) return [] as number[];
    const radius = 14;
    const start = Math.max(0, navPos - radius);
    const end = Math.min(navFrames.length - 1, navPos + radius);
    return navFrames.slice(start, end + 1);
  })();

  function onTimelineClick(e: ReactMouseEvent<HTMLCanvasElement>) {
    if (navFrames.length <= 0) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const k = Math.max(0, Math.min(navFrames.length - 1, Math.floor((x / rect.width) * navFrames.length)));
    goFrame(navFrames[k]!);
  }

  const fitW = stageSize.w > 0 ? stageSize.w : undefined;
  const fitH = stageSize.h > 0 ? stageSize.h : undefined;

  return (
    <div className="flex h-full min-h-0 flex-col bg-ink-950">
      {/* Clip picker — one compact row; expand to choose */}
      <div className="relative z-20 shrink-0 border-b border-ink-700 bg-ink-950">
        <div className="flex items-center gap-1.5 px-2 py-1">
          <button
            type="button"
            className="flex min-h-7 min-w-0 flex-1 items-center gap-2 rounded border border-ink-700 bg-ink-900 px-2 py-0.5 text-left hover:border-ink-600"
            onClick={() => (clipsOpen ? setClipsOpen(false) : openClipsBrowser())}
            title={clipsOpen ? "Hide clips" : "Browse clips"}
          >
            {currentClip ? (
              <>
                <span
                  className={`h-2 w-2 shrink-0 rounded-full ${
                    clipProgress(currentClip).complete
                      ? "bg-pitch-500"
                      : clipProgress(currentClip).untouched
                        ? "bg-amber-warn"
                        : "bg-steel-400"
                  }`}
                />
                <span
                  className={`shrink-0 text-[10px] font-semibold uppercase ${
                    clipProgress(currentClip).complete
                      ? "text-pitch-400"
                      : clipProgress(currentClip).untouched
                        ? "text-amber-warn"
                        : "text-steel-300"
                  }`}
                >
                  {clipProgress(currentClip).complete
                    ? "Done"
                    : clipProgress(currentClip).untouched
                      ? "Todo"
                      : "Partial"}
                </span>
                <span className="min-w-0 truncate text-[11px] font-medium text-mist-100">
                  {shortName(currentClip)}
                </span>
                <span className="hidden min-w-0 truncate text-[10px] text-mist-500 sm:inline">
                  {[placeLabel(currentClip.place), outcomeLabel(currentClip.outcome)].filter(Boolean).join(" · ")}
                </span>
                <span className="ml-auto shrink-0 tabular-nums text-[10px] text-mist-500">
                  {clipProgress(currentClip).done}/{clipProgress(currentClip).n || 0}
                  {clipProgress(currentClip).todo > 0 ? (
                    <span className="text-amber-warn"> · {clipProgress(currentClip).todo} left</span>
                  ) : null}
                </span>
              </>
            ) : (
              <span className="text-[11px] text-mist-500">Choose a clip…</span>
            )}
            <span className="shrink-0 text-[10px] text-mist-500">{clipsOpen ? "▴" : "▾"}</span>
          </button>
          <span className="hidden shrink-0 tabular-nums text-[10px] text-mist-500 sm:inline">
            <span className="text-pitch-400">{stats?.with_ball ?? 0}</span>B
            <span className="mx-1 text-mist-700">·</span>
            <span className="text-coral-bad">{stats?.negatives ?? 0}</span>N
          </span>
          <button
            type="button"
            className="btn-secondary min-h-7 shrink-0 px-2 text-[11px]"
            disabled={!videoId || busy}
            onClick={() => void onDropStatic()}
            title="Skip unlabeled frames with no motion — only label movers"
          >
            {busy ? "…" : "Drop static"}
          </button>
          <button
            type="button"
            className="btn-primary min-h-7 shrink-0 px-2.5 text-[11px]"
            disabled={trainRunning || (stats?.train_images ?? 0) < 1}
            onClick={() => void onStartTrain()}
            title={
              (stats?.train_images ?? 0) < 1
                ? "Label some Ball / No ball frames first — they save straight to the train set"
                : `Train on all ${stats?.train_images} saved frames (${stats?.with_ball ?? 0} ball · ${stats?.negatives ?? 0} empty)`
            }
          >
            {trainRunning ? "…" : "Train"}
          </button>
        </div>

        {clipsOpen ? (
          <div className="absolute left-0 right-0 top-full z-30 border-b border-ink-700 bg-ink-950 shadow-lg shadow-black/40">
            {/* Path bar — like a file browser */}
            <div className="flex flex-wrap items-center gap-1 border-t border-ink-800 px-2 py-1.5">
              <button
                type="button"
                className="btn-ghost min-h-7 px-2 text-[11px]"
                disabled={browsePlace == null}
                onClick={() => browseUp()}
                title="Go up"
              >
                ↑ Up
              </button>
              <nav className="flex min-w-0 flex-1 items-center gap-1 overflow-x-auto text-[11px]">
                <button
                  type="button"
                  className={`shrink-0 rounded px-1.5 py-0.5 ${
                    browsePlace == null ? "bg-ink-800 text-mist-100" : "text-steel-300 hover:bg-ink-900"
                  }`}
                  onClick={() => {
                    setBrowsePlace(null);
                    setBrowseOutcome(null);
                  }}
                >
                  Clips
                </button>
                {browsePlace ? (
                  <>
                    <span className="shrink-0 text-mist-600">/</span>
                    <button
                      type="button"
                      className={`min-w-0 truncate rounded px-1.5 py-0.5 ${
                        browseOutcome == null ? "bg-ink-800 text-mist-100" : "text-steel-300 hover:bg-ink-900"
                      }`}
                      onClick={() => setBrowseOutcome(null)}
                    >
                      {folderTitle(browsePlace)}
                    </button>
                  </>
                ) : null}
                {browseOutcome != null ? (
                  <>
                    <span className="shrink-0 text-mist-600">/</span>
                    <span className="min-w-0 truncate rounded bg-ink-800 px-1.5 py-0.5 text-mist-100">
                      {outcomeLabel(browseOutcome) || (browseOutcome === "uncategorized" ? "Other" : browseOutcome)}
                    </span>
                  </>
                ) : null}
              </nav>
              <div className="flex min-h-7 overflow-hidden rounded border border-ink-700 text-[11px]">
                {(
                  [
                    ["all", "All"],
                    ["todo", `Todo ${todoClipCount}`],
                    ["done", `Done ${doneClipCount}`],
                  ] as const
                ).map(([key, label]) => (
                  <button
                    key={key}
                    type="button"
                    className={`px-2 py-0.5 ${
                      progressFilter === key ? "bg-ink-800 text-mist-100" : "text-mist-500 hover:bg-ink-900"
                    }`}
                    onClick={() => setProgressFilter(key)}
                  >
                    {label}
                  </button>
                ))}
              </div>
              <button
                type="button"
                className="btn-ghost min-h-7 px-1.5 text-[11px]"
                onClick={() => void refreshList()}
                title="Refresh"
              >
                ↻
              </button>
              <button type="button" className="btn-ghost min-h-7 px-2 text-[11px]" onClick={() => setClipsOpen(false)}>
                Close
              </button>
            </div>

            {/* Column header */}
            <div className="grid grid-cols-[minmax(0,1fr)_5.5rem_4.5rem_4rem] gap-2 border-t border-ink-800 bg-ink-900/80 px-3 py-1 text-[10px] font-medium uppercase tracking-wide text-mist-600">
              <span>Name</span>
              <span>Status</span>
              <span className="text-right">Labeled</span>
              <span className="text-right">Type</span>
            </div>

            <div className="max-h-[42vh] overflow-y-auto">
              {videos.length === 0 ? (
                <div className="px-3 py-3 text-[11px] text-mist-500">
                  No clips yet. Save from Watch, or drop mp4s in dataset/football/videos/
                </div>
              ) : browsePlace == null ? (
                rootFolders.length === 0 ? (
                  <div className="px-3 py-3 text-[11px] text-mist-500">No folders</div>
                ) : (
                  rootFolders.map((key) => {
                    const all = videos.filter((v) => clipPlaceKey(v) === key);
                    const visible = all.filter(matchesProgress);
                    const todo = all.filter((v) => !clipProgress(v).complete).length;
                    if (progressFilter !== "all" && visible.length === 0) return null;
                    return (
                      <button
                        key={key}
                        type="button"
                        onClick={() => {
                          setBrowsePlace(key);
                          setBrowseOutcome(null);
                        }}
                        className="grid w-full grid-cols-[minmax(0,1fr)_5.5rem_4.5rem_4rem] items-center gap-2 border-b border-ink-900 px-3 py-2 text-left hover:bg-ink-900/80"
                      >
                        <span className="flex min-w-0 items-center gap-2">
                          <span className="shrink-0 text-[13px] text-amber-warn/90" aria-hidden>
                            ▣
                          </span>
                          <span className="truncate text-xs font-medium text-mist-100">{folderTitle(key)}</span>
                        </span>
                        <span className="text-[10px] text-mist-500">
                          {todo > 0 ? <span className="text-amber-warn">{todo} todo</span> : "done"}
                        </span>
                        <span className="text-right text-[10px] tabular-nums text-mist-500">{all.length}</span>
                        <span className="text-right text-[10px] text-mist-600">Folder</span>
                      </button>
                    );
                  })
                )
              ) : showOutcomeFolders ? (
                outcomeFolders.map((out) => {
                  const all = placeClips.filter((v) => (v.outcome || "uncategorized") === out);
                  const todo = all.filter((v) => !clipProgress(v).complete).length;
                  if (all.length === 0) return null;
                  return (
                    <button
                      key={out}
                      type="button"
                      onClick={() => setBrowseOutcome(out)}
                      className="grid w-full grid-cols-[minmax(0,1fr)_5.5rem_4.5rem_4rem] items-center gap-2 border-b border-ink-900 px-3 py-2 text-left hover:bg-ink-900/80"
                    >
                      <span className="flex min-w-0 items-center gap-2">
                        <span className="shrink-0 text-[13px] text-amber-warn/90" aria-hidden>
                          ▣
                        </span>
                        <span className="truncate text-xs font-medium text-mist-100">
                          {outcomeLabel(out) || (out === "uncategorized" ? "Other" : out)}
                        </span>
                      </span>
                      <span className="text-[10px] text-mist-500">
                        {todo > 0 ? <span className="text-amber-warn">{todo} todo</span> : "done"}
                      </span>
                      <span className="text-right text-[10px] tabular-nums text-mist-500">{all.length}</span>
                      <span className="text-right text-[10px] text-mist-600">Folder</span>
                    </button>
                  );
                })
              ) : fileClips.length === 0 ? (
                <div className="px-3 py-3 text-[11px] text-mist-500">No clips in this folder</div>
              ) : (
                fileClips.map((v) => {
                  const prog = clipProgress(v);
                  const active = videoId === v.id;
                  return (
                    <button
                      key={v.id}
                      type="button"
                      onClick={() => {
                        void selectVideo(v.id);
                        setClipsOpen(false);
                      }}
                      className={`grid w-full grid-cols-[minmax(0,1fr)_5.5rem_4.5rem_4rem] items-center gap-2 border-b border-ink-900 px-3 py-2 text-left last:border-b-0 ${
                        active ? "bg-ink-800" : "hover:bg-ink-900/80"
                      }`}
                    >
                      <span className="flex min-w-0 items-center gap-2">
                        <span className="shrink-0 text-[12px] text-mist-500" aria-hidden>
                          ▭
                        </span>
                        <span className="truncate text-xs font-medium text-mist-100">{shortName(v)}.mp4</span>
                      </span>
                      <span
                        className={`text-[10px] font-medium ${
                          prog.complete
                            ? "text-pitch-400"
                            : prog.untouched
                              ? "text-amber-warn"
                              : "text-steel-300"
                        }`}
                      >
                        {prog.complete ? "Done" : prog.untouched ? "Todo" : "Partial"}
                      </span>
                      <span className="text-right text-[10px] tabular-nums text-mist-500">
                        {prog.done}/{prog.n || 0}
                      </span>
                      <span className="truncate text-right text-[10px] text-mist-600">
                        {outcomeLabel(v.outcome) || (v.source === "folder" ? "video" : v.source || "clip")}
                      </span>
                    </button>
                  );
                })
              )}
            </div>
          </div>
        ) : null}
      </div>
      {trainRunning || trainLog.length > 0 ? (
        <pre className="max-h-8 shrink-0 overflow-auto border-b border-ink-800 px-2 py-0.5 font-mono text-[9px] text-mist-600">
          {trainLog.slice(-2).join("\n") || "Training…"}
        </pre>
      ) : null}

      <div
        className={`flex h-6 shrink-0 items-center justify-between gap-2 border-b px-2 text-[11px] ${
          draft
            ? "border-pitch-500/40 bg-pitch-500/10 text-pitch-400"
            : clipFullyLabeled
              ? "border-pitch-500/40 bg-pitch-500/10 text-pitch-400"
              : "border-ink-700 bg-ink-950 text-mist-500"
        }`}
      >
        <span className="min-w-0 truncate">{hint}</span>
        <span
          className="shrink-0 tabular-nums text-mist-400"
          title={nFrames ? `Raw frame ${frameI + 1} of ${nFrames}` : undefined}
        >
          {navFrames.length ? `${navPos + 1}/${navFrames.length}` : "—"}
          {lastResult ? ` · ${lastResult}` : ""}
        </span>
      </div>

      {clipFullyLabeled ? (
        <div className="flex shrink-0 flex-wrap items-center gap-2 border-b border-pitch-500/30 bg-pitch-500/10 px-2 py-1.5">
          <span className="text-[11px] font-medium text-pitch-400">
            Clip done — labels saved
            {nextUnfinishedClip ? ` · next up: ${shortName(nextUnfinishedClip)}` : ""}
          </span>
          <button
            type="button"
            className="btn-primary min-h-7 px-2.5 text-[11px]"
            onClick={() => goNextClip()}
            title="Tab"
          >
            {nextUnfinishedClip ? "Next clip" : nextAnyClip ? "Next clip" : "Choose clip"}
          </button>
          {(stats?.train_images ?? 0) >= 1 ? (
            <button
              type="button"
              className="btn-secondary min-h-7 px-2 text-[11px]"
              disabled={trainRunning}
              onClick={() => void onStartTrain()}
              title={`Train on all ${stats?.train_images} labeled frames`}
            >
              {trainRunning ? "Training…" : `Train (${stats?.train_images})`}
            </button>
          ) : null}
          <button
            type="button"
            className="btn-ghost min-h-7 px-2 text-[11px]"
            onClick={() => setClipsOpen(true)}
          >
            Browse
          </button>
        </div>
      ) : null}

      {/* Full FOV stage — letterbox, never crop */}
      <div ref={stageRef} className="relative min-h-0 min-w-0 flex-1 overflow-hidden bg-black">
        {videoId && nFrames > 0 ? (
          <div className="absolute inset-0 flex items-center justify-center">
            <div
              className="relative max-h-full max-w-full cursor-none touch-none"
              style={{
                lineHeight: 0,
                maxWidth: fitW,
                maxHeight: fitH,
              }}
              onPointerDown={onPointerDown}
              onPointerMove={onPointerMove}
              onPointerUp={onPointerUp}
              onPointerCancel={onPointerUp}
              onPointerLeave={onPointerLeave}
            >
              {paintSrc ? (
                <img
                  ref={imgRef}
                  src={paintSrc}
                  alt={`Frame ${paintFrameI + 1}`}
                  className="block max-h-full max-w-full select-none object-contain"
                  style={{
                    width: "auto",
                    height: "auto",
                    maxWidth: fitW ?? "100%",
                    maxHeight: fitH ?? "100%",
                    objectFit: "contain",
                  }}
                  draggable={false}
                />
              ) : (
                <div className="px-4 py-8 text-xs text-mist-500">Loading…</div>
              )}
              {loadSrc && loadSrc !== paintSrc ? (
                <img
                  src={loadSrc}
                  alt=""
                  data-frame={frameI}
                  className="pointer-events-none absolute left-0 top-0 h-px w-px opacity-0"
                  draggable={false}
                  onLoad={(e) => {
                    const fi = Number(e.currentTarget.dataset.frame);
                    setPaintSrc(e.currentTarget.currentSrc || e.currentTarget.src);
                    if (Number.isFinite(fi)) setPaintFrameI(fi);
                  }}
                />
              ) : null}
              {/* Full-frame black dotted guides + small fixed green tip */}
              {cursor && !draft ? (
                <>
                  <svg
                    className="pointer-events-none absolute inset-0 h-full w-full overflow-visible"
                    aria-hidden
                  >
                    <line
                      x1="0%"
                      y1={`${cursor.y * 100}%`}
                      x2="100%"
                      y2={`${cursor.y * 100}%`}
                      stroke="rgba(0,0,0,0.8)"
                      strokeWidth="2"
                      strokeDasharray="6 8"
                    />
                    <line
                      x1={`${cursor.x * 100}%`}
                      y1="0%"
                      x2={`${cursor.x * 100}%`}
                      y2="100%"
                      stroke="rgba(0,0,0,0.8)"
                      strokeWidth="2"
                      strokeDasharray="6 8"
                    />
                  </svg>
                  <svg
                    className="pointer-events-none absolute overflow-visible"
                    width="40"
                    height="40"
                    viewBox="0 0 40 40"
                    style={{
                      left: `${cursor.x * 100}%`,
                      top: `${cursor.y * 100}%`,
                      transform: "translate(-50%, -50%)",
                    }}
                    aria-hidden
                  >
                    <line x1="16" y1="20" x2="18.5" y2="20" stroke="#3dbf6e" strokeWidth="1.25" />
                    <line x1="21.5" y1="20" x2="24" y2="20" stroke="#3dbf6e" strokeWidth="1.25" />
                    <line x1="20" y1="16" x2="20" y2="18.5" stroke="#3dbf6e" strokeWidth="1.25" />
                    <line x1="20" y1="21.5" x2="20" y2="24" stroke="#3dbf6e" strokeWidth="1.25" />
                  </svg>
                </>
              ) : null}
              {draft ? (
                <svg
                  className="pointer-events-none absolute inset-0 h-full w-full overflow-visible"
                  aria-hidden
                >
                  <line
                    x1="0%"
                    y1={`${draft.y * 100}%`}
                    x2="100%"
                    y2={`${draft.y * 100}%`}
                    stroke="rgba(0,0,0,0.8)"
                    strokeWidth="2"
                    strokeDasharray="6 8"
                  />
                  <line
                    x1="0%"
                    y1={`${(draft.y + draft.h) * 100}%`}
                    x2="100%"
                    y2={`${(draft.y + draft.h) * 100}%`}
                    stroke="rgba(0,0,0,0.7)"
                    strokeWidth="2"
                    strokeDasharray="6 8"
                  />
                  <line
                    x1={`${draft.x * 100}%`}
                    y1="0%"
                    x2={`${draft.x * 100}%`}
                    y2="100%"
                    stroke="rgba(0,0,0,0.8)"
                    strokeWidth="2"
                    strokeDasharray="6 8"
                  />
                  <line
                    x1={`${(draft.x + draft.w) * 100}%`}
                    y1="0%"
                    x2={`${(draft.x + draft.w) * 100}%`}
                    y2="100%"
                    stroke="rgba(0,0,0,0.7)"
                    strokeWidth="2"
                    strokeDasharray="6 8"
                  />
                </svg>
              ) : null}
              {displayBoxes.map((b, idx) => (
                <div
                  key={idx}
                  className={`pointer-events-none absolute border-2 ${
                    draft ? "border-pitch-400 bg-pitch-500/15" : "border-pitch-500 bg-pitch-500/10"
                  }`}
                  style={{
                    left: `${b.x * 100}%`,
                    top: `${b.y * 100}%`,
                    width: `${b.w * 100}%`,
                    height: `${b.h * 100}%`,
                  }}
                />
              ))}
            </div>
          </div>
        ) : (
          <div className="flex h-full items-center justify-center px-4 text-center text-xs text-mist-500">
            {videos.length === 0
              ? "No clips yet. Save from Watch, or drop mp4s in dataset/football/videos/"
              : "Pick a clip"}
          </div>
        )}
      </div>

      {/* Actions — one compact row (Skip / No ball / redraw also fix labeled frames) */}
      <div className="flex h-8 shrink-0 items-center gap-1 border-t border-ink-700 bg-ink-950 px-1.5">
        <span
          className={`w-14 shrink-0 text-[11px] font-medium ${
            frameStatus === "ball"
              ? "text-pitch-400"
              : frameStatus === "negative"
                ? "text-coral-bad"
                : frameStatus === "skip"
                  ? "text-mist-500"
                  : "text-amber-warn"
          }`}
          title={frameStatus ? "This frame is labeled — change it with the buttons or redraw" : "Not labeled yet"}
        >
          {statusWord(frameStatus)}
        </span>
        <button
          type="button"
          className="btn-ghost min-h-7 px-1.5 text-xs"
          disabled={!videoId || busy}
          onClick={() => {
            const nxt = stepKept(frameI, -1);
            if (nxt != null) goFrame(nxt);
          }}
        >
          ←
        </button>
        <button
          type="button"
          className="btn-ghost min-h-7 px-1.5 text-xs"
          disabled={!videoId || busy}
          onClick={() => {
            const nxt = stepKept(frameI, 1);
            if (nxt != null) goFrame(nxt);
          }}
        >
          →
        </button>
        <button
          type="button"
          className="btn-secondary min-h-7 px-2 text-[11px]"
          disabled={!videoId || busy}
          onClick={() => void apply("skip")}
          title={frameStatus ? "Change this frame to Skip (Space)" : "Skip (Space)"}
        >
          {frameStatus && frameStatus !== "skip" ? "→ Skip" : "Skip"}
        </button>
        <button
          type="button"
          className="btn-danger min-h-7 px-2 text-[11px]"
          disabled={!videoId || busy}
          onClick={() => void apply("negative")}
          title={frameStatus ? "Change this frame to No ball (N)" : "No ball (N)"}
        >
          {frameStatus && frameStatus !== "negative" ? "→ No ball" : "No ball"}
        </button>
        <button
          type="button"
          className="btn-primary min-h-7 px-2 text-[11px]"
          disabled={!videoId || busy || !(draft && draft.w >= 0.008 && draft.h >= 0.008)}
          onClick={() => draft && void apply("ball", draft)}
          title={frameStatus ? "Replace label with this ball box (Enter)" : "Release box or Enter"}
        >
          {frameStatus && frameStatus !== "ball" ? "→ Ball" : "Ball"}
        </button>
        {frameStatus ? (
          <button
            type="button"
            className="btn-ghost min-h-7 px-2 text-[11px] text-mist-400"
            disabled={!videoId || busy}
            onClick={() => void apply("clear", null, false)}
            title="Clear label (Delete) — frame becomes todo again"
          >
            Clear
          </button>
        ) : null}
        {labelCounts.todo > 0 ? (
          <button
            type="button"
            className="btn-ghost ml-auto min-h-7 px-2 text-[11px]"
            disabled={!videoId || busy}
            onClick={() => void jumpTodo(videoId, frameI)}
            title="Tab — next unlabeled frame"
          >
            Next todo
          </button>
        ) : null}
        <button
          type="button"
          className={`min-h-7 px-2 text-[11px] ${
            clipFullyLabeled ? "btn-primary" : "btn-ghost"
          } ${labelCounts.todo > 0 ? "" : "ml-auto"}`}
          disabled={!videoId || busy || videos.length < 2}
          onClick={() => goNextClip()}
          title={
            clipFullyLabeled
              ? "Tab — go to the next clip"
              : "Done with the frames you want on this clip? Jump to the next one"
          }
        >
          Next clip
        </button>
      </div>

      {/* Timeline */}
      <div className="shrink-0 border-t border-ink-700 bg-ink-950 px-2 py-1.5">
        <div className="mb-1 flex items-center justify-between gap-2 text-[10px] text-mist-500">
          <span className="tabular-nums">
            <span className="text-pitch-400">{labelCounts.ball}</span>B
            <span className="mx-1 text-mist-700">·</span>
            <span className="text-coral-bad">{labelCounts.negative}</span>N
            <span className="mx-1 text-mist-700">·</span>
            <span className="text-mist-400">{labelCounts.skip}</span>S
            <span className="mx-1 text-mist-700">·</span>
            <span className="text-amber-warn">{labelCounts.todo}</span> left
            <span className="ml-1 text-mist-600">({donePct}%)</span>
          </span>
            <span className="text-mist-600">Fix anytime · Del clear</span>
        </div>
        <canvas
          ref={timelineRef}
          className="block w-full cursor-pointer border border-ink-700 bg-ink-800"
          style={{ height: 18 }}
          onClick={onTimelineClick}
        />
        <div ref={stripRef} className="mt-1 flex gap-0.5 overflow-x-auto" style={{ scrollbarWidth: "thin" }}>
          {nearbyFrames.map((i) => {
            const st = labelMap[i] || "";
            const active = i === frameI;
            const letterFg =
              st === "ball" ? "text-ink-950" : st === "negative" || st === "skip" ? "text-white" : "text-mist-500";
            return (
              <button
                key={i}
                type="button"
                data-frame={i}
                title={`Frame ${i + 1} · ${statusWord(st)}`}
                onClick={() => goFrame(i)}
                className={`flex h-8 w-7 shrink-0 flex-col items-center justify-center border text-[9px] tabular-nums ${statusColor(st)} ${
                  active ? "border-steel-400 ring-1 ring-steel-400" : "border-ink-700"
                }`}
              >
                <span className={`font-bold leading-none ${letterFg}`}>{statusLetter(st)}</span>
                <span className={`leading-none opacity-80 ${letterFg}`}>{i + 1}</span>
              </button>
            );
          })}
        </div>
        <input
          type="range"
          className="mt-1 h-1 w-full cursor-pointer accent-steel-500"
          min={0}
          max={Math.max(0, navFrames.length - 1)}
          value={navPos}
          disabled={navFrames.length <= 0}
          onChange={(e) => {
            const i = navFrames[Number(e.target.value)];
            if (i != null) goFrame(i);
          }}
        />
      </div>
    </div>
  );
}
