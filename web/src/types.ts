export type TabId = "live" | "setup" | "label" | "train" | "calibrate" | "settings";

export type AppErrorBody = {
  code: string;
  title: string;
  detail: string;
  hint: string;
  log_id: string;
};

export type AlignStep = {
  index: number;
  side: string;
  point: string;
  title: string;
  detail: string;
  done: boolean;
  post: string;
};

export type CallState = {
  banner: string;
  detail: string;
  call: string;
  frame_i: number;
  frame_n: number;
  playing: boolean;
  speed: number;
  metrics: string;
  kept_path: string | null;
  discarded: boolean;
  can_keep: boolean;
  note: string;
  confidence?: number;
  confidence_note?: string;
};

export type SessionState = {
  mode: "local" | "pi" | "demo" | string;
  demo: string | null;
  phase: string;
  source_ready: boolean;
  source_message: string;
  switching: boolean;
  aligned: boolean;
  fps: number;
  ae_on: boolean;
  detect_armed: boolean;
  orient: string;
  orient_left: string;
  orient_right: string;
  align_step: AlignStep | null;
  align_counts: Record<string, number>;
  call: CallState;
  board_detect: boolean;
  has_frames: boolean;
};

export type LogEntry = {
  id: string;
  t: number;
  level: "info" | "action" | "warn" | "error" | string;
  message: string;
  hint?: string;
  code?: string;
  detail?: string;
};

export type DemoItem = {
  name: string;
  label: string;
  call: string;
  path: string;
};

export type EventItem = {
  id: string;
  kind: "event" | "saved";
  title?: string;
  call: string;
  banner: string;
  note?: string;
  n_frames?: number;
  message?: string;
  has_video: boolean;
  has_still?: boolean;
  label?: {
    label: string;
    note?: string;
    auto_call?: string;
    call_correct?: boolean | null;
    title?: string;
  } | null;
  call_correct?: boolean | null;
  place?: string;
  outcome?: string;
  verdict?: string;
  folder?: "unlabeled" | "goal" | "wide" | "post" | "no_cross" | "no_ball" | "other" | "discard" | string;
  path?: string;
  mtime: number;
};

export type Toast = {
  id: string;
  kind: "success" | "warn" | "error" | "info";
  title: string;
  detail?: string;
  hint?: string;
  actionLabel?: string;
  onAction?: () => void;
};
