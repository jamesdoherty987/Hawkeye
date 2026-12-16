import type { AppErrorBody, DemoItem, EventItem, LogEntry, SessionState } from "../types";

export class ApiError extends Error {
  body: AppErrorBody;
  constructor(body: AppErrorBody) {
    super(body.title);
    this.body = body;
  }
}

async function parse<T>(res: Response): Promise<T> {
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new ApiError({
      code: data.code || "HTTP_ERROR",
      title: data.title || res.statusText || "Request failed",
      detail: data.detail || "",
      hint: data.hint || "See Activity log",
      log_id: data.log_id || "",
    });
  }
  return data as T;
}

export async function getState(): Promise<SessionState> {
  return parse(await fetch("/api/state"));
}

export async function getDemos(): Promise<DemoItem[]> {
  const data = await parse<{ demos: DemoItem[] }>(await fetch("/api/demos"));
  return data.demos;
}

export async function setSource(mode: string, demo?: string | null) {
  return parse(
    await fetch("/api/source", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ mode, demo: demo || null }),
    }),
  );
}

export async function postAction(name: string, payload: Record<string, unknown> = {}) {
  return parse(
    await fetch("/api/action", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name, payload }),
    }),
  );
}

export async function getLogs(level = "all"): Promise<LogEntry[]> {
  const data = await parse<{ logs: LogEntry[] }>(
    await fetch(`/api/logs?level=${encodeURIComponent(level)}`),
  );
  return data.logs;
}

export async function clearLogs() {
  return parse(await fetch("/api/logs/clear", { method: "POST" }));
}

export async function getSettings() {
  return parse<{
    settings: Record<string, unknown>;
    editable: string[];
    session_active: boolean;
  }>(await fetch("/api/settings"));
}

export async function putSettings(updates: Record<string, unknown>) {
  return parse(
    await fetch("/api/settings", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ updates }),
    }),
  );
}

export async function getEvents(): Promise<{ events: EventItem[]; progress: { labeled: number; total_entries: number } }> {
  return parse(await fetch("/api/events"));
}

export async function getSaved(): Promise<{ saved: EventItem[]; progress: { labeled: number; total_entries: number } }> {
  return parse(await fetch("/api/saved"));
}

export async function putLabel(
  kind: "event" | "saved",
  id: string,
  label: string,
  note = "",
  auto_call = "",
  extras?: { call_correct?: boolean | null; title?: string },
) {
  const path = kind === "saved" ? `/api/saved/${id}/label` : `/api/events/${id}/label`;
  return parse(
    await fetch(path, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        label,
        note,
        source: kind,
        auto_call,
        call_correct: extras?.call_correct ?? null,
        title: extras?.title ?? "",
      }),
    }),
  );
}

export async function syncManifest(ids?: string[]) {
  return parse(
    await fetch("/api/labels/sync-manifest", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ids: ids ?? null }),
    }),
  );
}

export async function patchSavedNote(id: string, note: string) {
  return parse(
    await fetch(`/api/saved/${id}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ note }),
    }),
  );
}

export async function getBoardInfo() {
  return parse<{ config: Record<string, unknown>; exists: boolean; path: string | null; min_captures: number }>(
    await fetch("/api/calib/board"),
  );
}

export async function generateBoard() {
  return parse(await fetch("/api/calib/board/generate", { method: "POST" }));
}

export async function lensCapture(side: string) {
  return parse(
    await fetch(`/api/calib/lens/capture?side=${encodeURIComponent(side)}`, { method: "POST" }),
  );
}

export async function lensStatus() {
  return parse<{
    captures: Record<string, number>;
    need: number;
    summary: string;
    path: string | null;
  }>(await fetch("/api/calib/lens/status"));
}

export async function lensSolve(side: string) {
  return parse(
    await fetch(`/api/calib/lens/solve?side=${encodeURIComponent(side)}`, { method: "POST" }),
  );
}

export async function lensReset(side?: string) {
  const q = side ? `?side=${encodeURIComponent(side)}` : "";
  return parse(await fetch(`/api/calib/lens/reset${q}`, { method: "POST" }));
}

export type WsHandlers = {
  onState?: (state: SessionState) => void;
  onFrames?: (leftB64: string, rightB64: string, ts?: number) => void;
  onLog?: (entry: LogEntry) => void;
  onError?: (err: AppErrorBody) => void;
  onStatus?: (status: "connecting" | "open" | "closed" | "reconnecting") => void;
};

export function connectWs(handlers: WsHandlers) {
  let ws: WebSocket | null = null;
  let closed = false;
  let attempt = 0;
  let timer: number | undefined;

  const url = `${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`;

  const connect = () => {
    if (closed) return;
    handlers.onStatus?.(attempt === 0 ? "connecting" : "reconnecting");
    ws = new WebSocket(url);
    ws.onopen = () => {
      attempt = 0;
      handlers.onStatus?.("open");
    };
    ws.onclose = () => {
      handlers.onStatus?.("closed");
      if (closed) return;
      attempt += 1;
      const delay = Math.min(8000, 400 * 2 ** Math.min(attempt, 4));
      timer = window.setTimeout(connect, delay);
    };
    ws.onmessage = (ev) => {
      try {
        const msg = JSON.parse(ev.data);
        if (msg.type === "state" && msg.state) handlers.onState?.(msg.state);
        if (msg.type === "frames") {
          handlers.onFrames?.(msg.left_b64 || "", msg.right_b64 || "", msg.ts);
        }
        if (msg.type === "log") handlers.onLog?.(msg as LogEntry);
        if (msg.type === "logs" && Array.isArray(msg.logs)) {
          for (const e of msg.logs) handlers.onLog?.(e);
        }
        if (msg.type === "error") handlers.onError?.(msg as AppErrorBody);
      } catch {
        /* ignore */
      }
    };
  };

  connect();

  return {
    send(obj: unknown) {
      if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify(obj));
    },
    close() {
      closed = true;
      if (timer) window.clearTimeout(timer);
      ws?.close();
    },
  };
}
