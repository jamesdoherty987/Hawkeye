import { useMemo, useState } from "react";
import type { LogEntry } from "../types";

export function ActivityLog({
  open,
  logs,
  onClose,
  onClear,
}: {
  open: boolean;
  logs: LogEntry[];
  onClose: () => void;
  onClear: () => void;
}) {
  const [filter, setFilter] = useState<"all" | "error" | "action" | "warn">("all");
  const shown = useMemo(() => {
    if (filter === "all") return logs;
    return logs.filter((l) => l.level === filter);
  }, [logs, filter]);

  if (!open) return null;

  return (
    <aside className="fixed bottom-0 left-0 right-0 z-40 max-h-[42vh] border-t border-ink-700 bg-ink-950/95 backdrop-blur">
      <div className="mx-auto flex max-w-[1600px] items-center justify-between gap-3 px-4 py-2">
        <div className="font-display text-sm font-semibold tracking-wide">Activity</div>
        <div className="flex items-center gap-2">
          {(["all", "action", "warn", "error"] as const).map((f) => (
            <button
              key={f}
              className={`chip capitalize ${filter === f ? "border-steel-500 text-steel-400" : ""}`}
              onClick={() => setFilter(f)}
            >
              {f}
            </button>
          ))}
          <button
            className="btn-ghost min-h-8 text-xs"
            onClick={() => {
              const text = shown
                .map((l) => `${new Date(l.t * 1000).toISOString()} [${l.level}] ${l.message}`)
                .join("\n");
              void navigator.clipboard.writeText(text);
            }}
          >
            Copy
          </button>
          <button className="btn-ghost min-h-8 text-xs" onClick={onClear}>
            Clear
          </button>
          <button className="btn-ghost min-h-8 text-xs" onClick={onClose}>
            Close
          </button>
        </div>
      </div>
      <div className="mx-auto max-h-[32vh] max-w-[1600px] overflow-auto px-4 pb-3 font-mono text-xs">
        {shown.length === 0 ? (
          <div className="py-6 text-mist-500">No log lines yet.</div>
        ) : (
          [...shown].reverse().map((l) => (
            <div key={l.id} className="border-b border-ink-800 py-1.5">
              <span className="text-mist-500">{new Date(l.t * 1000).toLocaleTimeString()}</span>{" "}
              <span
                className={
                  l.level === "error"
                    ? "text-coral-bad"
                    : l.level === "warn"
                      ? "text-amber-warn"
                      : l.level === "action"
                        ? "text-steel-400"
                        : "text-mist-300"
                }
              >
                [{l.level}]
              </span>{" "}
              <span>{l.message}</span>
              {l.hint ? <div className="pl-4 text-mist-500">{l.hint}</div> : null}
            </div>
          ))
        )}
      </div>
    </aside>
  );
}
