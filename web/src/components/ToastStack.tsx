import type { Toast } from "../types";

export function ToastStack({
  toasts,
  onDismiss,
  onViewLog,
}: {
  toasts: Toast[];
  onDismiss: (id: string) => void;
  onViewLog: () => void;
}) {
  return (
    <div className="pointer-events-none fixed right-4 top-4 z-50 flex w-[min(380px,calc(100vw-2rem))] flex-col gap-2">
      {toasts.map((t) => {
        const border =
          t.kind === "error"
            ? "border-coral-bad/50"
            : t.kind === "warn"
              ? "border-amber-warn/50"
              : t.kind === "success"
                ? "border-pitch-500/50"
                : "border-steel-500/40";
        return (
          <div
            key={t.id}
            className={`pointer-events-auto panel border ${border} animate-[fadeIn_0.2s_ease] p-3`}
          >
            <div className="flex items-start justify-between gap-3">
              <div>
                <div className="font-display text-sm font-semibold">{t.title}</div>
                {t.detail ? <p className="mt-1 text-xs text-mist-300">{t.detail}</p> : null}
                {t.hint ? <p className="mt-1 text-xs text-mist-500">{t.hint}</p> : null}
              </div>
              <button className="btn-ghost min-h-8 px-2 text-xs" onClick={() => onDismiss(t.id)}>
                ✕
              </button>
            </div>
            <div className="mt-2 flex gap-2">
              {t.kind === "error" ? (
                <button className="btn-ghost min-h-8 px-2 text-xs" onClick={onViewLog}>
                  View log
                </button>
              ) : null}
              {t.actionLabel && t.onAction ? (
                <button className="btn-secondary min-h-8 px-2 text-xs" onClick={t.onAction}>
                  {t.actionLabel}
                </button>
              ) : null}
            </div>
          </div>
        );
      })}
    </div>
  );
}
