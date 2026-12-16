import type { SessionState } from "../types";

export function StatusChips({
  state,
  wsStatus,
}: {
  state: SessionState | null;
  wsStatus: string;
}) {
  const fps = state?.fps ?? 0;
  const linkOk = wsStatus === "open";
  const armed = !!state?.detect_armed;
  const aligning = state?.phase === "align";
  const deciding = state?.phase === "deciding";
  const replay = state?.phase === "replay";

  if (!linkOk) {
    return (
      <span className="font-mono text-[11px] uppercase tracking-wide text-amber-warn">
        {wsStatus}
      </span>
    );
  }

  let modeLabel = "IDLE";
  let modeClass = "text-mist-500";
  if (deciding) {
    modeLabel = "DECIDING";
    modeClass = "text-amber-warn";
  } else if (replay) {
    modeLabel = "REPLAY";
    modeClass = "text-steel-400";
  } else if (aligning) {
    modeLabel = "ALIGN";
    modeClass = "text-amber-warn";
  } else if (armed) {
    modeLabel = "ARMED";
    modeClass = "text-pitch-400";
  }

  return (
    <span className="flex items-center gap-2 font-mono text-[11px] tabular-nums tracking-wide">
      <span className={`font-semibold ${modeClass}`}>{modeLabel}</span>
      <span className="text-mist-500">{fps > 0 ? `${fps.toFixed(0)} fps` : "—"}</span>
      {!state?.aligned ? <span className="text-amber-warn">no plane</span> : null}
    </span>
  );
}
