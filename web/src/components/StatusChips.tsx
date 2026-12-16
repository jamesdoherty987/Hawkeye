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
    return <span className="text-[11px] text-amber-warn">Connecting…</span>;
  }

  let modeLabel = "Ready";
  let modeClass = "text-mist-500";
  if (deciding) {
    modeLabel = "Calling";
    modeClass = "text-amber-warn";
  } else if (replay) {
    modeLabel = "Replay";
    modeClass = "text-steel-400";
  } else if (aligning) {
    modeLabel = "Marking posts";
    modeClass = "text-amber-warn";
  } else if (armed) {
    modeLabel = "Watching";
    modeClass = "text-pitch-400";
  }

  return (
    <span className="flex items-center gap-2 text-[11px] tabular-nums">
      <span className={`font-medium ${modeClass}`}>{modeLabel}</span>
      <span className="text-mist-500">{fps > 0 ? `${fps.toFixed(0)} fps` : "—"}</span>
      {!state?.aligned ? <span className="text-amber-warn">Setup needed</span> : null}
    </span>
  );
}
