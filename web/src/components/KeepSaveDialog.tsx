import { useEffect, useState } from "react";
import { LABEL_BUTTONS, callTitle, normalizeCall } from "../callLabels";

export type KeepSaveFields = {
  name: string;
  label: string;
  call_correct: boolean | null;
  note: string;
};

export function KeepSaveDialog({
  open,
  autoCall,
  busy,
  onCancel,
  onSave,
}: {
  open: boolean;
  autoCall: string;
  busy?: boolean;
  onCancel: () => void;
  onSave: (fields: KeepSaveFields) => void;
}) {
  const auto = normalizeCall(autoCall);
  const [name, setName] = useState("");
  const [label, setLabel] = useState(auto || "goal");
  const [correct, setCorrect] = useState<"yes" | "no" | "unsure">("unsure");
  const [note, setNote] = useState("");

  useEffect(() => {
    if (!open) return;
    setName("");
    setLabel(auto || "goal");
    setCorrect("unsure");
    setNote("");
  }, [open, auto]);

  if (!open) return null;

  function submit() {
    onSave({
      name: name.trim(),
      label,
      call_correct: correct === "yes" ? true : correct === "no" ? false : null,
      note: note.trim(),
    });
  }

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4">
      <div
        className="panel w-full max-w-md shadow-2xl"
        role="dialog"
        aria-modal="true"
        aria-labelledby="keep-save-title"
      >
        <div className="border-b border-ink-700 px-4 py-3">
          <h2 id="keep-save-title" className="font-display text-base font-semibold">
            Save clip
          </h2>
          <p className="mt-0.5 text-xs text-mist-500">
            Auto call: <span className="text-mist-200">{callTitle(autoCall) || "—"}</span>
          </p>
        </div>

        <div className="space-y-4 px-4 py-4">
          <div>
            <label className="label" htmlFor="keep-name">
              Name
            </label>
            <input
              id="keep-name"
              className="field"
              autoFocus
              placeholder="e.g. near-post flick"
              value={name}
              onChange={(e) => setName(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter") submit();
                if (e.key === "Escape") onCancel();
              }}
            />
          </div>

          <div>
            <div className="label">What was it?</div>
            <div className="flex flex-wrap gap-1.5">
              {LABEL_BUTTONS.map((l) => (
                <button
                  key={l.id}
                  type="button"
                  className={label === l.id ? "btn-primary min-h-8 text-xs" : "btn-secondary min-h-8 text-xs"}
                  onClick={() => {
                    setLabel(l.id);
                    if (auto && l.id === auto) setCorrect("yes");
                    else if (auto) setCorrect("no");
                  }}
                >
                  {l.title}
                </button>
              ))}
            </div>
          </div>

          <div>
            <div className="label">Was the auto call correct?</div>
            <div className="seg w-full">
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
                  className={`flex-1 ${correct === id ? "seg-item-on" : "seg-item"}`}
                  onClick={() => {
                    setCorrect(id);
                    if (id === "yes" && auto) setLabel(auto);
                  }}
                >
                  {title}
                </button>
              ))}
            </div>
          </div>

          <div>
            <label className="label" htmlFor="keep-note">
              Note
            </label>
            <textarea
              id="keep-note"
              className="field min-h-[4.5rem] resize-y"
              placeholder="Optional context…"
              value={note}
              onChange={(e) => setNote(e.target.value)}
            />
          </div>
        </div>

        <div className="flex justify-end gap-2 border-t border-ink-700 px-4 py-3">
          <button type="button" className="btn-ghost min-h-8 text-xs" disabled={busy} onClick={onCancel}>
            Cancel
          </button>
          <button
            type="button"
            className="btn-primary min-h-8 px-4 text-xs"
            disabled={busy}
            onClick={submit}
          >
            {busy ? "Saving…" : "Save"}
          </button>
        </div>
      </div>
    </div>
  );
}
