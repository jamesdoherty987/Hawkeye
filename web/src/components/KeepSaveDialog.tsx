import { useEffect, useState } from "react";
import { ApiError, addPlace, getCategories, type CategoryOutcome } from "../api/client";
import { callTitle, normalizeCall } from "../callLabels";

export type KeepSaveFields = {
  name: string;
  label: string;
  place: string;
  verdict: "correct" | "incorrect" | "unsure";
  call_correct: boolean | null;
  note: string;
};

const FALLBACK_OUTCOMES: CategoryOutcome[] = [
  { id: "goal", title: "Point" },
  { id: "wide", title: "Wide" },
  { id: "post", title: "Off the post" },
  { id: "no_cross", title: "Still in play" },
  { id: "no_ball", title: "No ball" },
];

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
  const [place, setPlace] = useState("");
  const [places, setPlaces] = useState<string[]>(["indoors", "outdoors"]);
  const [outcomes, setOutcomes] = useState<CategoryOutcome[]>(FALLBACK_OUTCOMES);
  const [label, setLabel] = useState(auto || "goal");
  const [verdict, setVerdict] = useState<"correct" | "incorrect" | "unsure">("unsure");
  const [note, setNote] = useState("");
  const [newPlace, setNewPlace] = useState("");
  const [addingPlace, setAddingPlace] = useState(false);

  useEffect(() => {
    if (!open) return;
    setName("");
    setLabel(auto || "goal");
    setVerdict("unsure");
    setNote("");
    setNewPlace("");
    setAddingPlace(false);
    try {
      const last = localStorage.getItem("wreneye_last_place") || "";
      setPlace(last);
    } catch {
      setPlace("");
    }
    void getCategories()
      .then((c) => {
        if (c.places?.length) setPlaces(c.places);
        if (c.outcomes?.length) setOutcomes(c.outcomes);
      })
      .catch(() => undefined);
  }, [open, auto]);

  if (!open) return null;

  function submit() {
    const v = verdict;
    onSave({
      name: name.trim(),
      label,
      place,
      verdict: v,
      call_correct: v === "correct" ? true : v === "incorrect" ? false : null,
      note: note.trim(),
    });
    if (place) {
      try {
        localStorage.setItem("wreneye_last_place", place);
      } catch {
        /* ignore */
      }
    }
  }

  async function createPlace() {
    const raw = newPlace.trim();
    if (!raw) return;
    try {
      const res = await addPlace(raw);
      const slug = res.data?.place || raw.toLowerCase().replace(/\s+/g, "_");
      const nextPlaces = res.data?.places || [...places, slug];
      setPlaces(nextPlaces);
      setPlace(slug);
      setNewPlace("");
      setAddingPlace(false);
    } catch (e) {
      if (e instanceof ApiError) {
        // fall back locally
        const slug = raw.toLowerCase().replace(/[^a-z0-9]+/g, "_").replace(/^_|_$/g, "");
        if (slug && !places.includes(slug)) setPlaces([...places, slug].sort());
        setPlace(slug);
        setAddingPlace(false);
      }
    }
  }

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4">
      <div
        className="panel w-full max-w-lg shadow-2xl"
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
            {" · "}
            File under place → what happened → correct/wrong
          </p>
        </div>

        <div className="max-h-[70vh] space-y-4 overflow-y-auto px-4 py-4">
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
            <div className="label">Place</div>
            <div className="flex flex-wrap gap-1.5">
              {places.map((p) => (
                <button
                  key={p}
                  type="button"
                  className={place === p ? "btn-primary min-h-8 text-xs" : "btn-secondary min-h-8 text-xs"}
                  onClick={() => setPlace(p)}
                >
                  {p.replace(/_/g, " ")}
                </button>
              ))}
              {!addingPlace ? (
                <button
                  type="button"
                  className="btn-ghost min-h-8 text-xs"
                  onClick={() => setAddingPlace(true)}
                >
                  + New place
                </button>
              ) : (
                <div className="flex w-full items-center gap-2">
                  <input
                    className="field min-h-8 flex-1"
                    placeholder="e.g. sports hall"
                    value={newPlace}
                    onChange={(e) => setNewPlace(e.target.value)}
                    onKeyDown={(e) => {
                      if (e.key === "Enter") void createPlace();
                      if (e.key === "Escape") setAddingPlace(false);
                    }}
                  />
                  <button type="button" className="btn-primary min-h-8 text-xs" onClick={() => void createPlace()}>
                    Add
                  </button>
                </div>
              )}
            </div>
          </div>

          <div>
            <div className="label">What happened?</div>
            <div className="flex flex-wrap gap-1.5">
              {outcomes.map((o) => (
                <button
                  key={o.id}
                  type="button"
                  className={label === o.id ? "btn-primary min-h-8 text-xs" : "btn-secondary min-h-8 text-xs"}
                  onClick={() => {
                    setLabel(o.id);
                    if (o.id === "no_ball") {
                      setVerdict("unsure");
                      return;
                    }
                    if (auto && o.id === auto) setVerdict("correct");
                    else if (auto) setVerdict("incorrect");
                  }}
                >
                  {o.title}
                </button>
              ))}
            </div>
            {label === "no_ball" ? (
              <p className="mt-1.5 text-[11px] text-mist-500">
                Use for birds, people, motion with no ball — later mark frames as negatives in Train.
              </p>
            ) : null}
          </div>

          <div>
            <div className="label">Was the auto call right?</div>
            <div className="seg w-full">
              {(
                [
                  ["correct", "Correct"],
                  ["incorrect", "Wrong"],
                  ["unsure", "Unsure"],
                ] as const
              ).map(([id, title]) => (
                <button
                  key={id}
                  type="button"
                  className={`flex-1 ${verdict === id ? "seg-item-on" : "seg-item"}`}
                  onClick={() => {
                    setVerdict(id);
                    if (id === "correct" && auto) setLabel(auto);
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
              className="field min-h-[3.5rem] resize-y"
              placeholder="Optional…"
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
