"""Ground-truth labels for events / kept runs / demos."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LABELS_PATH = PROJECT_ROOT / "exports" / "stereo" / "labels.json"
MANIFEST_PATH = PROJECT_ROOT / "samples" / "validation" / "manifest.json"

VALID_LABELS = ("goal", "wide", "post", "no_cross", "no_ball", "other", "discard")


def _load() -> dict[str, Any]:
    if not LABELS_PATH.is_file():
        return {"schema": 1, "labels": {}}
    try:
        data = json.loads(LABELS_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"schema": 1, "labels": {}}
    if not isinstance(data.get("labels"), dict):
        data["labels"] = {}
    return data


def _save(data: dict[str, Any]) -> None:
    LABELS_PATH.parent.mkdir(parents=True, exist_ok=True)
    LABELS_PATH.write_text(json.dumps(data, indent=2), encoding="utf-8")


def get_label(item_id: str) -> dict[str, Any] | None:
    return _load()["labels"].get(item_id)


def set_label(
    item_id: str,
    label: str,
    *,
    note: str = "",
    source: str = "event",
    auto_call: str = "",
    call_correct: bool | None = None,
    title: str = "",
) -> dict[str, Any]:
    lab = (label or "").strip().lower().replace(" ", "_").replace("-", "_")
    if lab in ("no_goal", "nocross"):
        lab = "no_cross"
    if lab in ("on_post", "onpost"):
        lab = "post"
    if lab in ("noball", "empty", "negative", "false_trigger"):
        lab = "no_ball"
    if lab in ("point",):
        lab = "goal"
    if lab not in VALID_LABELS:
        raise ValueError(f"label must be one of {', '.join(VALID_LABELS)}")
    data = _load()
    prev = data["labels"].get(item_id) or {}
    entry = {
        "label": lab,
        "note": (note or "").strip() if note is not None else str(prev.get("note") or ""),
        "source": source,
        "auto_call": (auto_call or "").strip().lower() or str(prev.get("auto_call") or ""),
        "call_correct": prev.get("call_correct") if call_correct is None else call_correct,
        "title": (title or "").strip() or str(prev.get("title") or ""),
    }
    data["labels"][item_id] = entry
    _save(data)
    return entry


def all_labels() -> dict[str, Any]:
    return _load()["labels"]


def progress() -> dict[str, int]:
    labels = all_labels()
    labeled = sum(1 for v in labels.values() if v.get("label") and v["label"] != "discard")
    return {"labeled": labeled, "total_entries": len(labels)}


def sync_to_manifest(item_ids: list[str] | None = None) -> dict[str, Any]:
    """
    Merge selected labels into samples/validation/manifest.json.
    Only items that look like demo folders or have left/right paths are added.
    """
    labels = all_labels()
    ids = item_ids if item_ids is not None else list(labels.keys())
    if MANIFEST_PATH.is_file():
        try:
            manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            manifest = {"schema": 1, "shots": []}
    else:
        manifest = {"schema": 1, "shots": []}
    shots = {str(s.get("id")): s for s in manifest.get("shots", []) if s.get("id")}
    added = 0
    for iid in ids:
        entry = labels.get(iid)
        if not entry or entry.get("label") in (None, "discard"):
            continue
        call = str(entry["label"]).upper()
        if call == "NO_CROSS":
            call = "NO_CROSS"
        shot = shots.get(iid) or {"id": iid}
        shot["expected_call"] = call
        if "notes" not in shot and entry.get("note"):
            shot["notes"] = entry["note"]
        shots[iid] = shot
        added += 1
    manifest["shots"] = list(shots.values())
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return {"synced": added, "manifest": str(MANIFEST_PATH)}
