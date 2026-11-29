"""DriveSight app - analysis history.

Every finished video analysis is kept on this machine so it can be reopened later:

    data/app/analyses/{id}.json        the full result (per-frame risk, boxes, track ids)
    data/app/analyses/{id}.meta.json   a small summary used by the history list and the dashboard
    data/app/analyses/{id}.jpg         one frame of the video (the moment of highest risk), 960 px wide

The uploaded video itself is never kept. `data/` is git-ignored, so nothing here reaches the repository.
Set DRIVESIGHT_HISTORY_DIR to store the history somewhere else (the tests do).

The summary is derived from the model output only; nothing in it is estimated or invented:
  - smoothed risk   = 1 s centred rolling mean of the per-frame score (5 samples at 5 Hz)
  - level           = "high" if the smoothed peak reaches the alarm threshold, "elevated" from 60 % of it, else "low"
  - events          = runs of samples at or above the threshold (gaps of up to 0.4 s are bridged)
  - road users      = per class, number of distinct ByteTrack ids (when tracking ran) and the largest number
                      visible in one frame, counted at the app thresholds (VRU 0.15, others 0.25)
"""
from __future__ import annotations

import json
import os
import re
import secrets
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VRU_CLASSES = ("pedestrian", "rider", "motorcycle", "bicycle")
CONF_VRU, CONF_OTHER = 0.15, 0.25
ELEVATED_FRACTION = 0.6
EVENT_GAP_SEC = 0.4
_ID = re.compile(r"^[0-9]{8}-[0-9]{6}-[0-9a-f]{6}$")


def history_dir() -> Path:
    d = Path(os.environ.get("DRIVESIGHT_HISTORY_DIR") or ROOT / "data" / "app" / "analyses")
    d.mkdir(parents=True, exist_ok=True)
    return d


def _check(aid: str) -> str:
    if not _ID.match(aid or ""):
        raise KeyError(aid)
    return aid


# ------------------------------------------------------------------------------------------- summary
def smooth(values: list[float], window: int = 5) -> list[float]:
    half, n, out = window // 2, len(values), []
    for i in range(n):
        seg = values[max(0, i - half):min(n, i + half + 1)]
        out.append(sum(seg) / len(seg))
    return out


def level_of(peak_smoothed: float, threshold: float) -> str:
    if peak_smoothed >= threshold:
        return "high"
    if peak_smoothed >= ELEVATED_FRACTION * threshold:
        return "elevated"
    return "low"


def find_events(frames: list[dict], threshold: float, step: float) -> list[dict]:
    """Runs of samples with risk >= threshold; two runs closer than EVENT_GAP_SEC are one event."""
    events, cur = [], None
    for f in frames:
        if f["risk"] < threshold:
            continue
        if cur is not None and f["t"] - cur["end"] <= EVENT_GAP_SEC + step + 1e-6:
            cur["end"] = f["t"]
        else:
            cur = {"start": f["t"], "end": f["t"], "peak": f["risk"], "peak_t": f["t"], "reasons": {}}
            events.append(cur)
        if f["risk"] > cur["peak"]:
            cur["peak"], cur["peak_t"] = f["risk"], f["t"]
        for r in f.get("reasons", []):
            cur["reasons"][r] = cur["reasons"].get(r, 0) + 1
    for e in events:
        e["reasons"] = [r for r, _ in sorted(e["reasons"].items(), key=lambda kv: -kv[1])]
        e["duration"] = round(e["end"] - e["start"] + step, 3)
    return events


def _counted(det: dict) -> bool:
    return det["conf"] >= (CONF_VRU if det["name"] in VRU_CLASSES else CONF_OTHER)


def road_users(frames: list[dict]) -> list[dict]:
    """Per class: detections, largest number in one frame, and distinct track ids (None without tracking)."""
    stats: dict[str, dict] = {}
    track_votes: dict[int, dict[str, int]] = {}
    for f in frames:
        per_frame: dict[str, int] = {}
        for d in f["dets"]:
            if not _counted(d):
                continue
            per_frame[d["name"]] = per_frame.get(d["name"], 0) + 1
            if "id" in d:
                v = track_votes.setdefault(d["id"], {})
                v[d["name"]] = v.get(d["name"], 0) + 1
        for name, n in per_frame.items():
            s = stats.setdefault(name, {"name": name, "detections": 0, "peak": 0, "tracks": None})
            s["detections"] += n
            s["peak"] = max(s["peak"], n)
    if track_votes:
        for s in stats.values():
            s["tracks"] = 0
        for votes in track_votes.values():                       # a track counts for its majority class
            name = max(votes.items(), key=lambda kv: kv[1])[0]
            if name in stats:
                stats[name]["tracks"] += 1
    out = sorted(stats.values(), key=lambda s: -s["detections"])
    for s in out:
        s["vru"] = s["name"] in VRU_CLASSES
    return out


def _downsample(values: list[float], n: int) -> list[float]:
    """At most n points, each the maximum of its bucket (so short peaks stay visible in the small charts)."""
    if len(values) <= n:
        return [round(v, 3) for v in values]
    out = []
    for i in range(n):
        a, b = i * len(values) // n, max((i + 1) * len(values) // n, i * len(values) // n + 1)
        out.append(round(max(values[a:b]), 3))
    return out


def summarise(result: dict) -> dict:
    frames = result.get("frames", [])
    thr = float(result.get("threshold", 0.5))
    step = 1.0 / float(result.get("sample_fps", 5.0))
    risks = [f["risk"] for f in frames]
    sm = smooth(risks)
    peak_i = max(range(len(risks)), key=risks.__getitem__) if risks else 0
    events = find_events(frames, thr, step)
    return {
        "n_frames": len(frames),
        "peak_risk": round(max(risks), 4) if risks else 0.0,
        "peak_t": frames[peak_i]["t"] if frames else 0.0,
        "mean_risk": round(sum(risks) / len(risks), 4) if risks else 0.0,
        "peak_smoothed": round(max(sm), 4) if sm else 0.0,
        "level": level_of(max(sm) if sm else 0.0, thr),
        "alert_frac": round(sum(r >= thr for r in risks) / len(risks), 4) if risks else 0.0,
        "n_events": len(events),
        "events": [{k: e[k] for k in ("start", "end", "duration", "peak", "peak_t", "reasons")} for e in events],
        "frames_with_vru": sum(1 for f in frames if f.get("n_vru", 0) > 0),
        "spark": _downsample(risks, 48),
        "road_users": road_users(frames),
    }


# ------------------------------------------------------------------------------------------- storage
def new_id() -> str:
    return time.strftime("%Y%m%d-%H%M%S") + "-" + secrets.token_hex(3)


def save(result: dict, *, filename: str, size_bytes: int, thumbnail: bytes | None = None) -> dict:
    """Store a finished analysis; returns its meta (which is also put into result['meta'])."""
    aid = new_id()
    d = history_dir()
    summary = summarise(result)
    meta = {
        "id": aid,
        "name": Path(filename or "video").name[:160],
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "status": "completed",
        "size_bytes": int(size_bytes),
        "duration": result.get("duration"), "width": result.get("width"), "height": result.get("height"),
        "model": result.get("model"), "method": result.get("method"), "method_label": result.get("label"),
        # identity of the scorer that produced this analysis (file, SHA-256, algorithm), and whether it was a fallback
        "risk_model": result.get("risk_model"), "fallback": result.get("fallback"),
        "detector_enforced": result.get("detector_enforced", False),
        "threshold": result.get("threshold"), "sample_fps": result.get("sample_fps"),
        "speed_kmh": result.get("speed_kmh") if result.get("uses_speed") else None,
        "ms": result.get("ms"),
        "tracking": result.get("tracking"),
        "has_thumbnail": bool(thumbnail),
        # the thumbnail is the frame of highest risk: keep its boxes so the app can draw them on the picture
        "thumb_t": summary["peak_t"],
        "thumb_dets": next(([d for d in f["dets"] if _counted(d)] for f in result.get("frames", [])
                            if f["t"] == summary["peak_t"]), []),
        "summary": summary,
    }
    result["meta"] = meta
    if thumbnail:
        (d / f"{aid}.jpg").write_bytes(thumbnail)
    (d / f"{aid}.json").write_text(json.dumps(result, separators=(",", ":")), encoding="utf-8")
    (d / f"{aid}.meta.json").write_text(json.dumps(meta, separators=(",", ":")), encoding="utf-8")
    return meta


def list_all() -> list[dict]:
    out = []
    for p in history_dir().glob("*.meta.json"):
        try:
            out.append(json.loads(p.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            continue
    out.sort(key=lambda m: m.get("created_at", ""), reverse=True)
    return out


def load(aid: str) -> dict:
    p = history_dir() / f"{_check(aid)}.json"
    if not p.exists():
        raise KeyError(aid)
    return json.loads(p.read_text(encoding="utf-8"))


def thumbnail_path(aid: str) -> Path | None:
    p = history_dir() / f"{_check(aid)}.jpg"
    return p if p.exists() else None


def delete(aid: str) -> None:
    _check(aid)
    d, found = history_dir(), False
    for suffix in (".json", ".meta.json", ".jpg"):
        p = d / f"{aid}{suffix}"
        if p.exists():
            p.unlink()
            found = True
    if not found:
        raise KeyError(aid)
