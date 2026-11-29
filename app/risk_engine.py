"""DriveSight demo app - video risk engine.

Phase 5 (the normal path): data/risk/risk_model_vision_v5.joblib, a HistGradientBoostingClassifier on the 28 vision
features. The video goes through the same chain as BDDA - YOLOv8s detection (enforced by the server), ByteTrack with the
frozen Phase 4 setting, Phase 5 object + motion features (src/fusion/live.py) - and is scored by that model.
If the vision model file is missing or rejected (see check_v5_bundle), an explicitly labelled FALLBACK is used:

Turns a driving video into a per-frame risk timeline, reusing the risk stage in src/risk:
  1. sample the video at 5 fps (same rate as the BDDA preprocessing),
  2. run the selected detector on each sampled frame,
  3. build the object + motion features of src/risk/build_features.py (boxes rescaled to 1280x720),
  4. score each frame:
       - learned vision model  data/risk/risk_model_vision.joblib, if train_risk_model.py has produced it
                               (objects + motion only: an arbitrary video has no attention map and no GPS),
       - otherwise the rule baseline of src/risk/rule_baseline.py, with the speed given by the user
         and no attention / GPS terms.
A research demo, not a safety system.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "risk"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import risk_config as RC  # noqa: E402
from build_features import add_temporal, object_features  # noqa: E402
from rule_baseline import rule_score  # noqa: E402

VISION_MODEL = RC.RISK_DATA_DIR / "risk_model_vision.joblib"       # older src/risk model (kept as a fallback only)
V5_MODEL = RC.RISK_DATA_DIR / "risk_model_vision_v5.joblib"     # Phase 5 vision model: 28 object + motion features
V5_DETECTOR = "yolov8s"           # the vision model was trained on YOLOv8s detections tracked by ByteTrack
SAMPLE_FPS = RC.SAMPLING_FPS
RULE_DEFAULT_THRESHOLD = 0.35     # demo setting for the rule score (no labelled data to tune it on); the UI slider overrides it
_vision_cache: dict = {}
_v5_status: dict = {"state": "missing", "reason": None}


def _load(path: Path):
    if not path.exists():
        return None
    mtime = path.stat().st_mtime
    c = _vision_cache.setdefault(str(path), {})
    if c.get("mtime") != mtime:
        import hashlib
        import joblib
        c.update(mtime=mtime, bundle=joblib.load(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    return c["bundle"]


def check_v5_bundle(b) -> str | None:
    """Why this bundle cannot be used as the Phase 5 vision model, or None when it is exactly what the feature chain
    produces: the 28 VISION_FEATURES, in order, a fitted binary classifier with predict_proba, and a stored threshold."""
    from src.fusion.fusion_core import VISION_FEATURES
    if not isinstance(b, dict) or not {"model", "features", "threshold"} <= set(b):
        return "not a DriveSight model bundle (model / features / threshold missing)"
    if list(b["features"]) != list(VISION_FEATURES):
        return f"feature list differs from the {len(VISION_FEATURES)} vision features of src/fusion (names or order)"
    m = b["model"]
    if not hasattr(m, "predict_proba"):
        return "the stored estimator has no predict_proba"
    if getattr(m, "n_features_in_", None) != len(VISION_FEATURES):
        return f"the estimator expects {getattr(m, 'n_features_in_', '?')} inputs, not {len(VISION_FEATURES)}"
    names = getattr(m, "feature_names_in_", None)
    if names is not None and list(names) != list(VISION_FEATURES):
        return "the estimator was fitted on other column names than the bundle declares"
    if [int(c) for c in getattr(m, "classes_", [])] != [0, 1]:
        return "the estimator is not a binary 0/1 classifier"
    if not 0.0 < float(b["threshold"]) < 1.0:
        return "the stored threshold is not between 0 and 1"
    return None


def load_v5_model():
    """Phase 5 vision model bundle, or None when the file is absent or is not a usable vision model
    (the reason is kept for method_info, so the app can say why the rule fallback is in use)."""
    if not V5_MODEL.exists():
        _v5_status.update(state="missing", reason=f"model file not found: data/risk/{V5_MODEL.name}")
        return None
    try:
        b = _load(V5_MODEL)
        problem = check_v5_bundle(b)
    except Exception as e:                        # unreadable / truncated / incompatible pickle
        b, problem = None, f"{type(e).__name__} while reading the file"
    if problem:
        _v5_status.update(state="invalid", reason=f"data/risk/{V5_MODEL.name} was rejected: {problem}")
        return None
    _v5_status.update(state="ok", reason=None)
    return b


def load_vision_model():
    """Return the older learned vision model bundle, or None. Reloaded if the file changes."""
    try:
        return _load(VISION_MODEL)
    except Exception:
        return None


def method_info() -> dict:
    """Which scorer an uploaded video gets, and its identity. `fallback` is True whenever it is not the Phase 5 model."""
    v5 = load_v5_model()
    if v5 is not None:
        m = v5["model"]
        horizon = v5.get("horizon_sec", 2.0)
        return {"method": "learned-v5", "label": "Vision model v5",
                "note": f"Gradient-boosting model trained on BDD-A clips to predict a hard braking within {horizon:g} s, from "
                        f"YOLOv8s detections tracked by ByteTrack ({len(v5['features'])} object and motion features). The output "
                        "is a model score between 0 and 1, not a calibrated probability and not a validated safety alarm.",
                "threshold": float(v5["threshold"]), "uses_speed": False, "fallback": False, "fallback_reason": None,
                "detector_required": V5_DETECTOR,
                "risk_model": {"name": V5_MODEL.stem, "file": f"data/risk/{V5_MODEL.name}",
                               "sha256": _vision_cache[str(V5_MODEL)]["sha256"],
                               "algorithm": type(m).__name__, "n_features": len(v5["features"]),
                               "target": v5.get("task", f"hard braking within {horizon:g} s"), "horizon_sec": horizon,
                               "trained_at": v5.get("trained_at"),
                               "val_same_time_auc": v5.get("val_same_time_AUC"), "val_ap": v5.get("val_AP"),
                               "threshold_origin": "best F1 on the validation clips"}}
    reason = _v5_status["reason"]
    b = load_vision_model()
    if b is None:
        return {"method": "rule", "label": "Rule-based fallback",
                "note": f"FALLBACK, no trained model in use ({reason}). The fixed, untrained rule of "
                        "src/risk/rule_baseline.py scores the video from the object features and the driving speed entered "
                        "for the analysis; a plain video has no attention map or GPS, so those terms are off.",
                "threshold": RULE_DEFAULT_THRESHOLD, "uses_speed": True, "fallback": True, "fallback_reason": reason,
                "detector_required": None,
                "risk_model": {"name": "rule_baseline", "file": "src/risk/rule_baseline.py", "sha256": None,
                               "algorithm": "fixed rule (not trained)", "n_features": None,
                               "target": "heuristic proximity and closing-speed score", "horizon_sec": None,
                               "trained_at": None, "val_same_time_auc": None, "val_ap": None,
                               "threshold_origin": "demo setting, not tuned on data"}}
    return {"method": "learned", "label": "Earlier vision model (fallback)",
            "note": f"FALLBACK ({reason}). Earlier learned model of src/risk on object and motion features, trained on BDD-A "
                    f"to predict hard braking within {b.get('horizon_sec', RC.HORIZON_SEC)} s. "
                    f"Validation AP {b.get('val_AP', float('nan')):.3f}.",
            "threshold": float(b["threshold"]), "uses_speed": False, "fallback": True, "fallback_reason": reason,
            "detector_required": None,
            "risk_model": {"name": VISION_MODEL.stem, "file": f"data/risk/{VISION_MODEL.name}",
                           "sha256": _vision_cache[str(VISION_MODEL)]["sha256"], "algorithm": type(b["model"]).__name__,
                           "n_features": len(b.get("features", [])), "target": "hard braking",
                           "horizon_sec": b.get("horizon_sec", RC.HORIZON_SEC), "trained_at": None,
                           "val_same_time_auc": None, "val_ap": b.get("val_AP"),
                           "threshold_origin": "best F1 on the validation clips"}}


def sample_times(duration: float) -> np.ndarray:
    n = int(np.floor(duration * SAMPLE_FPS)) + 1
    return np.round(np.arange(n) / SAMPLE_FPS, 3)


def read_frames(path: str, max_sec: float):
    """Yield (t, BGR frame) at SAMPLE_FPS, by timestamp. Returns metadata via the first yield."""
    import cv2
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError("this file is not a readable video")
    fps = cap.get(cv2.CAP_PROP_FPS) or 0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if fps <= 0 or n <= 0:
        cap.release()
        raise ValueError("cannot read the video frame rate / length")
    duration = n / fps
    if duration > max_sec + 1e-6:
        cap.release()
        raise OverflowError(f"video too long ({duration:.0f} s, {max_sec:.0f} s max)")
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    meta = {"fps": fps, "frames": n, "duration": duration, "width": w, "height": h}
    times = sample_times(duration)
    wanted = {min(int(round(t * fps)), n - 1): t for t in times}
    frames, idx, last = [], 0, max(wanted)
    while True:                                   # sequential read: robust for every codec (no seeking)
        ok = cap.grab()
        if not ok:
            break
        if idx in wanted:
            ok, frame = cap.retrieve()
            if ok:
                frames.append((wanted[idx], frame))
        idx += 1
        if idx > last:
            break
    cap.release()
    return meta, frames


def detect_frames(net, frames, device, imgsz, iou, min_conf, class_names, batch=8):
    """Run the detector; return {t: DataFrame(cls, conf, x1..y2 in source pixels)}."""
    out = {}
    for i in range(0, len(frames), batch):
        chunk = frames[i:i + batch]
        res = net.predict([f for _, f in chunk], imgsz=imgsz, conf=min_conf, iou=iou, device=device, verbose=False)
        for (t, _), r in zip(chunk, res):
            b = r.boxes
            if b is None or len(b) == 0:
                out[t] = pd.DataFrame(columns=["cls", "conf", "x1", "y1", "x2", "y2"])
                continue
            xyxy = b.xyxy.cpu().numpy()
            out[t] = pd.DataFrame({"cls": [class_names[int(c)] for c in b.cls.cpu().numpy()],
                                   "conf": b.conf.cpu().numpy().astype(float),
                                   "x1": xyxy[:, 0], "y1": xyxy[:, 1], "x2": xyxy[:, 2], "y2": xyxy[:, 3]})
    return out


def features_from_detections(dets: dict, width: int, height: int) -> pd.DataFrame:
    """Object + motion features per frame, using the same thresholds and code as src/risk."""
    sx, sy = RC.IMG_W / width, RC.IMG_H / height
    rows = []
    for t in sorted(dets):
        d = dets[t]
        thr = np.where(d["cls"].isin(RC.VRU_CLASSES), RC.CONF_VRU, RC.CONF_OTHER) if len(d) else []
        d = d[d["conf"] >= thr].copy() if len(d) else d
        if len(d):
            d[["x1", "x2"]] *= sx
            d[["y1", "y2"]] *= sy
        of, _ = object_features(d)
        rows.append({"split": "demo", "video_id": "upload", "time_seconds": t, **of, "_cx": np.nan, "_cy": np.nan})
    return add_temporal(pd.DataFrame(rows))


def score(df: pd.DataFrame, speed_kmh: float) -> np.ndarray:
    b = load_vision_model()
    if b is not None:
        return b["model"].predict_proba(df[b["features"]])[:, 1]
    x = df.copy()
    x["speed_kmh"] = speed_kmh
    for c in ("gaze_on_vru", "gaze_on_inpath", "accel_past"):
        x[c] = np.nan
    return rule_score(x)


def snapshot(dets: pd.DataFrame, width: int, height: int) -> dict:
    """Instant danger index for a single photo: the proximity part of the rule baseline
    (src/risk/rule_baseline.py), from the same object features. No motion and no speed, so it says how
    close road users are to the car's path, not whether braking is imminent (that needs a video)."""
    row = features_from_detections({0.0: dets}, width, height).iloc[0]
    prox_lead = float(np.clip(np.sqrt(row["lead_area"] / 0.10), 0, 1.5))
    centrality = 1 - float(np.clip(row["vru_min_dx"] / 0.5, 0, 1))
    prox_vru = float(np.clip(np.sqrt(row["vru_max_area"] / 0.02) * centrality, 0, 1.5))
    if row["vru_inpath_n"] > 0:                                   # a VRU inside the path corridor counts fully
        prox_vru = max(prox_vru, float(np.clip(np.sqrt(row["vru_inpath_max_area"] / 0.02), 0, 1.5)))
    score = float(np.clip(max(prox_lead, prox_vru) / 1.5, 0, 1))
    why = [r for r in reasons(row) if r != "closing in fast"]
    if not why and row["lead_area"] > 0.02:
        why.append("road user ahead in the lane")
    return {"score": round(score, 3), "level": "hi" if score >= 0.7 else "mid" if score >= 0.4 else "lo",
            "reasons": why, "n_vru": int(row["n_vru"]), "vru_in_path": int(row["vru_inpath_n"]),
            "lead_area_pct": round(100 * float(row["lead_area"]), 1)}


def reasons(row: pd.Series) -> list[str]:
    """Short human-readable cues behind a frame's score (for the UI; not used for scoring)."""
    r = []
    if row.get("vru_inpath_n", 0) > 0:
        r.append("vulnerable road user in the path")
    elif row.get("vru_max_area", 0) > 0.01 and row.get("vru_min_dx", 0.5) < 0.25:
        r.append("vulnerable road user close to the path")
    if row.get("lead_area", 0) > 0.06:
        r.append("road user close ahead")
    g = row.get("lead_area_growth_l", np.nan)
    if np.isfinite(g) and g > 0.35 and row.get("lead_area", 0) > 0.01:
        r.append("closing in fast")
    return r


def analyse_steps(net, video_path: str, *, device, imgsz, iou, min_conf, class_names, speed_kmh: float, max_sec: float,
                  batch: int = 8):
    """Generator: yields {"stage", "done", "total"} progress events, then {"result": ...} as the last item."""
    yield {"stage": "decode", "done": 0, "total": 1}
    meta, frames = read_frames(video_path, max_sec)
    if not frames:
        raise ValueError("no frame could be decoded from this video")
    n = len(frames)
    dets = {}
    yield {"stage": "detect", "done": 0, "total": n}
    for i in range(0, n, batch):
        dets.update(detect_frames(net, frames[i:i + batch], device, imgsz, iou, min_conf, class_names, batch=batch))
        yield {"stage": "detect", "done": min(i + batch, n), "total": n}
    yield {"stage": "score", "done": 0, "total": 1}
    v5 = load_v5_model()
    seen = None                                   # Phase 5 frame features, when the tracking chain ran
    if v5 is not None:
        from src.fusion.live import reasons as v5_reasons, video_features
        feats, obj = video_features(dets, meta["width"], meta["height"])
        feats["time_seconds"] = feats["t_ms"] / 1000.0
        missing = [c for c in v5["features"] if c not in feats.columns]
        non_numeric = [c for c in v5["features"] if c in feats.columns and feats[c].dtype == object]
        if missing or non_numeric:                # a feature the model needs must never be invented or filled in
            raise ValueError(f"feature table does not match the vision model (missing {missing}, non-numeric {non_numeric})")
        feats["risk"] = v5["model"].predict_proba(feats[v5["features"]])[:, 1]
        why = v5_reasons
        by_ms = {int(round(t * 1000)): t for t in dets}
        feats["time_seconds"] = [by_ms[int(m)] for m in feats["t_ms"]]
        seen = feats
    else:
        feats = features_from_detections(dets, meta["width"], meta["height"])
        feats["risk"] = score(feats, speed_kmh)
        why = reasons
        obj = None
        try:                                      # no learned Phase 5 model: the score stays the one above, but
            from src.fusion.live import video_features   # ByteTrack (frozen Phase 4 setting) still runs so the
            seen, obj = video_features(dets, meta["width"], meta["height"])   # app can show track ids
        except Exception:                         # tracking is display-only here; never fail the analysis for it
            seen, obj = None, None
    seen_by_ms = {int(r["t_ms"]): r for _, r in seen.iterrows()} if seen is not None else {}
    # per tracked box: track id, in the ego path, contact-time proxy (Phase 5 only)
    track_info = {}
    if obj is not None and len(obj):
        for r in obj.itertuples(index=False):
            ttc = float(r.ttc_sec) if np.isfinite(r.ttc_sec) and r.ttc_sec < 9.99 else None
            track_info[(int(r.t_ms), int(r.det_idx))] = (int(r.track_id), bool(r.in_path), ttc)
    W, H = meta["width"], meta["height"]
    out_frames = []
    for _, row in feats.iterrows():
        t = row["time_seconds"]
        # same order as src/fusion/live.boxes_table (confidence, descending), so det_idx matches the tracks
        d = dets[t].sort_values("conf", ascending=False).reset_index(drop=True)
        t_ms = int(round(t * 1000))
        boxes = []
        for i, (c, s, x1, y1, x2, y2) in enumerate(zip(d["cls"], d["conf"], d["x1"], d["y1"], d["x2"], d["y2"])):
            if s < min(RC.CONF_VRU, RC.CONF_OTHER):                    # the page never draws anything below this
                continue
            b = {"name": c, "conf": round(float(s), 4),
                 "box": [round(x1 / W, 5), round(y1 / H, 5), round(x2 / W, 5), round(y2 / H, 5)]}
            ti = track_info.get((t_ms, i))
            if ti:
                b["id"], b["inpath"] = ti[0], ti[1]
                if ti[2] is not None:
                    b["ttc"] = round(ti[2], 2)
            boxes.append(b)
        fr = {"t": float(t), "risk": round(float(row["risk"]), 4), "dets": boxes,
              "n_vru": int(row["n_vru"]), "reasons": why(row)}
        srow = seen_by_ms.get(t_ms)
        if obj is not None and srow is not None:                       # what the Phase 5 feature chain sees
            ttc = srow.get("min_ttc_near", np.nan)
            fr["sees"] = {"tracked": int(srow.get("n_road_users", 0)), "in_path": int(srow.get("n_inpath", 0)),
                          "vru_near": int(srow.get("n_vru_near_path", 0)),
                          "min_ttc": round(float(ttc), 2) if np.isfinite(ttc) and ttc < 9.99 else None}
        out_frames.append(fr)
    tracking = None
    if obj is not None and len(obj):
        lens = obj.groupby("track_id")["t_ms"].count()
        tracking = {"tracks": int(lens.size), "median_len_sec": round(float(lens.median()) / SAMPLE_FPS, 1)}
    yield {"result": {**method_info(), "sample_fps": SAMPLE_FPS, "duration": meta["duration"], "width": W, "height": H,
                      "speed_kmh": speed_kmh, "frames": out_frames, "tracking": tracking}}


def analyse(net, video_path: str, **kw):
    """Run the whole analysis and return the result dict."""
    for ev in analyse_steps(net, video_path, **kw):
        if "result" in ev:
            return ev["result"]
