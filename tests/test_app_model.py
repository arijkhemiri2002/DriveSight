"""Integration of the trained Phase 5 vision model (data/risk/risk_model_vision_v5.joblib) in the web app.

These tests use the real model file when it is present (it is git-ignored, so the tests skip without it)
and a fake detector, so no GPU and no dataset is needed. The protected test split is not touched: nothing here
evaluates the model, it only checks that the app feeds it correctly and says which scorer it used.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import app.risk_engine as engine
from src.fusion.fusion_core import ALL_FEATURES, VISION_FEATURES
from src.fusion.live import video_features

ROOT = Path(__file__).resolve().parents[1]
VISION = ROOT / "data" / "risk" / "risk_model_vision_v5.joblib"
REPORT = ROOT / "reports" / "video_dataset" / "phase5_model_validation.json"
CLS = ["pedestrian", "rider", "car", "truck", "bus", "motorcycle", "bicycle", "traffic light", "traffic sign"]

needs_models = pytest.mark.skipif(not VISION.exists(), reason="trained vision model not in data/risk (git-ignored)")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def synthetic_detections(seconds: float = 8.0) -> dict:
    """A car ahead that grows after 3 s and a pedestrian walking in from the right, at 5 Hz, in 1280x720 pixels."""
    dets = {}
    for k in range(int(seconds * 5) + 1):
        t = round(k / 5, 3)
        h = min(150.0, 60 * (np.exp(0.5 * (t - 3)) if t > 3 else 1.0))
        rows = [{"cls": "car", "conf": 0.9, "x1": 640 - 0.7 * h, "y1": 450 - h, "x2": 640 + 0.7 * h, "y2": 450.0}]
        if t >= 2:
            x = 1100 - 60 * (t - 2)
            rows.append({"cls": "pedestrian", "conf": 0.7, "x1": x, "y1": 380.0, "x2": x + 40, "y2": 500.0})
        dets[t] = pd.DataFrame(rows, columns=["cls", "conf", "x1", "y1", "x2", "y2"])
    return dets


class FakeNet:
    """Stands in for the YOLO detector: returns the synthetic detections frame after frame."""

    def __init__(self):
        self.dets, self.calls = synthetic_detections(), 0

    def predict(self, imgs, **kw):
        import torch
        out = []
        for _ in imgs:
            d = self.dets[round(self.calls / 5, 3)]
            self.calls += 1
            boxes = type("B", (), {"xyxy": torch.tensor(d[["x1", "y1", "x2", "y2"]].to_numpy(float)),
                                   "conf": torch.tensor(d["conf"].to_numpy(float)),
                                   "cls": torch.tensor([float(CLS.index(c)) for c in d["cls"]]),
                                   "__len__": lambda self: len(self.conf)})()
            out.append(type("R", (), {"boxes": boxes})())
        return out


@pytest.fixture
def clip(tmp_path):
    cv2 = pytest.importorskip("cv2")
    path = tmp_path / "clip.mp4"
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (1280, 720))
    for _ in range(30 * 8):
        w.write(np.zeros((720, 1280, 3), np.uint8))
    w.release()
    return str(path)


def run_engine(clip):
    return engine.analyse(FakeNet(), clip, device="cpu", imgsz=640, iou=0.7, min_conf=0.05, class_names=CLS, speed_kmh=40.0, max_sec=10.0)


# ------------------------------------------------------------------------------------------- the files
@needs_models
def test_stored_model_is_the_one_the_validation_report_describes():
    recorded = json.loads(REPORT.read_text(encoding="utf-8"))["models"]
    assert sha256(VISION) == recorded["vision"]["sha256"]


@needs_models
def test_vision_bundle_is_a_28_feature_binary_classifier_in_the_repo_order():
    b = engine._load(VISION)
    assert engine.check_v5_bundle(b) is None
    m = b["model"]
    assert type(m).__name__ == "HistGradientBoostingClassifier"
    assert list(b["features"]) == list(m.feature_names_in_) == VISION_FEATURES and len(VISION_FEATURES) == 28
    assert m.n_features_in_ == 28 and [int(c) for c in m.classes_] == [0, 1]
    assert b["horizon_sec"] == 2.0 and "hard braking" in b["task"]


# ------------------------------------------------------------------------------------------- features -> predict_proba
@needs_models
def test_the_app_feature_chain_produces_exactly_the_28_inputs_and_the_model_scores_them():
    feats, obj = video_features(synthetic_detections(), 1280, 720)
    assert [c for c in VISION_FEATURES if c not in feats.columns] == []
    X = feats[VISION_FEATURES]
    assert list(X.columns) == VISION_FEATURES
    assert all(pd.api.types.is_numeric_dtype(t) or pd.api.types.is_bool_dtype(t) for t in X.dtypes), X.dtypes[X.dtypes == object]
    assert obj["track_id"].nunique() >= 2                             # ByteTrack followed the car and the pedestrian
    p = engine._load(VISION)["model"].predict_proba(X)
    assert p.shape == (len(feats), 2) and np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
    assert np.allclose(p.sum(axis=1), 1.0) and p[:, 1].std() > 0       # real, varying predictions


@needs_models
def test_engine_scores_with_the_trained_model_and_says_which_one(clip, monkeypatch):
    monkeypatch.setattr(engine, "V5_MODEL", VISION)
    res = run_engine(clip)
    assert res["method"] == "learned-v5" and res["fallback"] is False and res["detector_required"] == "yolov8s"
    rm = res["risk_model"]
    assert rm["name"] == "risk_model_vision_v5" and rm["sha256"] == sha256(VISION)
    assert rm["algorithm"] == "HistGradientBoostingClassifier" and rm["n_features"] == 28 and rm["horizon_sec"] == 2.0
    # the scores in the result are the model's own predict_proba on the app's features, not the rule
    feats, _ = video_features(synthetic_detections(), 1280, 720)
    expected = engine._load(VISION)["model"].predict_proba(feats[VISION_FEATURES])[:, 1]
    got = np.array([f["risk"] for f in res["frames"]])
    assert np.allclose(got, np.round(expected, 4), atol=1e-4)
    assert res["tracking"]["tracks"] >= 2 and any("id" in d for f in res["frames"] for d in f["dets"])
    assert res["uses_speed"] is False                                  # the entered speed plays no part


@needs_models
def test_the_vision_model_is_the_only_risk_model_the_app_knows(clip, monkeypatch):
    monkeypatch.setattr(engine, "V5_MODEL", VISION)
    run_engine(clip)
    assert not hasattr(engine, "FUSION_MODEL")
    assert [Path(k).name for k in engine._vision_cache if Path(k).exists()] == ["risk_model_vision_v5.joblib"]
    # apart from importing the Phase 5 feature code (package src.fusion), the engine does not mention a fusion model
    import re
    source = re.sub(r"src[./]fusion[\w./]*", "", Path(engine.__file__).read_text(encoding="utf-8"))
    assert "fusion" not in source.lower()


# ------------------------------------------------------------------------------------------- missing / invalid model
def test_missing_model_gives_a_labelled_fallback(tmp_path, clip, monkeypatch):
    monkeypatch.setattr(engine, "V5_MODEL", tmp_path / "risk_model_vision_v5.joblib")
    monkeypatch.setattr(engine, "VISION_MODEL", tmp_path / "risk_model_vision.joblib")
    info = engine.method_info()
    assert info["method"] == "rule" and info["fallback"] is True and "fallback" in info["label"].lower()
    assert "not found" in info["fallback_reason"] and info["detector_required"] is None
    res = run_engine(clip)
    assert res["method"] == "rule" and res["fallback"] is True and res["risk_model"]["name"] == "rule_baseline"


def test_unreadable_model_file_is_rejected_not_fatal(tmp_path, monkeypatch):
    bad = tmp_path / "risk_model_vision_v5.joblib"
    bad.write_bytes(b"this is not a model")
    monkeypatch.setattr(engine, "V5_MODEL", bad)
    monkeypatch.setattr(engine, "VISION_MODEL", tmp_path / "none.joblib")
    info = engine.method_info()
    assert info["method"] == "rule" and info["fallback"] is True and "rejected" in info["fallback_reason"]


def test_a_model_with_other_inputs_is_rejected(monkeypatch, tmp_path):
    """A bundle whose inputs are not exactly the 28 vision features (here 45 columns) must not be used."""
    import joblib
    from sklearn.ensemble import HistGradientBoostingClassifier
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.random((80, len(ALL_FEATURES))), columns=ALL_FEATURES)
    model = HistGradientBoostingClassifier(max_iter=3).fit(X, (X.iloc[:, 0] > 0.5).astype(int))
    other = tmp_path / "risk_model_vision_v5.joblib"
    joblib.dump({"model": model, "features": ALL_FEATURES, "threshold": 0.4}, other)
    monkeypatch.setattr(engine, "V5_MODEL", other)
    monkeypatch.setattr(engine, "VISION_MODEL", tmp_path / "none.joblib")
    assert len(ALL_FEATURES) == 45
    info = engine.method_info()
    assert info["method"] == "rule" and "feature list differs" in info["fallback_reason"]


# ------------------------------------------------------------------------------------------- server
@pytest.fixture
def client(tmp_path, monkeypatch):
    pytest.importorskip("httpx")
    monkeypatch.setenv("DRIVESIGHT_HISTORY_DIR", str(tmp_path / "analyses"))
    from fastapi.testclient import TestClient
    from app.server import app
    return TestClient(app)


@needs_models
def test_server_enforces_yolov8s_with_the_vision_model_only(client, clip, monkeypatch, tmp_path):
    import app.server as server
    asked = []
    monkeypatch.setattr(server, "_model", lambda key: asked.append(key) or FakeNet())
    monkeypatch.setattr(engine, "V5_MODEL", VISION)
    r = client.post("/api/risk/stream", files={"file": ("drive.mp4", open(clip, "rb"), "video/mp4")}, data={"model": "yolo11n"})
    result = [json.loads(line) for line in r.text.splitlines() if line][-1]["result"]
    assert asked == ["yolov8s"]
    assert result["model"] == "YOLOv8s" and result["requested_model"] == "YOLO11n" and result["detector_enforced"] is True
    assert result["method"] == "learned-v5" and 0 <= min(f["risk"] for f in result["frames"]) <= max(f["risk"] for f in result["frames"]) <= 1
    # the stored analysis names its scorer
    meta = client.get("/api/analyses").json()["analyses"][0]
    assert meta["risk_model"]["sha256"] == sha256(VISION) and meta["fallback"] is False and meta["detector_enforced"] is True
    assert client.get("/api/system").json()["risk_models"] == {"vision_v5": True, "vision_legacy": False}

    # without the model the fallback takes any detector, and says it is a fallback
    asked.clear()
    monkeypatch.setattr(engine, "V5_MODEL", tmp_path / "absent.joblib")
    r = client.post("/api/risk/stream", files={"file": ("drive.mp4", open(clip, "rb"), "video/mp4")}, data={"model": "yolo11n"})
    result = [json.loads(line) for line in r.text.splitlines() if line][-1]["result"]
    assert asked == ["yolo11n"] and result["detector_enforced"] is False and result["fallback"] is True and result["method"] == "rule"
