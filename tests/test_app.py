"""Web app back end: analysis history, summary derived from the model output, and the API around them.

No detector is loaded here: results are built by hand in the shape app/risk_engine.py returns.
"""
import json

import pytest

from app import history


def frame(t, risk, dets=(), n_vru=0, reasons=()):
    return {"t": t, "risk": risk, "dets": list(dets), "n_vru": n_vru, "reasons": list(reasons)}


def det(name, conf, track=None):
    d = {"name": name, "conf": conf, "box": [0.4, 0.4, 0.6, 0.6]}
    if track is not None:
        d["id"] = track
    return d


def result(frames, threshold=0.5, tracking=True):
    return {"method": "rule", "label": "Rule-based score", "note": "", "threshold": threshold, "uses_speed": True,
            "sample_fps": 5.0, "duration": frames[-1]["t"] + 0.2, "width": 1280, "height": 720, "speed_kmh": 40.0,
            "frames": frames, "tracking": {"tracks": 2, "median_len_sec": 1.0} if tracking else None,
            "ms": 1234.5, "model": "YOLOv8s"}


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("DRIVESIGHT_HISTORY_DIR", str(tmp_path / "analyses"))
    return tmp_path / "analyses"


# ------------------------------------------------------------------------------------------- summary
def test_events_are_runs_above_threshold_and_bridge_short_gaps():
    risks = [0.1, 0.6, 0.7, 0.2, 0.6, 0.1, 0.1, 0.1, 0.1, 0.9]      # one 0.2 s dip at index 3, then a long gap
    frames = [frame(round(i * 0.2, 1), r, reasons=["closing in fast"] if r > 0.65 else []) for i, r in enumerate(risks)]
    ev = history.find_events(frames, 0.5, 0.2)
    assert [(e["start"], e["end"]) for e in ev] == [(0.2, 0.8), (1.8, 1.8)]
    assert ev[0]["peak"] == 0.7 and ev[0]["peak_t"] == 0.4
    assert ev[0]["reasons"] == ["closing in fast"]
    assert ev[0]["duration"] == pytest.approx(0.8)                  # 4 samples of 0.2 s
    assert history.find_events(frames, 0.95, 0.2) == []


def test_level_uses_the_one_second_average_not_a_single_spike():
    spike = [frame(round(i * 0.2, 1), 0.9 if i == 10 else 0.05) for i in range(20)]
    s = history.summarise(result(spike, threshold=0.5))
    assert s["peak_risk"] == 0.9 and s["n_events"] == 1
    assert s["peak_smoothed"] == pytest.approx((0.9 + 4 * 0.05) / 5, abs=1e-4)
    assert s["level"] == "low"                                       # one sample is not a high-risk video
    sustained = [frame(round(i * 0.2, 1), 0.7 if 5 <= i < 12 else 0.05) for i in range(20)]
    assert history.summarise(result(sustained, threshold=0.5))["level"] == "high"
    near = [frame(round(i * 0.2, 1), 0.35) for i in range(20)]
    assert history.summarise(result(near, threshold=0.5))["level"] == "elevated"   # >= 60 % of the threshold


def test_road_users_count_tracks_by_majority_class_at_the_app_thresholds():
    frames = [
        frame(0.0, 0.1, [det("car", 0.9, 1), det("pedestrian", 0.2, 2), det("car", 0.2), det("pedestrian", 0.1)], n_vru=1),
        frame(0.2, 0.1, [det("car", 0.8, 1), det("pedestrian", 0.3, 2), det("truck", 0.6, 1)], n_vru=1),
        frame(0.4, 0.1, [det("car", 0.7, 1), det("car", 0.5, 3)]),
    ]
    users = {u["name"]: u for u in history.road_users(frames)}
    assert users["car"]["tracks"] == 2 and users["car"]["peak"] == 2 and users["car"]["detections"] == 4
    assert users["pedestrian"] == {"name": "pedestrian", "detections": 2, "peak": 1, "tracks": 1, "vru": True}
    assert users["truck"]["tracks"] == 0                             # its only box belongs to a track that is mostly "car"
    # car at 0.20 and pedestrian at 0.10 are under the thresholds (0.25 / 0.15): not counted at all
    untracked = history.road_users([frame(0.0, 0.1, [det("car", 0.9)])])
    assert untracked[0]["tracks"] is None


# ------------------------------------------------------------------------------------------- storage
def test_save_list_load_delete_roundtrip(store):
    frames = [frame(round(i * 0.2, 1), 0.2 + 0.05 * i, [det("car", 0.9, 1)]) for i in range(10)]
    meta = history.save(result(frames), filename="C:/somewhere/clip one.mp4", size_bytes=1000, thumbnail=b"\xff\xd8jpg")
    assert meta["name"] == "clip one.mp4" and meta["status"] == "completed" and meta["has_thumbnail"]
    assert meta["summary"]["n_frames"] == 10 and len(meta["summary"]["spark"]) == 10
    assert meta["thumb_t"] == meta["summary"]["peak_t"] == 1.8       # the thumbnail frame and its boxes go together
    assert meta["thumb_dets"] == frames[-1]["dets"]
    assert [m["id"] for m in history.list_all()] == [meta["id"]]
    loaded = history.load(meta["id"])
    assert loaded["frames"] == frames and loaded["meta"]["id"] == meta["id"]
    assert history.thumbnail_path(meta["id"]).read_bytes() == b"\xff\xd8jpg"
    history.delete(meta["id"])
    assert history.list_all() == [] and not list(store.iterdir())
    with pytest.raises(KeyError):
        history.load(meta["id"])


@pytest.mark.parametrize("bad", ["../../secret", "20260101-000000-zzzzzz", "", "a/b"])
def test_ids_that_are_not_ours_are_refused(store, bad):
    for fn in (history.load, history.delete, history.thumbnail_path):
        with pytest.raises(KeyError):
            fn(bad)


# ------------------------------------------------------------------------------------------- API
@pytest.fixture
def client(store):
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from app.server import app
    return TestClient(app)


def test_history_api(client):
    assert client.get("/api/analyses").json() == {"analyses": []}
    frames = [frame(round(i * 0.2, 1), 0.6) for i in range(10)]
    meta = history.save(result(frames), filename="a.mp4", size_bytes=10)
    listed = client.get("/api/analyses").json()["analyses"]
    assert [a["id"] for a in listed] == [meta["id"]] and listed[0]["summary"]["level"] == "high"
    assert client.get(f"/api/analyses/{meta['id']}").json()["frames"] == frames
    assert client.get(f"/api/analyses/{meta['id']}/thumbnail").status_code == 404      # saved without one
    assert client.delete(f"/api/analyses/{meta['id']}").json() == {"deleted": meta["id"]}
    assert client.get(f"/api/analyses/{meta['id']}").status_code == 404
    assert client.delete(f"/api/analyses/{meta['id']}").status_code == 404


def test_uploads_are_validated_before_any_model_is_loaded(client):
    r = client.post("/api/risk/stream", files={"file": ("notes.txt", b"hello", "text/plain")})
    assert r.status_code == 400 and "unsupported" in r.json()["detail"]
    r = client.post("/api/risk/stream", files={"file": ("a.mp4", b"x", "video/mp4")}, data={"speed": "500"})
    assert r.status_code == 400
    r = client.post("/api/risk/stream", files={"file": ("a.mp4", b"x", "video/mp4")}, data={"model": "nope"})
    assert r.status_code == 400
    r = client.post("/api/detect", files={"file": ("a.jpg", b"not an image", "image/jpeg")})
    assert r.status_code == 400


def test_unreadable_video_is_reported_in_the_stream_and_not_stored(client, monkeypatch):
    import app.server as server
    monkeypatch.setattr(server, "_model", lambda key: object())       # no detector needed: decoding fails first
    r = client.post("/api/risk/stream", files={"file": ("broken.mp4", b"this is not a video", "video/mp4")})
    assert r.status_code == 200
    events = [json.loads(line) for line in r.text.splitlines() if line]
    assert "error" in events[-1] and "result" not in events[-1]
    assert client.get("/api/analyses").json() == {"analyses": []}


def test_system_reports_what_is_installed(client):
    s = client.get("/api/system").json()
    assert s["risk"]["method"] in {"rule", "learned", "learned-v5"}
    assert s["limits"]["video_sec"] == 60 and ".mp4" in s["limits"]["video_ext"]
    assert {m["key"] for m in s["models"]} == {"yolov8s", "yolo11s", "yolo11n"}
    assert s["history_count"] == 0


def test_unknown_api_route_is_404_and_app_routes_get_the_shell(client):
    assert client.get("/api/nope").status_code == 404
    assert client.get("/assets/missing.js").status_code in (200, 404)    # 200 only for the "not built" notice
    r = client.get("/history")
    assert r.status_code == 200 and "text/html" in r.headers["content-type"]
