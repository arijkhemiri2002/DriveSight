"""DriveSight app - API server (FastAPI).

Run from the repository root:
    python -m uvicorn app.server:app --host 127.0.0.1 --port 8000
then open http://127.0.0.1:8000 (the built web app in frontend/dist), or run the Vite dev server in frontend/
(http://127.0.0.1:5173, which proxies /api to this server).

API
    GET    /api/models            detectors and classes
    GET    /api/system            device, limits, risk method, which models are installed
    GET    /api/risk/info         risk method used for an uploaded video
    POST   /api/detect            photo  -> detections + instant danger index
    POST   /api/risk              video  -> per-frame risk (one JSON answer)
    POST   /api/risk/stream       video  -> same, streamed as NDJSON progress events then the result
    GET    /api/analyses          history of finished video analyses (summaries)
    GET    /api/analyses/{id}     one stored analysis (full result)
    GET    /api/analyses/{id}/thumbnail
    DELETE /api/analyses/{id}

Images are processed in memory and never written to disk. An uploaded video is written to a temporary file for
decoding and deleted when the analysis ends; only the result and one thumbnail frame are kept (app/history.py).
The server only listens on 127.0.0.1. Models are the three final V2 checkpoints in weights/final/ (loaded lazily,
one inference at a time).
"""
import io
import os
import threading
import time
from pathlib import Path

os.environ.setdefault("YOLO_AUTOINSTALL", "False")   # never let Ultralytics pip-install anything from this server

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT / "frontend" / "dist"                  # the built web app (npm run build in frontend/)
WEIGHTS = ROOT / "weights" / "final"

MODELS = {  # key -> (label, file, note)
    "yolov8s": ("YOLOv8s", "yolov8s_v2_best.pt", "selected model, best on vulnerable road users"),
    "yolo11s": ("YOLO11s", "yolo11s_v2_best.pt", "highest recall"),
    "yolo11n": ("YOLO11n", "yolo11n_v2_cls_pw025_best.pt", "fastest, smallest"),
}
DEFAULT_MODEL = "yolov8s"
IMGSZ, NMS_IOU, MIN_CONF = 1152, 0.70, 0.05      # the V2 evaluation settings; the UI filters by confidence
MAX_BYTES, MAX_SIDE = 15 * 1024 * 1024, 4096
CLASS_NAMES = ["pedestrian", "rider", "car", "truck", "bus", "motorcycle", "bicycle", "traffic light", "traffic sign"]

app = FastAPI(title="DriveSight", docs_url=None, redoc_url=None)
_cache, _lock = {}, threading.Lock()


_SIGNATURES = (bytes([0xFF, 0xD8, 0xFF]), bytes([0x89]) + b"PNG", b"GIF87a", b"GIF89a", b"BM")   # JPEG, PNG, GIF, BMP (WebP checked below)


def _is_supported_image(data: bytes) -> bool:
    """Check the file signature ourselves: Ultralytics patches PIL.Image.open so that an unreadable file would make it
    try to pip-install an HEIF plugin. Unsupported or non-image files are rejected before PIL sees them."""
    return data.startswith(_SIGNATURES) or (data[:4] == b"RIFF" and data[8:12] == b"WEBP")


def _device():
    import torch
    return "0" if torch.cuda.is_available() else "cpu"


def _model(key):
    if key not in MODELS:
        raise HTTPException(400, "unknown model")
    if key not in _cache:
        from ultralytics import YOLO
        path = WEIGHTS / MODELS[key][1]
        if not path.exists():
            raise HTTPException(500, f"checkpoint not found: {path.name}")
        _cache[key] = YOLO(str(path))
    return _cache[key]


@app.get("/api/models")
def models():
    return {"default": DEFAULT_MODEL, "device": "GPU" if _device() == "0" else "CPU", "classes": CLASS_NAMES,
            "models": [{"key": k, "label": v[0], "note": v[2], "available": (WEIGHTS / v[1]).exists()}
                       for k, v in MODELS.items()]}


@app.post("/api/detect")
async def detect(file: UploadFile = File(...), model: str = Form(DEFAULT_MODEL)):
    data = await file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "image too large (15 MB max)")
    if not _is_supported_image(data):
        raise HTTPException(400, "unsupported file: use a JPG, PNG, WebP, GIF or BMP image")
    try:
        img = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    except Exception:
        raise HTTPException(400, "this file is not a readable image")
    if max(img.size) > MAX_SIDE:
        img.thumbnail((MAX_SIDE, MAX_SIDE))
    w, h = img.size
    with _lock:                                   # one inference at a time on the 4 GB GPU
        net = _model(model)
        t0 = time.perf_counter()
        res = net.predict(img, imgsz=IMGSZ, conf=MIN_CONF, iou=NMS_IOU, device=_device(), verbose=False)[0]
        ms = (time.perf_counter() - t0) * 1000
    dets = []
    for b in res.boxes:
        x1, y1, x2, y2 = (float(v) for v in b.xyxy[0])
        c = int(b.cls[0])
        dets.append({"cls": c, "name": CLASS_NAMES[c], "conf": round(float(b.conf[0]), 4),
                     "box": [round(x1 / w, 5), round(y1 / h, 5), round(x2 / w, 5), round(y2 / h, 5)]})
    dets.sort(key=lambda d: -d["conf"])
    danger = None
    try:                                          # instant danger index from the risk stage's object features
        import pandas as pd
        from app import risk_engine
        df = pd.DataFrame([{"cls": d["name"], "conf": d["conf"], "x1": d["box"][0] * w, "y1": d["box"][1] * h,
                            "x2": d["box"][2] * w, "y2": d["box"][3] * h} for d in dets],
                          columns=["cls", "conf", "x1", "y1", "x2", "y2"])
        danger = risk_engine.snapshot(df, w, h)
    except Exception:
        danger = None
    return {"model": MODELS[model][0], "width": w, "height": h, "ms": round(ms, 1), "detections": dets, "danger": danger}


MAX_VIDEO_BYTES, MAX_VIDEO_SEC = 300 * 1024 * 1024, 60
_VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}


def _thumbnail(video_path: str, t_sec: float, width: int = 960) -> bytes | None:
    """One JPEG frame of the video at t_sec (first frame if seeking fails), for the history and the dashboard."""
    try:
        import cv2
        cap = cv2.VideoCapture(video_path)
        cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, t_sec) * 1000.0)
        ok, frame = cap.read()
        if not ok:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = cap.read()
        cap.release()
        if not ok:
            return None
        h, w = frame.shape[:2]
        if w > width:
            frame = cv2.resize(frame, (width, max(1, round(h * width / w))), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
        return buf.tobytes() if ok else None
    except Exception:
        return None


def _remember(result: dict, video_path: str, filename: str | None, size: int) -> None:
    """Keep the finished analysis in the history (result + thumbnail; the video is not kept). A failure to
    write the history must not lose the analysis the user is waiting for."""
    from app import history
    try:
        frames = result.get("frames") or []
        peak_t = max(frames, key=lambda f: f["risk"])["t"] if frames else 0.0
        history.save(result, filename=filename or "video", size_bytes=size, thumbnail=_thumbnail(video_path, peak_t))
    except Exception as e:
        result["history_error"] = f"{type(e).__name__}: {e}"


@app.get("/api/system")
def system():
    """What this machine runs: device, limits, the risk method an uploaded video gets, installed models."""
    import importlib.util
    from app import history, risk_engine
    gpu = None
    if _device() == "0":
        import torch
        gpu = {"name": torch.cuda.get_device_name(0),
               "memory_gb": round(torch.cuda.get_device_properties(0).total_memory / 1024 ** 3, 1)}
    return {
        "device": "GPU" if gpu else "CPU", "gpu": gpu,
        "limits": {"video_mb": MAX_VIDEO_BYTES // 1024 ** 2, "video_sec": MAX_VIDEO_SEC,
                   "image_mb": MAX_BYTES // 1024 ** 2, "video_ext": sorted(_VIDEO_EXT)},
        "detection": {"imgsz": IMGSZ, "nms_iou": NMS_IOU, "conf_vru": history.CONF_VRU, "conf_other": history.CONF_OTHER,
                      "vru_classes": list(history.VRU_CLASSES), "classes": CLASS_NAMES},
        "sample_fps": risk_engine.SAMPLE_FPS,
        "risk": risk_engine.method_info(),
        "risk_models": {"vision_v5": risk_engine.V5_MODEL.exists(), "vision_legacy": risk_engine.VISION_MODEL.exists()},
        "tracker": {"name": "ByteTrack", "available": importlib.util.find_spec("lap") is not None},
        "models": models()["models"], "default_model": DEFAULT_MODEL,
        "history_count": len(history.list_all()),
    }


def _risk_detector(requested: str) -> tuple[str, bool]:
    """Detector to run for a video. The Phase 5 vision model was trained on YOLOv8s detections, so that detector is
    enforced whenever this model scores the video; the rule fallback accepts any of the three."""
    from app import risk_engine
    if requested not in MODELS:
        raise HTTPException(400, "unknown model")
    required = risk_engine.method_info().get("detector_required")
    if required and requested != required:
        return required, True
    return requested, False


@app.get("/api/risk/info")
def risk_info():
    from app import risk_engine
    return risk_engine.method_info()


@app.post("/api/risk")
async def risk(file: UploadFile = File(...), model: str = Form(DEFAULT_MODEL), speed: float = Form(30.0),
               save: bool = Form(True)):
    """Video -> per-frame detections and risk score (see app/risk_engine.py). The video is written to a temporary
    file only so OpenCV can decode it, and deleted as soon as the analysis ends."""
    import tempfile
    from app import risk_engine
    ext = Path(file.filename or "").suffix.lower()
    if ext not in _VIDEO_EXT:
        raise HTTPException(400, "unsupported file: use an MP4, MOV, AVI, MKV or WebM video")
    if not 0 <= speed <= 200:
        raise HTTPException(400, "speed must be between 0 and 200 km/h")
    requested = model
    model, enforced = _risk_detector(requested)
    fd, tmp = tempfile.mkstemp(suffix=ext, prefix="drivesight_")
    try:
        size = 0
        with os.fdopen(fd, "wb") as out:
            while chunk := await file.read(1024 * 1024):
                size += len(chunk)
                if size > MAX_VIDEO_BYTES:
                    raise HTTPException(413, "video too large (300 MB max)")
                out.write(chunk)
        with _lock:                               # one analysis at a time on the 4 GB GPU
            net = _model(model)
            t0 = time.perf_counter()
            try:
                res = risk_engine.analyse(net, tmp, device=_device(), imgsz=IMGSZ, iou=NMS_IOU, min_conf=MIN_CONF,
                                          class_names=CLASS_NAMES, speed_kmh=speed, max_sec=MAX_VIDEO_SEC)
            except OverflowError as e:
                raise HTTPException(413, str(e))
            except ValueError as e:
                raise HTTPException(400, str(e))
            res["ms"] = round((time.perf_counter() - t0) * 1000, 1)
        res.update(model=MODELS[model][0], requested_model=MODELS[requested][0], detector_enforced=enforced)
        if save:
            _remember(res, tmp, file.filename, size)
        return res
    finally:
        try:
            os.remove(tmp)
        except OSError:
            pass


@app.post("/api/risk/stream")
async def risk_stream(file: UploadFile = File(...), model: str = Form(DEFAULT_MODEL), speed: float = Form(30.0),
                      save: bool = Form(True)):
    """Same analysis as /api/risk, streamed as newline-delimited JSON: progress events, then {"result": ...}
    (or {"error": ...}). Lets the page show real progress. The temporary video file is deleted when the stream ends."""
    import json
    import tempfile
    from fastapi.responses import StreamingResponse
    from app import risk_engine
    ext = Path(file.filename or "").suffix.lower()
    if ext not in _VIDEO_EXT:
        raise HTTPException(400, "unsupported file: use an MP4, MOV, AVI, MKV or WebM video")
    if not 0 <= speed <= 200:
        raise HTTPException(400, "speed must be between 0 and 200 km/h")
    requested = model
    model, enforced = _risk_detector(requested)
    fd, tmp = tempfile.mkstemp(suffix=ext, prefix="drivesight_")
    try:
        size = 0
        with os.fdopen(fd, "wb") as out:
            while chunk := await file.read(1024 * 1024):
                size += len(chunk)
                if size > MAX_VIDEO_BYTES:
                    raise HTTPException(413, "video too large (300 MB max)")
                out.write(chunk)
    except BaseException:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise
    filename = file.filename

    def events():
        try:
            yield json.dumps({"stage": "load", "done": 0, "total": 1}) + "\n"
            with _lock:                           # one analysis at a time on the 4 GB GPU
                net = _model(model)
                t0 = time.perf_counter()
                for ev in risk_engine.analyse_steps(net, tmp, device=_device(), imgsz=IMGSZ, iou=NMS_IOU,
                                                    min_conf=MIN_CONF, class_names=CLASS_NAMES, speed_kmh=speed,
                                                    max_sec=MAX_VIDEO_SEC):
                    if "result" in ev:
                        ev["result"].update(ms=round((time.perf_counter() - t0) * 1000, 1), model=MODELS[model][0],
                                            requested_model=MODELS[requested][0], detector_enforced=enforced)
                        if save:
                            _remember(ev["result"], tmp, filename, size)
                    yield json.dumps(ev) + "\n"
        except (ValueError, OverflowError) as e:
            yield json.dumps({"error": str(e)}) + "\n"
        except HTTPException as e:
            yield json.dumps({"error": e.detail}) + "\n"
        except Exception as e:                    # anything else: tell the page instead of cutting the stream
            yield json.dumps({"error": f"analysis failed ({type(e).__name__}: {e})"}) + "\n"
        finally:
            try:
                os.remove(tmp)
            except OSError:
                pass

    return StreamingResponse(events(), media_type="application/x-ndjson")


# ------------------------------------------------------------------------------------------- history
@app.get("/api/analyses")
def analyses():
    from app import history
    return {"analyses": history.list_all()}


@app.get("/api/analyses/{aid}")
def analysis(aid: str):
    from app import history
    try:
        return history.load(aid)
    except KeyError:
        raise HTTPException(404, "analysis not found")


@app.get("/api/analyses/{aid}/thumbnail")
def analysis_thumbnail(aid: str):
    from app import history
    try:
        p = history.thumbnail_path(aid)
    except KeyError:
        p = None
    if p is None:
        raise HTTPException(404, "no thumbnail")
    return FileResponse(p, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=86400"})


@app.delete("/api/analyses/{aid}")
def analysis_delete(aid: str):
    from app import history
    try:
        history.delete(aid)
    except KeyError:
        raise HTTPException(404, "analysis not found")
    return {"deleted": aid}


# ------------------------------------------------------------------------------------------- web app
_NOT_BUILT = """<!doctype html><meta charset="utf-8"><title>DriveSight API</title>
<body style="font:16px/1.6 system-ui;max-width:640px;margin:12vh auto;padding:0 24px;color:#0e1b33">
<h1>DriveSight API is running</h1>
<p>The web app has not been built yet. From the repository root:</p>
<pre style="background:#eef3fa;padding:16px;border-radius:12px">cd frontend
npm install
npm run build</pre>
<p>then reload this page. For development, run <code>npm run dev</code> in <code>frontend/</code> and open
<a href="http://127.0.0.1:5173">http://127.0.0.1:5173</a>.</p></body>"""


@app.get("/{path:path}", include_in_schema=False)
def web_app(path: str):
    """Serve the built single-page app: real files as they are, any other path -> index.html (client routing)."""
    if path == "api" or path.startswith("api/"):
        raise HTTPException(404, "unknown API route")
    index = DIST / "index.html"
    if not index.exists():
        return HTMLResponse(_NOT_BUILT)
    root = DIST.resolve()
    target = (root / path).resolve()
    if path and target.is_file() and root in target.parents:
        cache = "public, max-age=31536000, immutable" if path.startswith("assets/") else "no-cache"
        return FileResponse(target, headers={"Cache-Control": cache})
    if path.startswith("assets/"):                # a stale or mistyped asset must not get the HTML shell
        raise HTTPException(404, "asset not found")
    return FileResponse(index, headers={"Cache-Control": "no-cache"})
