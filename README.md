# DriveSight

Object detection for driving scenes on BDD100K, built for a risk-estimation use case in which recall on
**vulnerable road users (VRU-4: pedestrian, rider, motorcycle, bicycle)** matters more than overall accuracy.

**Start here:** [`notebooks/drivesight_v2/DriveSight_Object_Detection_Journey.ipynb`](notebooks/drivesight_v2/DriveSight_Object_Detection_Journey.ipynb)
is the single master report: dataset audit, V1 and V2 experiments, every decision with its evidence, and
(Section 17) the final three-model comparison. It is self-contained: every algorithm it uses (training, resume, evaluation,
bootstrap, speed benchmark) is defined in its own cells, so the repository needs no separate scripts.

**Web app:** upload a driving video and get an interactive risk analysis (detections, track ids, risk timeline, alert events).
See [Web app](#web-app).

## Objectives

1. Detect nine road-scene classes with a model small enough to train on a 4 GB laptop GPU (RTX 2050).
2. Maximise detection quality on the VRU-4 classes, which are rare and small.
3. Compare three architectures fairly (same data, same recipe, same evaluation) and select one.

## Dataset (V2)

BDD100K converted to YOLO format, 9 classes in this order: `pedestrian, rider, car, truck, bus, motorcycle,
bicycle, traffic light, traffic sign`.

| split | images | use |
|---|---|---|
| train | 2,744 | training |
| val | 686 | model selection and comparison |
| test | 830 | **protected**: not used for any selection in the three-model comparison |

The data is not part of this repository (`/data/` is git-ignored). Dataset definition: [`configs/v2_data.yaml`](configs/v2_data.yaml).
It is built by the notebooks `01_dataset_audit_eda` and `02_data_preprocessing_yolo_annotations` from the public BDD100K download.

## Models compared

| model | role | parameters | `best.pt` |
|---|---|---|---|
| YOLO11n (`v2_cls_pw025`) | existing V2 reference | 2.61 M | 5.6 MB |
| YOLOv8s | architecture from the friends' repo, retrained on V2 | 11.14 M | 22.6 MB |
| YOLO11s | architecture from the friends' repo, retrained on V2 | 9.43 M | 19.2 MB |

The architectures come from <https://github.com/arijkhemiri2002/DriveSight> (YOLOv8s, YOLO11s). That repository ships
no weights and trained on a 2,500-image subset at 640 px for 30 epochs, so both models were **retrained here with the V2
recipe**; the numbers in their repository are not comparable.

## V2 training configuration (identical for all three)

`imgsz 1152, batch 4, 150 epochs (patience 30), AdamW lr0 0.001, cls_pw 0.25 (class-weight exponent) with cls_remap,
no MixUp, seed 0, workers 0.` Full list: [`configs/v2_train_recipe.yaml`](configs/v2_train_recipe.yaml). A parity check in
Section 17 confirms that the saved `args.yaml` files differ only in model / run name / resume.
YOLOv8s ran 95 epochs (best epoch 65, early-stopped; resumed once after an external kill at epoch 44), YOLO11s 85 epochs
(best epoch 55, early-stopped).

## Evaluation method

One controlled evaluation of the three `best.pt` files on the **V2 validation split**: the same images, imgsz 1152,
NMS IoU 0.70, Ultralytics `val()` for official precision / recall / mAP50 / mAP50-95 and per-class AP, predictions cached so every
later number (confusion matrices, FP/FN, paired bootstrap of 2,000 image resamples) uses exactly the predictions behind the official
metrics. Checkpoints and split are hashed before and after. Speed: batch 1, 1152 px, FP32, 200 images after warm-up, RTX 2050.
Results live in `reports/drivesight_v2/evaluation/three_model_comparison/val/`.

## Results (V2 validation, 686 images)

| | YOLO11n | YOLOv8s | YOLO11s |
|---|---|---|---|
| mAP50-95 | 29.43 | 31.51 | **31.54** |
| mAP50 | 54.74 | **57.58** | 57.48 |
| Precision / recall | 70.5 / 48.4 | 71.8 / 51.9 | 66.5 / **53.0** |
| VRU-4 AP50-95 | 20.50 | **23.88** | 21.55 |
| VRU-4 recall (max-F1 point) | 38.8 | 43.8 | **46.2** |
| Latency, ms per image | **19.2** | 31.1 | 31.1 |

Paired 95 % bootstrap intervals: both "s" models beat YOLO11n on mAP50-95 (about +2.1 points, intervals exclude 0);
only YOLOv8s beats YOLO11n on VRU-4 AP50-95 (+3.4, [+0.8, +6.3]); YOLOv8s and YOLO11s are not distinguishable from each other.

### Selected model: **YOLOv8s**

It has the best VRU-4 AP50-95, the only VRU gain over the reference with an interval that excludes 0, and overall accuracy
level with YOLO11s. The price is about 1.6x the latency and 4x the size of YOLO11n, which remains the efficient option
(best mAP per millisecond). YOLO11s has the highest recall but is weak on motorcycles (12.1 AP50-95 vs 19.7). Caveats: one
training seed per model, validation used for both checkpoint choice and comparison, thin rare-class statistics (59 riders,
45 motorcycles, 74 bicycles in val). Weights: [`weights/final/`](weights/final/) (SHA-256 in `SHA256.txt`).

## Project structure

```text
notebooks/drivesight_v2/   master notebook + the two data notebooks (01, 02)
notebooks/                 07 resolution-ablation notebook, convert_to_yolo.py (V1 tooling the report cites)
app/                       web app back end: FastAPI server, video risk engine, analysis history
frontend/                  web app front end: React + TypeScript + Vite + Tailwind (see "Web app")
configs/                   v2_data.yaml, v2_train_recipe.yaml
src/features/              dataset conversion & preprocessing utilities (BDD100K -> YOLO, BDDA video/gaze/GPS preprocessing)
src/risk/                  risk model: GPS braking labels, frame features, rule baseline, learned model (see its README)
src/detection, src/tracking, src/fusion   phases 3-5 on BDD-A: stored detections, ByteTrack, fusion and risk model (see docs/)
weights/final/             the three final best.pt files; weights/*.pt pretrained starts are downloaded
reports/                   metrics, figures and written reports behind every notebook section (local only, git-ignored)
runs/drivesight_v2/        per-run args.yaml, results.csv (checkpoints and plots stay local)
data/                      local only (git-ignored): BDD100K dataset, not part of the repository
archive/                   local only (git-ignored): original scripts, docs, old runs and data not needed by the notebook
```

## Installation and execution

```bash
python -m venv .venv && . .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt                    # install a CUDA build of torch first for GPU use
# place the BDD100K data as described in notebooks 01/02 -> data/bdd100k/yolo_dataset/
jupyter lab notebooks/drivesight_v2/DriveSight_Object_Detection_Journey.ipynb
```

Running the notebook trains nothing: every training, evaluation or benchmark cell sits behind a `RUN_...` flag set to
`False` (`RUN_NEW_TRAINING`, `RUN_RESUME`, `RUN_TEST_EVAL`, `RUN_THREE_MODEL_TRAINING`, `RUN_THREE_MODEL_VAL_EVAL`,
`RUN_VAL_BOOTSTRAP`, `RUN_SPEED_BENCHMARK`), and saved results are read from `reports/`. To reproduce a step, set the flag
to `True` in the notebook and run that cell; evaluation outputs go to a new directory and never overwrite saved results.
Large caches (`predictions*.json`, `*.pkl`) are not in Git; the evaluation cell regenerates them.

## Web app

DriveSight ships with a web application: upload a driving video and get an interactive road-risk analysis.

```text
browser  ──►  frontend/ (React + TypeScript + Vite + Tailwind)  ──►  /api  ──►  app/ (FastAPI)
                                                                              ├─ YOLOv8s / YOLO11s / YOLO11n   weights/final/
                                                                              ├─ ByteTrack, frozen Phase 4 setting   src/tracking
                                                                              ├─ object + motion features            src/fusion, src/risk
                                                                              └─ risk scorer: risk_model_vision_v5 (rule fallback if absent)
```

### Run it

```bash
pip install -r requirements.txt                 # once (install a CUDA build of torch first for GPU use)
cd frontend && npm install && npm run build     # once, and after every change in frontend/ (needs Node 20+)
cd ..
python -m uvicorn app.server:app --host 127.0.0.1 --port 8000     # from the repository root
# then open http://127.0.0.1:8000
```

On Windows, `powershell -ExecutionPolicy Bypass -File scripts
un_app.ps1` does the build (when needed) and starts the server.

For front-end development, run the API as above and, in a second terminal, `cd frontend && npm run dev`, then open
<http://127.0.0.1:5173>. Vite reloads on save and forwards `/api` to port 8000.

### Pages

| page | what it does |
|---|---|
| **Dashboard** | key figures, the latest analysis (its highest-risk frame with the detections drawn on it), its risk curve, recent alerts, peak risk per video, risk classification, object recognition summary, video archive |
| **Video analysis** | upload (up to 60 s / 300 MB), choice of detector, live progress (upload, decode, detect, track & score) |
| **Workspace** (`/analysis/{id}`) | video with boxes, labels, confidence and ByteTrack ids; display options and filters; risk timeline with adjustable alarm threshold; live risk gauge; objects in the current frame; alert events with timestamps; summary; JSON export |
| **Risk analytics** | classification, evolution with 1 s average, time per level, score distribution, most dangerous moments, cues, road-user statistics, measured insights |
| **Analysis history** | search (also from the top bar), filter by risk level, sort, list / grid, reopen or delete an analysis |
| **Photo detection** | detections on a single image and the proximity index of `/api/detect` |

The interface follows the project's reference dashboard: a light sky-blue page, white panels, a navy side bar, blue and cyan accents,
flat colours. The light theme is the default; a dark theme is available from the top bar. Design tokens: `frontend/src/styles/index.css`.

### Risk models

```text
data/risk/                          (git-ignored; SHA-256 recorded in reports/video_dataset/phase5_model_validation.json)
└── risk_model_vision_v5.joblib     the only risk model of the application, used for every uploaded video
```

Video upload → **YOLOv8s** → **ByteTrack** (frozen Phase 4 setting) → **28 vision features** (`src/fusion/live.py`) →
**HistGradientBoostingClassifier** (`risk_model_vision_v5`) → risk score.

- **Vision model (in use).** 28 object and motion features, in the order of `VISION_FEATURES`. Before using the file the app checks the
  feature names and order, the input width, that it is a binary classifier with `predict_proba`, and the stored threshold
  (`check_v5_bundle` in `app/risk_engine.py`). YOLOv8s is enforced whenever this model scores a video, because it was trained on YOLOv8s
  detections; the result records the detector asked for and the one used.
- **Video only.** The application has no GPS or gaze input and no multimodal model. The Phase 5 research code that trains a
  45-feature fusion model on BDD-A (`src/fusion/train_risk.py`, reports in `reports/video_dataset/`) is kept as documentation of that
  work; the application does not use it.
- **Fallback.** If the vision model file is missing or rejected, the untrained rule of `src/risk/rule_baseline.py` scores the video and
  every screen and every stored analysis labels it "Rule-based fallback", with the reason.
- **Every analysis names its scorer**: label, algorithm, number of features, file and SHA-256 (`risk_model` in the API result and in the
  history).

### What the risk score is, and is not

- The score is the model's prediction, between 0 and 1, that the driver will **brake hard within the next 2 seconds**. It is not a
  calibrated probability (the model was trained with balanced class weights) and not a safety verdict.
- The **reference threshold** stored with the model (0.44) is the best-F1 point on the validation clips. It is not a validated alarm: on
  those clips every clip without a hard braking also crossed it. The app uses it to rank and colour moments, and the user can move it.
- **Score bands** (app-level): *high* when the 1 s average of the score reaches the reference threshold, *moderate* from 60 % of it,
  *low* below. A **high-score moment** is a run of samples at or above the threshold (gaps up to 0.4 s are bridged). Definitions:
  `app/history.py` and `frontend/src/lib/risk.ts`.
- Published validation figure of the vision model: same-time AUC 0.628 (95 % CI 0.557 to 0.700; 0.5 is chance). The protected test split
  has not been scored.
- Every number on screen comes from the model output or from the project's own reports (`frontend/src/lib/benchmarks.ts` cites them).
- It is a research demo, not a safety system.

### Data kept by the app

- A photo is processed in memory and never saved. A video is written to a temporary file for decoding and deleted when the analysis ends.
- Each finished analysis is stored in `data/app/analyses/` (git-ignored): the result JSON, a small summary, and one frame of the video
  (the moment of highest risk, 960 px wide, with the boxes detected on it).
  The footage is not kept; to replay an older analysis over its video, re-attach the file in the workspace (it stays in the browser).
  `DRIVESIGHT_HISTORY_DIR` changes the location. Deleting an analysis in the app removes its three files.
- The server listens on `127.0.0.1` only. There is no login: it is a single-user, local tool.

### API

| route | purpose |
|---|---|
| `GET /api/models`, `GET /api/system`, `GET /api/risk/info` | detectors, device and limits, risk method in use |
| `POST /api/detect` | photo → detections + proximity index |
| `POST /api/risk`, `POST /api/risk/stream` | video → per-frame risk; the stream variant sends NDJSON progress events, then the result |
| `GET /api/analyses`, `GET /api/analyses/{id}`, `GET /api/analyses/{id}/thumbnail`, `DELETE /api/analyses/{id}` | analysis history |

Detection settings are those of the V2 evaluation (imgsz 1152, NMS IoU 0.70). Tests: `python -m pytest tests/test_app.py tests/test_app_model.py -q`
(the model tests skip when `data/risk/` does not hold the two model files).

## License

The code in this repository is released under the **GNU Affero General Public License v3.0** (see [`LICENSE`](LICENSE)).
It is the licence of [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) (`ultralytics==8.4.189`, AGPL-3.0), on which the
training, evaluation and demo-app code depend; code that builds on it and is shared has to stay AGPL-3.0 compatible.
For use outside that licence, Ultralytics offers a separate enterprise licence.

- **Trained weights** (`weights/final/`) were trained on BDD100K and Ultralytics pretrained weights, and are shared for research and
  education only. Check the BDD100K terms before any other use.
- **The BDD100K data is not part of this repository** (`/data/` is git-ignored).

## Data attribution and credits

- **Dataset: BDD100K.** F. Yu, H. Chen, X. Wang, W. Xian, Y. Chen, F. Liu, V. Madhavan, T. Darrell, *BDD100K: A Diverse Driving Dataset
  for Heterogeneous Multitask Learning*, CVPR 2020 ([bdd-data.berkeley.edu](https://bdd-data.berkeley.edu)). The dataset is provided by
  the Berkeley DeepDrive consortium under its own terms, which restrict it to non-commercial research and education use; download it from the
  official site and re-confirm the current terms. The road-scene images shown in the notebook and in `reports/` are frames and crops of
  BDD100K and remain subject to those terms.
- **Models: Ultralytics.** YOLOv8s, YOLO11s and YOLO11n are Ultralytics architectures (AGPL-3.0).
- **Friends' repository.** The choice of the YOLOv8s and YOLO11s architectures and the reference training code printed in Section 17.2 of
  the notebook come from <https://github.com/arijkhemiri2002/DriveSight>; this project retrained both models with its own recipe.

## Rules the project follows

- The V2 test split stays closed for model selection; a one-shot confirmation needs an explicit decision.
- Existing checkpoints are never overwritten; evaluation outputs go to new directories.
- No V3 dataset or model is used in this repository.
