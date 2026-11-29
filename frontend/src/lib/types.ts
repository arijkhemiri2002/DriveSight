// Shapes of the FastAPI responses (app/server.py, app/risk_engine.py, app/history.py).

export type RiskLevel = "low" | "elevated" | "high";
export type RiskMethod = "learned-v5" | "learned" | "rule";

export interface ModelInfo {
  key: string;
  label: string;
  note: string;
  available: boolean;
}

/** Identity of the scorer behind a risk score (app/risk_engine.py, method_info). */
export interface RiskModelId {
  name: string;
  file: string;
  sha256: string | null;
  algorithm: string;
  n_features: number | null;
  target: string;
  horizon_sec: number | null;
  trained_at: string | null;
  val_same_time_auc: number | null;
  val_ap: number | null;
  threshold_origin: string;
}

export interface RiskMethodInfo {
  method: RiskMethod;
  label: string;
  note: string;
  /** reference level stored with the scorer; not a validated alarm */
  threshold: number;
  uses_speed: boolean;
  /** true whenever the scorer is not the trained Phase 5 vision model (absent on analyses stored before this was added) */
  fallback?: boolean;
  fallback_reason?: string | null;
  /** detector the scorer needs; the server enforces it */
  detector_required?: string | null;
  risk_model?: RiskModelId;
}

export interface SystemInfo {
  device: "GPU" | "CPU";
  gpu: { name: string; memory_gb: number } | null;
  limits: { video_mb: number; video_sec: number; image_mb: number; video_ext: string[] };
  detection: {
    imgsz: number;
    nms_iou: number;
    conf_vru: number;
    conf_other: number;
    vru_classes: string[];
    classes: string[];
  };
  sample_fps: number;
  risk: RiskMethodInfo;
  risk_models: { vision_v5: boolean; vision_legacy: boolean };
  tracker: { name: string; available: boolean };
  models: ModelInfo[];
  default_model: string;
  history_count: number;
}

/** One box of a sampled frame. `box` is [x1, y1, x2, y2], each in 0..1 of the frame. */
export interface FrameDet {
  name: string;
  conf: number;
  box: [number, number, number, number];
  /** ByteTrack id (only for boxes that belong to a confirmed track) */
  id?: number;
  inpath?: boolean;
  /** contact-time proxy in seconds (image-space, not a measured distance) */
  ttc?: number;
}

export interface Frame {
  t: number;
  risk: number;
  dets: FrameDet[];
  n_vru: number;
  reasons: string[];
  sees?: { tracked: number; in_path: number; vru_near: number; min_ttc: number | null };
}

export interface RiskEvent {
  start: number;
  end: number;
  duration: number;
  peak: number;
  peak_t: number;
  reasons: string[];
}

export interface RoadUserStat {
  name: string;
  detections: number;
  peak: number;
  tracks: number | null;
  vru: boolean;
}

export interface AnalysisSummary {
  n_frames: number;
  peak_risk: number;
  peak_t: number;
  mean_risk: number;
  peak_smoothed: number;
  level: RiskLevel;
  alert_frac: number;
  n_events: number;
  events: RiskEvent[];
  frames_with_vru: number;
  spark: number[];
  road_users: RoadUserStat[];
}

export interface AnalysisMeta {
  id: string;
  name: string;
  created_at: string;
  status: "completed";
  size_bytes: number;
  duration: number;
  width: number;
  height: number;
  model: string;
  method: RiskMethod;
  method_label: string;
  threshold: number;
  sample_fps: number;
  speed_kmh: number | null;
  ms: number;
  tracking: { tracks: number; median_len_sec: number } | null;
  risk_model?: RiskModelId | null;
  fallback?: boolean | null;
  detector_enforced?: boolean;
  has_thumbnail: boolean;
  /** time of the stored frame, and the boxes the detector returned for it (absent on analyses stored before this was added) */
  thumb_t?: number;
  thumb_dets?: FrameDet[];
  summary: AnalysisSummary;
}

export interface AnalysisResult extends RiskMethodInfo {
  sample_fps: number;
  duration: number;
  width: number;
  height: number;
  speed_kmh: number;
  frames: Frame[];
  tracking: { tracks: number; median_len_sec: number } | null;
  ms: number;
  model: string;
  /** detector the user asked for, and whether the server replaced it by the one the scorer needs */
  requested_model?: string;
  detector_enforced?: boolean;
  /** present when the analysis was stored in the history */
  meta?: AnalysisMeta;
  history_error?: string;
}

export interface StreamProgress {
  stage: "load" | "decode" | "detect" | "score";
  done: number;
  total: number;
}

export interface PhotoDet {
  cls: number;
  name: string;
  conf: number;
  box: [number, number, number, number];
}

export interface PhotoResult {
  model: string;
  width: number;
  height: number;
  ms: number;
  detections: PhotoDet[];
  danger: {
    score: number;
    level: "lo" | "mid" | "hi";
    reasons: string[];
    n_vru: number;
    vru_in_path: number;
    lead_area_pct: number;
  } | null;
}
