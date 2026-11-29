// Published evaluation figures of the project, copied from the repository's own reports.
// They describe how the models scored on the project's validation data; they are not computed by this app.
//   detectors : README.md, "Results (V2 validation, 686 images)"
//   risk      : reports/video_dataset/phase5_model_validation.md (95 clips, 2,803 samples)
// Edit them here if those reports change.

export interface DetectorBenchmark {
  key: string;
  params: string;
  map: number;
  map50: number;
  precision: number;
  recall: number;
  vruAp: number;
  vruRecall: number;
  latencyMs: number;
}

export const DETECTORS: Record<string, DetectorBenchmark> = {
  yolov8s: { key: "yolov8s", params: "11.14 M", map: 31.51, map50: 57.58, precision: 71.8, recall: 51.9, vruAp: 23.88, vruRecall: 43.8, latencyMs: 31.1 },
  yolo11s: { key: "yolo11s", params: "9.43 M", map: 31.54, map50: 57.48, precision: 66.5, recall: 53.0, vruAp: 21.55, vruRecall: 46.2, latencyMs: 31.1 },
  yolo11n: { key: "yolo11n", params: "2.61 M", map: 29.43, map50: 54.74, precision: 70.5, recall: 48.4, vruAp: 20.5, vruRecall: 38.8, latencyMs: 19.2 },
};
export const DETECTOR_SOURCE = "README, V2 validation split (686 images), imgsz 1152, RTX 2050";

export interface RiskBenchmark {
  name: string;
  auc: number;
  ci: [number, number];
}

/** Same-time AUC of the two scorers an uploaded video can get: 0.5 = chance (what the clip time alone achieves). */
const VISION: RiskBenchmark = { name: "Vision model", auc: 0.628, ci: [0.557, 0.7] };
const RULE: RiskBenchmark = { name: "Rule baseline", auc: 0.578, ci: [0.478, 0.682] };
export const RISK_SOURCE = "Phase 5 validation report (95 BDD-A clips), same-time AUC";

/** Which published figure describes the scorer that produced a result. */
export function benchmarkForMethod(method: string): RiskBenchmark | null {
  if (method === "learned-v5") return VISION;
  if (method === "rule") return RULE;
  return null; // the older learned model has no same-time AUC in the reports
}
