// Risk post-processing shown in the UI. Same definitions as app/history.py, so the history list and the
// workspace agree. Everything is derived from the model's per-frame score; nothing is estimated here.
import type { Frame, RiskEvent, RiskLevel } from "./types";

export const ELEVATED_FRACTION = 0.6;
export const EVENT_GAP_SEC = 0.4;

/** 1 s centred rolling mean (5 samples at 5 Hz). */
export function smooth(values: number[], window = 5): number[] {
  const half = Math.floor(window / 2);
  return values.map((_, i) => {
    const a = Math.max(0, i - half);
    const b = Math.min(values.length, i + half + 1);
    let s = 0;
    for (let k = a; k < b; k++) s += values[k];
    return s / (b - a);
  });
}

export function levelOf(value: number, threshold: number): RiskLevel {
  if (value >= threshold) return "high";
  if (value >= ELEVATED_FRACTION * threshold) return "elevated";
  return "low";
}

export function findEvents(frames: Frame[], threshold: number, step: number): RiskEvent[] {
  const events: (RiskEvent & { counts: Map<string, number> })[] = [];
  let cur: (typeof events)[number] | null = null;
  for (const f of frames) {
    if (f.risk < threshold) continue;
    if (cur && f.t - cur.end <= EVENT_GAP_SEC + step + 1e-6) cur.end = f.t;
    else {
      cur = { start: f.t, end: f.t, duration: 0, peak: f.risk, peak_t: f.t, reasons: [], counts: new Map() };
      events.push(cur);
    }
    if (f.risk > cur.peak) {
      cur.peak = f.risk;
      cur.peak_t = f.t;
    }
    for (const r of f.reasons) cur.counts.set(r, (cur.counts.get(r) ?? 0) + 1);
  }
  return events.map(({ counts, ...e }) => ({
    ...e,
    duration: +(e.end - e.start + step).toFixed(3),
    reasons: [...counts.entries()].sort((a, b) => b[1] - a[1]).map(([r]) => r),
  }));
}

export interface RiskStats {
  threshold: number;
  peak: number;
  peakT: number;
  mean: number;
  peakSmoothed: number;
  level: RiskLevel;
  alertFrac: number;
  /** share of samples in each level */
  shares: Record<RiskLevel, number>;
  events: RiskEvent[];
  smoothed: number[];
}

export function riskStats(frames: Frame[], threshold: number, sampleFps: number): RiskStats {
  const risks = frames.map((f) => f.risk);
  const sm = smooth(risks);
  const n = Math.max(1, risks.length);
  let peakI = 0;
  risks.forEach((r, i) => r > risks[peakI] && (peakI = i));
  const shares: Record<RiskLevel, number> = { low: 0, elevated: 0, high: 0 };
  for (const r of risks) shares[levelOf(r, threshold)] += 1 / n;
  const peakSmoothed = sm.length ? Math.max(...sm) : 0;
  return {
    threshold,
    peak: risks.length ? risks[peakI] : 0,
    peakT: frames[peakI]?.t ?? 0,
    mean: risks.reduce((a, b) => a + b, 0) / n,
    peakSmoothed,
    level: levelOf(peakSmoothed, threshold),
    alertFrac: shares.high,
    shares,
    events: findEvents(frames, threshold, 1 / sampleFps),
    smoothed: sm,
  };
}

export const LEVELS: Record<RiskLevel, { label: string; text: string; bg: string; soft: string; css: string; blurb: string }> = {
  low: {
    label: "Low score",
    text: "text-low",
    bg: "bg-low",
    soft: "bg-low/12",
    css: "var(--ds-low)",
    blurb: "The 1 s average of the score stays under 60 % of the reference threshold.",
  },
  elevated: {
    label: "Moderate score",
    text: "text-elevated",
    bg: "bg-elevated",
    soft: "bg-elevated/14",
    css: "var(--ds-elevated)",
    blurb: "The 1 s average of the score reaches 60 % of the reference threshold.",
  },
  high: {
    label: "High score",
    text: "text-high",
    bg: "bg-high",
    soft: "bg-high/12",
    css: "var(--ds-high)",
    blurb: "The 1 s average of the score reaches the reference threshold.",
  },
};

/** Index of the sampled frame shown at time t (the latest sample at or before t). */
export function frameIndexAt(frames: Frame[], t: number, sampleFps: number): number {
  if (!frames.length) return -1;
  const i = Math.floor(t * sampleFps + 1e-6);
  return Math.max(0, Math.min(frames.length - 1, i));
}
