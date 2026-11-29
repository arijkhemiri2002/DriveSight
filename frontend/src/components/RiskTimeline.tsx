import { useCallback, useId, useMemo, useRef } from "react";
import { clock } from "@/lib/format";
import { useSize } from "@/lib/hooks";
import { LEVELS, levelOf } from "@/lib/risk";
import type { Frame, RiskEvent } from "@/lib/types";

interface Props {
  frames: Frame[];
  duration: number;
  threshold: number;
  events: RiskEvent[];
  /** optional 1 s rolling mean drawn on top of the raw score */
  smoothed?: number[];
  time?: number;
  onSeek?: (t: number) => void;
  height?: number;
  sampleFps: number;
}

const PAD = { l: 34, r: 12, t: 12, b: 24 };

/**
 * Risk score over the video. The area is coloured by level (green under 60 % of the threshold, amber up to it,
 * red above), moments at or above the reference threshold are shaded, and a strip under the chart marks the samples with a vulnerable road
 * user in view. Click or drag to move the playhead; arrow keys move it by one sample.
 */
export function RiskTimeline({ frames, duration, threshold, events, smoothed, time, onSeek, height = 190, sampleFps }: Props) {
  const [ref, { width }] = useSize<HTMLDivElement>();
  const id = useId();
  const svg = useRef<SVGSVGElement>(null);
  const w = Math.max(240, width);
  const innerW = w - PAD.l - PAD.r;
  const innerH = height - PAD.t - PAD.b;
  const span = Math.max(duration, frames.length ? frames[frames.length - 1].t : 0, 0.2);

  const yMax = useMemo(() => {
    const peak = frames.reduce((m, f) => Math.max(m, f.risk), 0);
    return Math.min(1, Math.max(0.1, Math.max(peak, threshold) * 1.18));
  }, [frames, threshold]);

  const x = useCallback((t: number) => PAD.l + (t / span) * innerW, [span, innerW]);
  const y = useCallback((v: number) => PAD.t + innerH - (Math.min(v, yMax) / yMax) * innerH, [innerH, yMax]);

  const { line, area, smoothLine } = useMemo(() => {
    if (!frames.length) return { line: "", area: "", smoothLine: "" };
    const pts = frames.map((f) => `${x(f.t).toFixed(1)},${y(f.risk).toFixed(1)}`);
    const l = `M${pts.join("L")}`;
    const base = PAD.t + innerH;
    const a = `${l}L${x(frames[frames.length - 1].t).toFixed(1)},${base}L${x(frames[0].t).toFixed(1)},${base}Z`;
    const s = smoothed?.length === frames.length ? `M${frames.map((f, i) => `${x(f.t).toFixed(1)},${y(smoothed[i]).toFixed(1)}`).join("L")}` : "";
    return { line: l, area: a, smoothLine: s };
  }, [frames, smoothed, x, y, innerH]);

  const ticks = useMemo(() => {
    const step = span <= 12 ? 1 : span <= 30 ? 5 : 10;
    const out: number[] = [];
    for (let t = 0; t <= span + 1e-6; t += step) out.push(t);
    return out;
  }, [span]);

  const seekFromEvent = (clientX: number) => {
    const rect = svg.current?.getBoundingClientRect();
    if (!rect || !onSeek) return;
    const t = ((clientX - rect.left - PAD.l) / innerW) * span;
    onSeek(Math.max(0, Math.min(span, t)));
  };

  // gradient stops in the vertical direction: red above the threshold, amber down to 60 %, green below
  const stop = (v: number) => `${(1 - Math.min(v, yMax) / yMax) * 100}%`;
  const step = 1 / sampleFps;
  const cursorFrame = time === undefined ? undefined : frames[Math.max(0, Math.min(frames.length - 1, Math.floor(time * sampleFps + 1e-6)))];
  const level = cursorFrame ? LEVELS[levelOf(cursorFrame.risk, threshold)] : null;

  return (
    <div ref={ref} className="w-full select-none">
      <svg
        ref={svg}
        width={w}
        height={height}
        role={onSeek ? "slider" : "img"}
        tabIndex={onSeek ? 0 : undefined}
        aria-label="Predicted risk score over time"
        aria-valuemin={0}
        aria-valuemax={Math.round(span)}
        aria-valuenow={time === undefined ? undefined : Math.round(time)}
        aria-valuetext={time === undefined || !cursorFrame ? undefined : `${clock(time)} — risk ${cursorFrame.risk.toFixed(2)}`}
        className={onSeek ? "cursor-crosshair touch-none rounded-lg" : undefined}
        onPointerDown={(e) => {
          if (!onSeek) return;
          e.currentTarget.setPointerCapture(e.pointerId);
          seekFromEvent(e.clientX);
        }}
        onPointerMove={(e) => e.buttons === 1 && seekFromEvent(e.clientX)}
        onKeyDown={(e) => {
          if (!onSeek || time === undefined) return;
          const d = e.key === "ArrowRight" ? step : e.key === "ArrowLeft" ? -step : 0;
          if (!d) return;
          e.preventDefault();
          onSeek(Math.max(0, Math.min(span, time + d * (e.shiftKey ? 5 : 1))));
        }}
      >
        <defs>
          <linearGradient id={`${id}-fill`} gradientUnits="userSpaceOnUse" x1="0" x2="0" y1={PAD.t} y2={PAD.t + innerH}>
            <stop offset="0%" stopColor="var(--ds-high)" stopOpacity="0.5" />
            <stop offset={stop(threshold)} stopColor="var(--ds-high)" stopOpacity="0.34" />
            <stop offset={stop(threshold)} stopColor="var(--ds-elevated)" stopOpacity="0.3" />
            <stop offset={stop(threshold * 0.6)} stopColor="var(--ds-elevated)" stopOpacity="0.22" />
            <stop offset={stop(threshold * 0.6)} stopColor="var(--ds-low)" stopOpacity="0.2" />
            <stop offset="100%" stopColor="var(--ds-low)" stopOpacity="0.03" />
          </linearGradient>
          <linearGradient id={`${id}-line`} gradientUnits="userSpaceOnUse" x1="0" x2="0" y1={PAD.t} y2={PAD.t + innerH}>
            <stop offset={stop(threshold)} stopColor="var(--ds-high)" />
            <stop offset={stop(threshold)} stopColor="var(--ds-elevated)" />
            <stop offset={stop(threshold * 0.6)} stopColor="var(--ds-elevated)" />
            <stop offset={stop(threshold * 0.6)} stopColor="var(--ds-low)" />
          </linearGradient>
        </defs>

        {/* grid + axes */}
        {[0, 0.5, 1].map((f) => (
          <g key={f}>
            <line x1={PAD.l} x2={w - PAD.r} y1={y(yMax * f)} y2={y(yMax * f)} stroke="var(--ds-line)" strokeWidth="1" />
            <text x={PAD.l - 6} y={y(yMax * f) + 3.5} textAnchor="end" className="num fill-ink-3 text-[10px]">
              {(yMax * f).toFixed(2)}
            </text>
          </g>
        ))}
        {ticks.map((t) => (
          <text key={t} x={x(t)} y={height - 6} textAnchor="middle" className="num fill-ink-3 text-[10px]">
            {clock(t)}
          </text>
        ))}

        {/* moments at or above the reference threshold */}
        {events.map((e) => (
          <rect key={e.start} x={x(e.start)} y={PAD.t} width={Math.max(2, x(Math.min(span, e.end + step)) - x(e.start))} height={innerH}
            fill="var(--ds-high)" opacity="0.09" rx="3" />
        ))}

        {area && <path d={area} fill={`url(#${id}-fill)`} />}
        {line && <path d={line} fill="none" stroke={`url(#${id}-line)`} strokeWidth="2" strokeLinejoin="round" strokeLinecap="round" />}
        {smoothLine && <path d={smoothLine} fill="none" stroke="var(--ds-ink)" strokeWidth="1.25" strokeDasharray="1 4" strokeLinecap="round" opacity="0.7" />}

        {/* reference threshold */}
        <line x1={PAD.l} x2={w - PAD.r} y1={y(threshold)} y2={y(threshold)} stroke="var(--ds-ink)" strokeWidth="1" strokeDasharray="5 4" opacity="0.75" />
        <text x={w - PAD.r - 2} y={y(threshold) - 5} textAnchor="end" className="num fill-ink text-[10px] font-semibold">
          reference {threshold.toFixed(2)}
        </text>

        {/* vulnerable road user in view */}
        {frames.map((f) =>
          f.n_vru > 0 ? (
            <rect key={f.t} x={x(f.t)} y={PAD.t + innerH + 2} width={Math.max(1.5, (step / span) * innerW)} height="3" fill="var(--ds-elevated)" />
          ) : null,
        )}

        {/* playhead */}
        {time !== undefined && cursorFrame && level && (
          <g>
            <line x1={x(time)} x2={x(time)} y1={PAD.t - 4} y2={PAD.t + innerH + 6} stroke="var(--ds-brand)" strokeWidth="1.5" />
            <circle cx={x(time)} cy={y(cursorFrame.risk)} r="5" fill="var(--ds-surface)" stroke={level.css} strokeWidth="2.5" />
          </g>
        )}
      </svg>
    </div>
  );
}

export function TimelineLegend({ smoothed }: { smoothed?: boolean }) {
  const item = "inline-flex items-center gap-1.5";
  return (
    <div className="flex flex-wrap gap-x-4 gap-y-1 text-[11px] text-ink-2">
      <span className={item}>
        <i className="h-1 w-5 rounded-full" style={{ background: "linear-gradient(90deg,var(--ds-low),var(--ds-elevated),var(--ds-high))" }} />
        Risk score
      </span>
      {smoothed && (
        <span className={item}>
          <i className="w-5 border-t-2 border-dotted border-ink" />1 s average
        </span>
      )}
      <span className={item}>
        <i className="w-5 border-t border-dashed border-ink" />
        Reference threshold
      </span>
      <span className={item}>
        <i className="h-2.5 w-4 rounded-sm bg-high/20" />
        At or above the reference
      </span>
      <span className={item}>
        <i className="h-1 w-4 bg-elevated" />
        Vulnerable road user in view
      </span>
    </div>
  );
}
