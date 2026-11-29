// Small SVG charts. All of them draw the numbers they are given; none invents or smooths data on its own.
import { useId } from "react";
import { cx } from "@/lib/format";
import { LEVELS, levelOf } from "@/lib/risk";
import type { RiskLevel } from "@/lib/types";

// ---------------------------------------------------------------------------------------------- sparkline
export function Sparkline({ values, threshold, className, height = 36 }: { values: number[]; threshold?: number; className?: string; height?: number }) {
  const id = useId();
  if (values.length < 2) return <div className={className} style={{ height }} />;
  const w = 120;
  const max = Math.max(...values, threshold ?? 0, 0.05) * 1.1;
  const x = (i: number) => (i / (values.length - 1)) * w;
  const y = (v: number) => height - 2 - (v / max) * (height - 4);
  const line = values.map((v, i) => `${i ? "L" : "M"}${x(i).toFixed(1)},${y(v).toFixed(1)}`).join("");
  const peak = Math.max(...values);
  const color = threshold === undefined ? "var(--ds-brand)" : LEVELS[levelOf(peak, threshold)].css;
  return (
    <svg viewBox={`0 0 ${w} ${height}`} preserveAspectRatio="none" className={cx("w-full", className)} style={{ height }} aria-hidden>
      <defs>
        <linearGradient id={id} x1="0" y1="0" x2="0" y2="1">
          <stop offset="0" stopColor={color} stopOpacity="0.28" />
          <stop offset="1" stopColor={color} stopOpacity="0" />
        </linearGradient>
      </defs>
      <path d={`${line}L${w},${height}L0,${height}Z`} fill={`url(#${id})`} />
      <path d={line} fill="none" stroke={color} strokeWidth="1.6" strokeLinejoin="round" vectorEffect="non-scaling-stroke" />
      {threshold !== undefined && (
        <line x1="0" x2={w} y1={y(threshold)} y2={y(threshold)} stroke="var(--ds-ink-3)" strokeWidth="1" strokeDasharray="3 3" vectorEffect="non-scaling-stroke" />
      )}
    </svg>
  );
}

// ---------------------------------------------------------------------------------------------- gauge
/** Half-circle gauge of a 0..max score with the reference threshold marked. */
export function RiskGauge({ value, threshold, max = 1, size = 220, label, caption }: {
  value: number; threshold: number; max?: number; size?: number; label?: string; caption?: string;
}) {
  const r = 84;
  const cxp = 100;
  const cyp = 100;
  const frac = (v: number) => Math.max(0, Math.min(1, v / max));
  const pt = (f: number, radius = r) => {
    const a = Math.PI * (1 - f);
    return [cxp + radius * Math.cos(a), cyp - radius * Math.sin(a)] as const;
  };
  const arc = (f0: number, f1: number) => {
    const [x0, y0] = pt(f0);
    const [x1, y1] = pt(f1);
    return `M${x0.toFixed(2)},${y0.toFixed(2)}A${r},${r} 0 0 1 ${x1.toFixed(2)},${y1.toFixed(2)}`;
  };
  const level = levelOf(value, threshold);
  const [tx0, ty0] = pt(frac(threshold), r - 13);
  const [tx1, ty1] = pt(frac(threshold), r + 13);
  const [nx, ny] = pt(frac(value), r);
  return (
    <div className="relative mx-auto" style={{ width: size, maxWidth: "100%" }}>
      <svg viewBox="0 0 200 118" className="w-full" role="img" aria-label={`${label ?? "Risk"} ${value.toFixed(2)}, reference threshold ${threshold.toFixed(2)}`}>
        <path d={arc(0, 1)} fill="none" stroke="var(--ds-line)" strokeWidth="12" strokeLinecap="round" />
        {frac(value) > 0.004 && <path d={arc(0, frac(value))} fill="none" stroke={LEVELS[level].css} strokeWidth="12" strokeLinecap="round" />}
        <line x1={tx0} y1={ty0} x2={tx1} y2={ty1} stroke="var(--ds-ink)" strokeWidth="2" strokeLinecap="round" />
        <circle cx={nx} cy={ny} r="5" fill="var(--ds-surface)" stroke={LEVELS[level].css} strokeWidth="2.5" />
      </svg>
      <div className="absolute inset-x-0 bottom-0 text-center">
        <div className="num text-[32px] leading-none font-bold tracking-tight text-ink">{value.toFixed(2)}</div>
        {label && <div className="mt-1 text-[11px] font-medium text-ink-2">{label}</div>}
        {caption && <div className="text-[10px] text-ink-3">{caption}</div>}
      </div>
    </div>
  );
}

// ---------------------------------------------------------------------------------------------- donut
export function Donut({ parts, size = 132, centre, sub }: { parts: { label: string; value: number; color: string }[]; size?: number; centre: string; sub?: string }) {
  const total = parts.reduce((a, p) => a + p.value, 0);
  const r = 42;
  const c = 2 * Math.PI * r;
  let offset = 0;
  return (
    <div className="relative shrink-0" style={{ width: size, height: size }}>
      <svg viewBox="0 0 100 100" className="size-full -rotate-90" role="img" aria-label={parts.map((p) => `${p.label} ${p.value}`).join(", ")}>
        <circle cx="50" cy="50" r={r} fill="none" stroke="var(--ds-line)" strokeWidth="10" />
        {total > 0 &&
          parts.map((p) => {
            const len = (p.value / total) * c;
            const el = (
              <circle key={p.label} cx="50" cy="50" r={r} fill="none" stroke={p.color} strokeWidth="10"
                strokeDasharray={`${Math.max(0, len - 1.2)} ${c}`} strokeDashoffset={-offset} strokeLinecap="butt" />
            );
            offset += len;
            return p.value > 0 ? el : null;
          })}
      </svg>
      <div className="absolute inset-0 flex flex-col items-center justify-center">
        <span className="num text-2xl leading-none font-bold text-ink">{centre}</span>
        {sub && <span className="mt-1 text-[10px] text-ink-3">{sub}</span>}
      </div>
    </div>
  );
}

// ---------------------------------------------------------------------------------------------- bars
export function BarRow({ label, value, max, display, color, sub, swatch }: {
  label: string; value: number; max: number; display: string; color: string; sub?: string; swatch?: boolean;
}) {
  return (
    <div className="py-1.5">
      <div className="flex items-baseline justify-between gap-3 text-sm">
        <span className="flex min-w-0 items-center gap-2 text-[13px] text-ink">
          {swatch && <span className="size-2.5 shrink-0 rounded-[3px]" style={{ background: color }} aria-hidden />}
          <span className="truncate">{label.charAt(0).toUpperCase() + label.slice(1)}</span>
          {sub && <span className="shrink-0 text-[11px] text-ink-3">{sub}</span>}
        </span>
        <span className="num shrink-0 text-xs font-semibold text-ink">{display}</span>
      </div>
      <div className="mt-1.5 h-1 overflow-hidden rounded-full bg-line">
        <div className="h-full rounded-full transition-[width] duration-500" style={{ width: `${max > 0 ? Math.max(1.5, (value / max) * 100) : 0}%`, background: color }} />
      </div>
    </div>
  );
}

/** Share of the video spent in each risk level. */
export function LevelBar({ shares, className }: { shares: Record<RiskLevel, number>; className?: string }) {
  const order: RiskLevel[] = ["low", "elevated", "high"];
  return (
    <div className={className}>
      <div className="flex h-2 gap-0.5 overflow-hidden rounded-full" role="img" aria-label={order.map((l) => `${LEVELS[l].label} ${(shares[l] * 100).toFixed(0)}%`).join(", ")}>
        {order.map((l) => shares[l] > 0 && <div key={l} className={LEVELS[l].bg} style={{ width: `${shares[l] * 100}%` }} />)}
      </div>
      <div className="mt-2.5 grid grid-cols-3 gap-2">
        {order.map((l) => (
          <div key={l}>
            <div className="flex items-center gap-1.5 text-[11px] text-ink-2">
              <span className={cx("size-2 rounded-full", LEVELS[l].bg)} aria-hidden />
              {LEVELS[l].label}
            </div>
            <div className="num mt-0.5 text-sm font-semibold text-ink">{(shares[l] * 100).toFixed(0)}%</div>
          </div>
        ))}
      </div>
    </div>
  );
}

/** Distribution of the per-frame scores, in bins of the score range. */
export function Histogram({ values, threshold, max, bins = 20, height = 150 }: { values: number[]; threshold: number; max: number; bins?: number; height?: number }) {
  const counts = new Array<number>(bins).fill(0);
  for (const v of values) counts[Math.min(bins - 1, Math.floor((v / max) * bins))]++;
  const top = Math.max(1, ...counts);
  return (
    <div>
      <div className="relative flex items-end gap-[3px]" style={{ height }} role="img" aria-label="Distribution of the per-frame risk scores">
        {counts.map((c, i) => {
          const mid = ((i + 0.5) / bins) * max;
          return (
            <div key={i} className="flex h-full flex-1 items-end" title={`${((i / bins) * max).toFixed(2)}–${(((i + 1) / bins) * max).toFixed(2)}: ${c} samples`}>
              <div className="w-full rounded-t-[3px]" style={{ height: `${c ? Math.max(2, (c / top) * 100) : 0}%`, background: LEVELS[levelOf(mid, threshold)].css, opacity: 0.85 }} />
            </div>
          );
        })}
        <div className="pointer-events-none absolute inset-y-0 border-l border-dashed border-ink" style={{ left: `${Math.min(100, (threshold / max) * 100)}%` }}>
          <span className="num absolute -top-0.5 left-1.5 rounded bg-surface/90 px-1 text-[10px] font-semibold whitespace-nowrap text-ink">
            threshold {threshold.toFixed(2)}
          </span>
        </div>
      </div>
      <div className="num mt-1.5 flex justify-between text-[10px] text-ink-3">
        <span>0</span>
        <span>{(max / 2).toFixed(2)}</span>
        <span>{max.toFixed(2)}</span>
      </div>
    </div>
  );
}

// ---------------------------------------------------------------------------------------------- columns
/** Vertical bars, one per item, alternating the two blues of the palette unless an item brings its own colour. */
export function ColumnChart({ items, max, height = 150, format }: {
  items: { label: string; value: number; color?: string; title?: string }[]; max: number; height?: number; format: (v: number) => string;
}) {
  return (
    <div>
      <div className="flex items-end gap-2.5" style={{ height }} role="img" aria-label={items.map((i) => `${i.label}: ${format(i.value)}`).join(", ")}>
        {items.map((it, i) => (
          <div key={i} className="flex h-full min-w-0 flex-1 flex-col items-center justify-end gap-1" title={it.title ?? `${it.label}: ${format(it.value)}`}>
            <span className="num text-[10px] font-semibold text-ink-2">{format(it.value)}</span>
            <div
              className="w-full max-w-9 rounded-t-md transition-[height] duration-500"
              style={{ height: `${max > 0 ? Math.max(2, (it.value / max) * 100) : 0}%`, background: it.color ?? (i % 2 ? "var(--ds-brand)" : "var(--ds-brand-2)") }}
            />
          </div>
        ))}
      </div>
      <div className="mt-1.5 flex gap-2.5 border-t border-line pt-1.5">
        {items.map((it, i) => (
          <span key={i} className="min-w-0 flex-1 truncate text-center text-[10px] text-ink-3">
            {it.label}
          </span>
        ))}
      </div>
    </div>
  );
}

/** A numbered ranking row: position, name, bar, value. */
export function RankRow({ rank, label, value, max, display, color }: { rank: number; label: React.ReactNode; value: number; max: number; display: string; color: string }) {
  return (
    <div className="flex items-center gap-3 py-2 text-[13px]">
      <span className="num grid size-5 shrink-0 place-items-center rounded-full bg-subtle text-[10px] font-semibold text-ink-2">{rank}</span>
      <span className="w-[38%] min-w-0 truncate text-ink">{label}</span>
      <span className="h-1.5 min-w-0 flex-1 overflow-hidden rounded-full bg-line">
        <span className="block h-full rounded-full" style={{ width: `${max > 0 ? Math.max(2, (value / max) * 100) : 0}%`, background: color }} />
      </span>
      <span className="num w-9 shrink-0 text-right text-xs font-semibold text-ink">{display}</span>
    </div>
  );
}
