// Pieces shared by several pages: frame previews, class icons, analysis loading, the upload drop zone.
import { Bike, Bus, Car, Film, PersonStanding, Signpost, Truck, UploadCloud, UserRound, type LucideIcon } from "lucide-react";
import { useEffect, useRef, useState, type ReactNode } from "react";
import { api } from "@/lib/api";
import { classColor, cx, VRU } from "@/lib/format";
import type { AnalysisMeta, AnalysisResult, FrameDet } from "@/lib/types";
import { useApp } from "@/state/app";

// A file chosen on one page (dashboard drop zone) and consumed by the analysis page.
let pending: File | null = null;
export const setPendingFile = (f: File | null) => void (pending = f);
export const takePendingFile = () => {
  const f = pending;
  pending = null;
  return f;
};

// ---------------------------------------------------------------------------------------------- frames
type ThumbMeta = Pick<AnalysisMeta, "id" | "has_thumbnail" | "name">;

/** The stored frame of an analysis, cropped to fill its box. */
export function Thumb({ meta, className }: { meta: ThumbMeta; className?: string }) {
  const [failed, setFailed] = useState(false);
  return (
    <div className={cx("relative grid shrink-0 place-items-center overflow-hidden bg-subtle text-ink-3", className)}>
      {meta.has_thumbnail && !failed ? (
        <img src={api.thumbnailUrl(meta.id)} alt="" loading="lazy" className="size-full object-cover" onError={() => setFailed(true)} />
      ) : (
        <Film className="size-5" aria-hidden />
      )}
    </div>
  );
}

/**
 * The stored frame of an analysis (its moment of highest risk) with the detections of that same frame drawn on it.
 * The boxes are the ones the detector returned for this frame; nothing is redrawn or estimated.
 */
export function FramePreview({ meta, labels, className, children }: {
  meta: Pick<AnalysisMeta, "id" | "has_thumbnail" | "name" | "width" | "height" | "thumb_dets">; labels?: boolean; className?: string; children?: ReactNode;
}) {
  const [failed, setFailed] = useState(false);
  const ok = meta.has_thumbnail && !failed;
  const dets: FrameDet[] = ok ? (meta.thumb_dets ?? []) : [];
  return (
    <div className={cx("relative overflow-hidden bg-subtle", className)} style={{ aspectRatio: `${meta.width} / ${meta.height}` }}>
      {ok ? (
        <img src={api.thumbnailUrl(meta.id)} alt={`Frame of ${meta.name} at its highest risk`} loading="lazy" className="absolute inset-0 size-full object-cover" onError={() => setFailed(true)} />
      ) : (
        <div className="absolute inset-0 grid place-items-center text-ink-3">
          <Film className="size-7" aria-hidden />
        </div>
      )}
      {dets.map((d, i) => {
        const [x1, y1, x2, y2] = d.box;
        const color = classColor(d.name);
        return (
          <div key={i} className="pointer-events-none absolute rounded-[3px]" style={{ left: `${x1 * 100}%`, top: `${y1 * 100}%`, width: `${(x2 - x1) * 100}%`, height: `${(y2 - y1) * 100}%`, border: `1.5px solid ${color}`, background: `${color}1f` }}>
            {labels && (x2 - x1) > 0.035 && (
              <span className="absolute bottom-full left-[-1.5px] rounded-t-[3px] px-1 text-[10px] leading-[14px] font-semibold whitespace-nowrap text-white capitalize" style={{ background: color }}>
                {d.name}
                {d.id !== undefined && ` #${d.id}`}
              </span>
            )}
          </div>
        );
      })}
      {children}
    </div>
  );
}

// ---------------------------------------------------------------------------------------------- class icons
function Motorcycle({ className }: { className?: string }) {
  return (
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" className={className} aria-hidden>
      <circle cx="5.500" cy="16.500" r="3.500" />
      <circle cx="18.500" cy="16.500" r="3.500" />
      <path d="M5.500 16.500 9 10h5l4.500 6.500M14 10l2-3h3M9 10 7.500 7H5" />
    </svg>
  );
}
function TrafficLight({ className }: { className?: string }) {
  return (
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" className={className} aria-hidden>
      <rect x="7.500" y="2.500" width="9" height="16" rx="3" />
      <path d="M12 18.500V22M9.500 22h5" />
      <circle cx="12" cy="7" r="1" fill="currentColor" />
      <circle cx="12" cy="10.500" r="1" fill="currentColor" />
      <circle cx="12" cy="14" r="1" fill="currentColor" />
    </svg>
  );
}
const ICONS: Record<string, LucideIcon | typeof Motorcycle> = {
  pedestrian: PersonStanding,
  rider: UserRound,
  car: Car,
  truck: Truck,
  bus: Bus,
  motorcycle: Motorcycle,
  bicycle: Bike,
  "traffic light": TrafficLight,
  "traffic sign": Signpost,
};

/** Class icon on a tint of the class colour, as in the object-recognition summary. */
export function ClassIcon({ name, size = "md" }: { name: string; size?: "sm" | "md" }) {
  const Icon = ICONS[name] ?? Car;
  const color = classColor(name);
  return (
    <span className={cx("grid shrink-0 place-items-center rounded-lg", size === "md" ? "size-11" : "size-7")} style={{ background: `${color}1c`, color }}>
      <Icon className={size === "md" ? "size-5" : "size-4"} />
    </span>
  );
}
export const isVru = (name: string) => VRU.has(name);

// ---------------------------------------------------------------------------------------------- loading
export function useAnalysis(id: string | undefined) {
  const { loadResult } = useApp();
  const [state, setState] = useState<{ result: AnalysisResult | null; error: string | null; loading: boolean }>({ result: null, error: null, loading: !!id });
  useEffect(() => {
    if (!id) return setState({ result: null, error: null, loading: false });
    let alive = true;
    setState({ result: null, error: null, loading: true });
    loadResult(id).then(
      (result) => alive && setState({ result, error: null, loading: false }),
      (e: unknown) => alive && setState({ result: null, error: e instanceof Error ? e.message : String(e), loading: false }),
    );
    return () => {
      alive = false;
    };
  }, [id, loadResult]);
  return state;
}

export function nameOf(result: AnalysisResult): string {
  return result.meta?.name ?? (result as AnalysisResult & { localName?: string }).localName ?? "Untitled video";
}

// ---------------------------------------------------------------------------------------------- drop zone
export function VideoDrop({ onFile, children, className, accept }: { onFile: (f: File) => void; children: (open: () => void, over: boolean) => ReactNode; className?: string; accept: string }) {
  const input = useRef<HTMLInputElement>(null);
  const [over, setOver] = useState(false);
  const depth = useRef(0);
  return (
    <div
      className={className}
      onDragEnter={(e) => {
        e.preventDefault();
        depth.current++;
        setOver(true);
      }}
      onDragOver={(e) => e.preventDefault()}
      onDragLeave={() => {
        depth.current = Math.max(0, depth.current - 1);
        if (!depth.current) setOver(false);
      }}
      onDrop={(e) => {
        e.preventDefault();
        depth.current = 0;
        setOver(false);
        const f = e.dataTransfer.files?.[0];
        if (f) onFile(f);
      }}
    >
      <input
        ref={input}
        type="file"
        accept={accept}
        className="hidden"
        onChange={(e) => {
          const f = e.target.files?.[0];
          if (f) onFile(f);
          e.target.value = "";
        }}
      />
      {children(() => input.current?.click(), over)}
    </div>
  );
}

/** The dashed target of a drop zone. Put it inside the button rendered by <VideoDrop>. */
export function DropHint({ over, title, sub, compact }: { over: boolean; title: string; sub: string; compact?: boolean }) {
  return (
    <>
      <span className={cx("grid place-items-center rounded-full transition-colors", compact ? "size-10" : "size-12", over ? "bg-brand text-white" : "bg-brand/10 text-brand")}>
        <UploadCloud className={compact ? "size-5" : "size-6"} aria-hidden />
      </span>
      <span className={cx("block font-semibold text-ink", compact ? "mt-2.5 text-[13px]" : "mt-3.5 text-[15px]")}>{over ? "Release to load the file" : title}</span>
      <span className="mt-1 block text-xs leading-relaxed text-ink-3">{sub}</span>
    </>
  );
}
export const dropZoneClass = (over: boolean) =>
  cx("flex w-full flex-col items-center justify-center rounded-xl border border-dashed px-5 text-center transition-colors", over ? "border-brand bg-brand/5" : "border-ink-3/50 hover:border-brand hover:bg-subtle");

/** Which scorer produced a result, in the words of the API that produced it. */
export function scorerOf(r: Pick<AnalysisResult, "method" | "label" | "note" | "fallback" | "risk_model">) {
  const fallback = r.fallback ?? r.method !== "learned-v5";
  return { short: r.label, long: r.note, fallback, model: r.risk_model ?? null };
}

/**
 * What the number means, shown next to every score: it is a model prediction about hard braking within two
 * seconds, and its threshold is a reference level, not a validated safety alarm.
 */
export function ScoreNote({ result, className }: { result: Pick<AnalysisResult, "method" | "threshold" | "fallback">; className?: string }) {
  const learned = result.method === "learned-v5";
  return (
    <p className={cx("text-xs leading-relaxed text-ink-3", className)}>
      {learned ? (
        <>
          <span className="font-semibold text-ink-2">How to read the score.</span> It is the model's prediction, from 0 to 1, that the driver will brake
          hard within the next 2 seconds. It is not a calibrated probability and not a safety verdict. The reference threshold (
          {result.threshold.toFixed(2)}) is the best-F1 point on the validation clips, where every clip without hard braking also crossed it: use it to
          rank moments, not as an alarm.
        </>
      ) : (
        <>
          <span className="font-semibold text-ink-2">Fallback score, not a trained prediction.</span> A fixed rule on object proximity and closing speed
          produced these values because the trained vision model was not available. The threshold ({result.threshold.toFixed(2)}) is a display setting
          that was never tuned on data.
        </>
      )}
    </p>
  );
}
