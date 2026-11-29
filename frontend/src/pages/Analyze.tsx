import { Check, Film, Play, Trash2, Video, X } from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import { useNavigate } from "react-router-dom";
import { DropHint, dropZoneClass, takePendingFile, VideoDrop } from "@/components/shared";
import { Badge, Button, Card, Divider, ErrorState, Note, PageHeader, RangeField, Skeleton } from "@/components/ui";
import { DETECTORS } from "@/lib/benchmarks";
import { bytes, clock, cx } from "@/lib/format";
import { useDocumentTitle, useLocalStorage } from "@/lib/hooks";
import type { SystemInfo } from "@/lib/types";
import { jobFraction, useApp, type Job } from "@/state/app";

interface Picked {
  file: File;
  url: string;
  duration: number | null;
  playable: boolean | null;
}

function validate(p: Picked | null, sys: SystemInfo | null): string | null {
  if (!p || !sys) return null;
  const ext = "." + (p.file.name.split(".").pop() ?? "").toLowerCase();
  if (!sys.limits.video_ext.includes(ext)) return `“${ext}” files are not supported. Use ${sys.limits.video_ext.join(", ")}.`;
  if (p.file.size > sys.limits.video_mb * 1024 ** 2) return `This file is ${bytes(p.file.size)}; the limit is ${sys.limits.video_mb} MB.`;
  if (p.duration !== null && p.duration > sys.limits.video_sec + 0.05)
    return `This video lasts ${clock(p.duration)}; the limit is ${sys.limits.video_sec} s. Trim it to the part you want to analyse.`;
  return null;
}

const STEPS: { phase: Job["phase"][]; title: string; detail: (j: Job) => string }[] = [
  { phase: ["upload"], title: "Upload", detail: (j) => `Sending the video — ${Math.round(j.uploadFrac * 100)} %` },
  { phase: ["load", "decode"], title: "Decode", detail: (j) => (j.phase === "load" ? "Loading the detector weights" : "Sampling 5 frames per second") },
  { phase: ["detect"], title: "Detect", detail: (j) => `Frame ${j.done} of ${j.total}` },
  { phase: ["score"], title: "Track and score", detail: () => "Linking detections into tracks, scoring every sample" },
];

function Processing({ job, onCancel }: { job: Job; onCancel: () => void }) {
  const [now, setNow] = useState(Date.now());
  useEffect(() => {
    const t = setInterval(() => setNow(Date.now()), 250);
    return () => clearInterval(t);
  }, []);
  const frac = jobFraction(job);
  const active = STEPS.findIndex((s) => s.phase.includes(job.phase));
  return (
    <Card className="animate-rise mx-auto max-w-3xl">
      <div className="flex flex-col items-center px-6 pt-10 pb-8 text-center">
        <div className="relative size-28">
          <svg viewBox="0 0 100 100" className="size-full -rotate-90" aria-hidden>
            <circle cx="50" cy="50" r="44" fill="none" stroke="var(--ds-line)" strokeWidth="6" />
            <circle cx="50" cy="50" r="44" fill="none" stroke="var(--ds-brand)" strokeWidth="6" strokeLinecap="round" strokeDasharray={`${frac * 276.5} 276.5`} className="transition-[stroke-dasharray] duration-300" />
          </svg>
          <div className="num absolute inset-0 grid place-items-center text-2xl font-bold text-ink" role="progressbar" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(frac * 100)}>
            {Math.round(frac * 100)}%
          </div>
        </div>
        <h2 className="mt-5 max-w-full truncate text-base font-semibold text-ink">Analysing {job.fileName}</h2>
        <p className="mt-1 text-[13px] text-ink-2" aria-live="polite">
          {STEPS[Math.max(0, active)].detail(job)}
        </p>
        <p className="num mt-1 text-xs text-ink-3">
          elapsed {clock((now - job.startedAt) / 1000)} · {bytes(job.fileSize)}
        </p>
      </div>
      <Divider />
      <ol className="grid grid-cols-2 gap-y-4 px-6 py-5 sm:grid-cols-4">
        {STEPS.map((s, i) => {
          const state = i < active ? "done" : i === active ? "active" : "todo";
          return (
            <li key={s.title} className="flex items-center gap-2.5">
              <span
                className={cx(
                  "num grid size-6 shrink-0 place-items-center rounded-full text-[11px] font-bold",
                  state === "done" ? "bg-low/15 text-low" : state === "active" ? "bg-brand text-white" : "bg-subtle text-ink-3",
                )}
              >
                {state === "done" ? <Check className="size-3.5" aria-hidden /> : i + 1}
              </span>
              <span className={cx("text-[13px] font-medium", state === "todo" ? "text-ink-3" : "text-ink")}>{s.title}</span>
            </li>
          );
        })}
      </ol>
      <Divider />
      <div className="flex flex-wrap items-center justify-between gap-3 px-6 py-3.5">
        <p className="text-xs text-ink-3">You can leave this page: the analysis keeps running and stays visible in the side bar.</p>
        <Button variant="ghost" size="sm" icon={X} onClick={onCancel}>
          Cancel
        </Button>
      </div>
    </Card>
  );
}

function SectionTitle({ title, hint }: { title: string; hint?: string }) {
  return (
    <div className="mb-3">
      <h2 className="text-sm font-semibold text-ink">{title}</h2>
      {hint && <p className="mt-0.5 text-xs leading-relaxed text-ink-3">{hint}</p>}
    </div>
  );
}

function Radio({ on }: { on: boolean }) {
  return <span className={cx("mt-0.5 grid size-4 shrink-0 place-items-center rounded-full border-2", on ? "border-brand" : "border-ink-3/60")}>{on && <span className="size-2 rounded-full bg-brand" />}</span>;
}

export default function Analyze() {
  useDocumentTitle("Video analysis");
  const { system, job, startJob, cancelJob, resetJob } = useApp();
  const navigate = useNavigate();
  const sys = system.data;
  const [picked, setPicked] = useState<Picked | null>(null);
  const [model, setModel] = useLocalStorage<string>("drivesight.model", "");
  const [speed, setSpeed] = useLocalStorage<number>("drivesight.speed", 30);
  // the trained vision model needs the detector it was trained with; the server enforces it too
  const required = sys?.risk.detector_required ?? null;
  const chosen = required ?? sys?.models.find((m) => m.key === model && m.available)?.key ?? sys?.default_model ?? "";

  const pick = (file: File) => {
    setPicked((old) => {
      if (old) URL.revokeObjectURL(old.url);
      return { file, url: URL.createObjectURL(file), duration: null, playable: null };
    });
    if (job.status === "error") resetJob();
  };

  // a file dropped on the dashboard
  useEffect(() => {
    const f = takePendingFile();
    if (f) pick(f);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);
  // free the preview URL when leaving the page (not on every state change: the <video> is still using it)
  const urlRef = useRef<string | null>(null);
  urlRef.current = picked?.url ?? null;
  useEffect(() => () => void (urlRef.current && URL.revokeObjectURL(urlRef.current)), []);

  // open the workspace as soon as the result is in
  useEffect(() => {
    if (job.status === "done" && job.resultId) {
      const id = job.resultId;
      resetJob();
      navigate(`/analysis/${id}`);
    }
  }, [job.status, job.resultId, navigate, resetJob]);

  const problem = useMemo(() => validate(picked, sys), [picked, sys]);
  const accept = sys ? sys.limits.video_ext.join(",") + ",video/*" : "video/*";

  if (job.status === "running")
    return (
      <>
        <PageHeader title="Analysis in progress" />
        <Processing job={job} onCancel={cancelJob} />
      </>
    );

  return (
    <>
      <PageHeader title="Video analysis" subtitle="Upload a driving video. It is sampled five times a second; every sample goes through detection, tracking and risk scoring." />

      {system.error && (
        <Card className="mb-4">
          <ErrorState message={system.error} onRetry={system.reload} />
        </Card>
      )}
      {job.status === "error" && (
        <Card className="mb-4">
          <ErrorState message={job.error ?? "The analysis failed."} onRetry={picked && !problem ? () => startJob(picked.file, { model: chosen, speed }) : undefined} />
        </Card>
      )}

      <div className="grid items-start gap-4 xl:grid-cols-[minmax(0,1fr)_400px]">
        {/* ------------------------------------------------------------------ video */}
        <div className="min-w-0 space-y-3">
          <Card className="overflow-hidden">
            {picked ? (
              <>
                <div className="bg-stage">
                  <video
                    key={picked.url}
                    src={picked.url}
                    controls
                    muted
                    playsInline
                    className={cx("mx-auto max-h-[62vh] w-full", picked.playable === false && "hidden")}
                    onLoadedMetadata={(e) => {
                      const d = e.currentTarget.duration;
                      setPicked((p) => (p ? { ...p, duration: Number.isFinite(d) ? d : null, playable: true } : p));
                    }}
                    onError={() => setPicked((p) => (p ? { ...p, playable: false } : p))}
                  />
                  {picked.playable === false && (
                    <div className="grid aspect-video place-items-center px-6 text-center">
                      <div>
                        <Video className="mx-auto size-8 text-white/40" aria-hidden />
                        <p className="mt-3 text-sm font-medium text-white">This browser cannot preview the file</p>
                        <p className="mt-1 max-w-sm text-xs leading-relaxed text-white/60">
                          It can still be analysed: the server decodes it. The results will be shown as a replay of the detections instead of over the footage.
                        </p>
                      </div>
                    </div>
                  )}
                </div>
                <div className="flex flex-wrap items-center gap-x-4 gap-y-2 px-5 py-3">
                  <div className="min-w-0 flex-1">
                    <div className="truncate text-[13px] font-semibold text-ink">{picked.file.name}</div>
                    <div className="num text-xs text-ink-3">
                      {bytes(picked.file.size)}
                      {picked.duration !== null && ` · ${clock(picked.duration)}`}
                    </div>
                  </div>
                  <VideoDrop onFile={pick} accept={accept}>
                    {(open) => (
                      <Button size="sm" icon={Film} onClick={open}>
                        Change
                      </Button>
                    )}
                  </VideoDrop>
                  <Button
                    size="sm"
                    variant="ghost"
                    icon={Trash2}
                    onClick={() => {
                      URL.revokeObjectURL(picked.url);
                      setPicked(null);
                    }}
                  >
                    Remove
                  </Button>
                </div>
              </>
            ) : (
              <VideoDrop onFile={pick} accept={accept} className="p-5">
                {(open, over) => (
                  <button type="button" onClick={open} className={cx(dropZoneClass(over), "min-h-[380px] py-10")}>
                    <DropHint
                      over={over}
                      title="Drop a driving video here, or click to choose one"
                      sub={sys ? `${sys.limits.video_ext.map((e) => e.slice(1).toUpperCase()).join(", ")} · up to ${sys.limits.video_sec} s · up to ${sys.limits.video_mb} MB` : "Loading the limits…"}
                    />
                    <span className="mt-4 text-[11px] text-ink-3">A forward-facing dash-cam view gives the most meaningful scores.</span>
                  </button>
                )}
              </VideoDrop>
            )}
          </Card>
          {problem && <Note tone="warn">{problem}</Note>}
        </div>

        {/* ------------------------------------------------------------------ settings */}
        <Card>
          <div className="px-5 pt-4 pb-4">
            <SectionTitle title="Risk model" hint="What scores the video." />
            <p className="text-xs leading-relaxed text-ink-2">
              The score uses what the camera shows: tracked road users, where they are relative to the path and how fast they grow in the image.
            </p>
            {sys && (
              <p className="mt-1.5 text-xs leading-relaxed text-ink-2">
                Scored by: <span className="font-semibold text-ink">{sys.risk.label}</span>
                {sys.risk.risk_model && !sys.risk.fallback && (
                  <>
                    {" "}
                    ({sys.risk.risk_model.algorithm}, {sys.risk.risk_model.n_features} features). It predicts a hard braking within the next 2 seconds.
                  </>
                )}
              </p>
            )}
            {sys?.risk.fallback && (
              <Note tone="warn" className="mt-2">
                The trained vision model is not in use: {sys.risk.fallback_reason ?? "it could not be loaded"}. Scores will come from a fixed rule, labelled as
                a fallback in the results.
              </Note>
            )}
          </div>
          <Divider />

          <div className="px-5 py-4">
            <SectionTitle title="Detector" hint={required ? "Fixed: the vision model was trained on YOLOv8s detections." : undefined} />
            <div className="space-y-1" role="radiogroup" aria-label="Detector">
              {!sys && <Skeleton className="h-32 !bg-subtle" />}
              {sys?.models.map((m) => {
                const b = DETECTORS[m.key];
                const on = m.key === chosen;
                return (
                  <button
                    key={m.key}
                    type="button"
                    role="radio"
                    aria-checked={on}
                    disabled={!m.available || (!!required && m.key !== required)}
                    onClick={() => setModel(m.key)}
                    className={cx("-mx-2 flex w-[calc(100%+1rem)] gap-3 rounded-lg px-2 py-2 text-left transition-colors disabled:opacity-45", on ? "bg-brand/[0.06]" : "hover:bg-subtle")}
                  >
                    <Radio on={on} />
                    <span className="min-w-0 flex-1">
                      <span className="flex flex-wrap items-center gap-2 text-[13px] font-semibold text-ink">
                        {m.label}
                        {m.key === (required ?? sys.default_model) && <Badge tone="brand">{required ? "Required" : "Recommended"}</Badge>}
                        {!m.available && <Badge tone="high">Weights missing</Badge>}
                      </span>
                      <span className="block text-xs text-ink-2 first-letter:uppercase">{m.note}</span>
                    </span>
                    {b && (
                      <span className="num shrink-0 text-right text-[11px] leading-snug text-ink-3">
                        <span className="block font-semibold text-ink-2">{b.latencyMs.toFixed(0)} ms / frame</span>
                        VRU recall {b.vruRecall.toFixed(0)}%
                      </span>
                    )}
                  </button>
                );
              })}
            </div>
          </div>

          {sys?.risk.uses_speed && (
            <>
              <Divider />
              <div className="px-5 py-4">
                <SectionTitle title="Driving speed" hint="The rule-based fallback needs it: the video itself carries no speed." />
                <RangeField label="Approximate speed of the car" value={speed} min={0} max={130} step={5} onChange={setSpeed} format={(v) => `${v} km/h`} />
              </div>
            </>
          )}

          <Divider />
          <div className="px-5 py-4">
            <Button variant="primary" size="lg" icon={Play} className="w-full" disabled={!picked || !!problem || !sys || !chosen} onClick={() => picked && startJob(picked.file, { model: chosen, speed })}>
              Start analysis
            </Button>
            <p className="mt-3 text-center text-[11px] leading-relaxed text-ink-3">
              Processed on this machine. The video is deleted from the server when the analysis ends; the result and one frame are kept in the history.
            </p>
          </div>
        </Card>
      </div>
    </>
  );
}
