import { ArrowLeft, BarChart3, Download, RotateCcw, SlidersHorizontal, Trash2 } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { Link, useNavigate, useParams, useSearchParams } from "react-router-dom";
import { RiskGauge } from "@/components/charts";
import { RiskTimeline, TimelineLegend } from "@/components/RiskTimeline";
import { nameOf, ScoreNote, scorerOf, useAnalysis } from "@/components/shared";
import { Badge, Button, Card, Chip, Divider, ErrorState, KeyValue, LevelBadge, LinkButton, Note, RangeField, Spinner } from "@/components/ui";
import { isShown, usePlayback, VideoStage, type OverlayOptions } from "@/components/VideoStage";
import { api } from "@/lib/api";
import { cap, classColor, clock, cx, dateTime, duration as fmtDuration, pct, plural, VRU } from "@/lib/format";
import { useDocumentTitle } from "@/lib/hooks";
import { frameIndexAt, LEVELS, levelOf, riskStats } from "@/lib/risk";
import type { AnalysisResult } from "@/lib/types";
import { useApp } from "@/state/app";

export function downloadJson(result: AnalysisResult, name: string) {
  const blob = new Blob([JSON.stringify(result, null, 1)], { type: "application/json" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `${name.replace(/\.[^.]+$/, "")}.drivesight.json`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}

export default function Workspace() {
  const { id } = useParams();
  const { result, error, loading } = useAnalysis(id);
  useDocumentTitle(result ? nameOf(result) : "Analysis");
  if (loading) return <Spinner label="Loading the analysis…" />;
  if (error || !result || !id)
    return (
      <Card>
        <ErrorState message={error ?? "Analysis not found."} />
        <div className="pb-8 text-center">
          <LinkButton to="/history" icon={ArrowLeft}>
            Back to the history
          </LinkButton>
        </div>
      </Card>
    );
  return <WorkspaceView key={id} id={id} result={result} />;
}

function SectionTitle({ title, hint }: { title: string; hint?: string }) {
  return (
    <div className="mb-3 flex items-baseline justify-between gap-3">
      <h2 className="text-sm font-semibold text-ink">{title}</h2>
      {hint && <span className="num truncate text-xs text-ink-3">{hint}</span>}
    </div>
  );
}

function WorkspaceView({ id, result }: { id: string; result: AnalysisResult }) {
  const { videoUrl, attachVideo, forgetResult, history } = useApp();
  const navigate = useNavigate();
  const url = videoUrl(id);
  const playback = usePlayback(result.duration, url);
  const [threshold, setThreshold] = useState(result.threshold);
  // ?t=12.4 opens the workspace at that moment (links from the dashboard and the analytics page)
  const [params] = useSearchParams();
  const startAt = Number(params.get("t"));
  const { seek } = playback;
  useEffect(() => {
    if (Number.isFinite(startAt) && startAt > 0) seek(startAt);
  }, [startAt, seek]);
  const [highlight, setHighlight] = useState<number | null>(null);
  const [confirmDelete, setConfirmDelete] = useState(false);
  const [deleting, setDeleting] = useState(false);
  const [deleteError, setDeleteError] = useState<string | null>(null);
  const [filters, setFilters] = useState(false);
  const [overlay, setOverlay] = useState<OverlayOptions>({
    boxes: true, labels: true, ids: true, confidence: true, corridor: false, vruOnly: false, confVru: 0.15, confOther: 0.25, hidden: new Set(),
  });
  const set = <K extends keyof OverlayOptions>(k: K, v: OverlayOptions[K]) => setOverlay((o) => ({ ...o, [k]: v }));

  const { frames, sample_fps: fps } = result;
  const stats = useMemo(() => riskStats(frames, threshold, fps), [frames, threshold, fps]);
  const idx = frameIndexAt(frames, playback.time, fps);
  const frame = frames[idx];
  const shown = useMemo(() => (frame ? frame.dets.filter((d) => isShown(d, overlay)).sort((a, b) => b.conf - a.conf) : []), [frame, overlay]);
  const classes = useMemo(() => {
    const seen = new Set<string>();
    for (const f of frames) for (const d of f.dets) seen.add(d.name);
    return [...seen].sort((a, b) => Number(VRU.has(b)) - Number(VRU.has(a)) || a.localeCompare(b));
  }, [frames]);
  const tracked = result.tracking !== null;
  const name = nameOf(result);
  const stored = !!result.meta;
  const scorer = scorerOf(result);
  const sliderMax = Math.min(1, Math.max(0.6, Math.ceil(Math.max(stats.peak, result.threshold) * 12) / 10));
  const users = result.meta?.summary.road_users ?? [];

  const remove = async () => {
    setDeleting(true);
    setDeleteError(null);
    try {
      await api.deleteAnalysis(id);
      forgetResult(id);
      history.reload();
      navigate("/history");
    } catch (e) {
      setDeleteError(e instanceof Error ? e.message : String(e));
      setDeleting(false);
    }
  };

  return (
    <div className="space-y-4">
      {/* ------------------------------------------------------------------ header */}
      <div className="flex flex-wrap items-end justify-between gap-x-6 gap-y-3">
        <div className="min-w-0">
          <Link to="/history" className="inline-flex items-center gap-1 text-xs font-medium text-ink-2 hover:text-brand">
            <ArrowLeft className="size-3.5" aria-hidden />
            Analysis history
          </Link>
          <h1 className="mt-1 truncate text-xl font-semibold text-ink" title={name}>
            {name}
          </h1>
          <div className="mt-1.5 flex flex-wrap items-center gap-x-2.5 gap-y-1.5">
            <LevelBadge level={stats.level} size="lg" />
            <span className="num text-xs text-ink-2">
              {result.meta ? dateTime(result.meta.created_at) : "not stored"} · {clock(result.duration)} · {result.width}×{result.height} · {result.model}
              {tracked ? " + ByteTrack" : ""}
            </span>
            <Badge tone={scorer.fallback ? "elevated" : "brand"}>{scorer.short}</Badge>
          </div>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <LinkButton to={`/analytics/${id}`} variant="primary" icon={BarChart3}>
            Risk analytics
          </LinkButton>
          <Button icon={Download} onClick={() => downloadJson(result, name)}>
            Export JSON
          </Button>
          {stored &&
            (confirmDelete ? (
              <>
                <Button variant="danger" icon={Trash2} busy={deleting} onClick={remove}>
                  Confirm delete
                </Button>
                <Button variant="ghost" onClick={() => setConfirmDelete(false)}>
                  Keep
                </Button>
              </>
            ) : (
              <Button variant="ghost" icon={Trash2} onClick={() => setConfirmDelete(true)}>
                Delete
              </Button>
            ))}
        </div>
      </div>
      {deleteError && <Note tone="warn">Could not delete: {deleteError}</Note>}
      {result.history_error && <Note tone="warn">This analysis could not be written to the history ({result.history_error}). It stays available until you reload the page.</Note>}

      <div className="grid items-start gap-4 xl:grid-cols-[minmax(0,1fr)_340px]">
        <div className="min-w-0 space-y-4">
          {/* ---------------------------------------------------------------- player: video, display options, timeline */}
          <Card className="overflow-hidden">
            <VideoStage
              result={result}
              videoUrl={url}
              playback={playback}
              overlay={overlay}
              threshold={threshold}
              highlightId={highlight}
              onAttachVideo={(f) => attachVideo(id, f)}
              videoNote={url ? "This browser cannot play the file's codec. The boxes are the real detections of this analysis." : undefined}
            />

            <div className="flex flex-wrap items-center gap-1.5 px-4 py-3">
              <Chip on={overlay.boxes} onClick={() => set("boxes", !overlay.boxes)}>
                Boxes
              </Chip>
              <Chip on={overlay.labels && overlay.boxes} disabled={!overlay.boxes} onClick={() => set("labels", !overlay.labels)}>
                Labels
              </Chip>
              <Chip on={overlay.confidence && overlay.labels && overlay.boxes} disabled={!overlay.boxes || !overlay.labels} onClick={() => set("confidence", !overlay.confidence)}>
                Confidence
              </Chip>
              <Chip on={overlay.ids && tracked && overlay.labels && overlay.boxes} disabled={!tracked || !overlay.boxes || !overlay.labels} onClick={() => set("ids", !overlay.ids)}>
                {tracked ? "Track IDs" : "Track IDs (none)"}
              </Chip>
              <Chip on={overlay.vruOnly} onClick={() => set("vruOnly", !overlay.vruOnly)}>
                Vulnerable only
              </Chip>
              <Chip on={overlay.corridor} onClick={() => set("corridor", !overlay.corridor)}>
                Path corridor
              </Chip>
              <Button size="sm" variant="ghost" icon={SlidersHorizontal} className="ml-auto" aria-expanded={filters} onClick={() => setFilters((v) => !v)}>
                Filters
              </Button>
            </div>
            {filters && (
              <div className="grid gap-x-8 gap-y-3 border-t border-line px-4 py-3.5 md:grid-cols-[1fr_1fr_1.4fr]">
                <RangeField label="Min. confidence, vulnerable" value={overlay.confVru} min={0.15} max={0.95} step={0.05} onChange={(v) => set("confVru", v)} format={(v) => pct(v)} />
                <RangeField label="Min. confidence, others" value={overlay.confOther} min={0.15} max={0.95} step={0.05} onChange={(v) => set("confOther", v)} format={(v) => pct(v)} />
                <div>
                  <span className="text-[13px] text-ink-2">Classes shown</span>
                  <div className="mt-1.5 flex flex-wrap gap-1.5">
                    {classes.map((c) => {
                      const on = !overlay.hidden.has(c);
                      return (
                        <Chip
                          key={c}
                          on={on}
                          swatch={classColor(c)}
                          onClick={() => {
                            const h = new Set(overlay.hidden);
                            if (on) h.add(c);
                            else h.delete(c);
                            set("hidden", h);
                          }}
                        >
                          {cap(c)}
                        </Chip>
                      );
                    })}
                  </div>
                </div>
              </div>
            )}

            <Divider />
            <div className="px-4 pt-3.5">
              <SectionTitle title="Predicted risk over time" hint="Click or drag to move through the video" />
            </div>
            <div className="px-1 sm:px-2">
              <RiskTimeline frames={frames} duration={result.duration} threshold={threshold} events={stats.events} time={playback.time} onSeek={playback.seek} sampleFps={fps} height={180} />
            </div>
            <div className="flex flex-wrap items-end justify-between gap-x-8 gap-y-3 px-4 pt-1 pb-4">
              <TimelineLegend />
              <div className="flex w-full items-end gap-1 sm:w-64">
                <div className="flex-1">
                  <RangeField label="Reference threshold" value={threshold} min={0.02} max={sliderMax} step={0.01} onChange={setThreshold} format={(v) => v.toFixed(2)} />
                </div>
                <Button size="sm" variant="ghost" icon={RotateCcw} disabled={threshold === result.threshold} onClick={() => setThreshold(result.threshold)} title={`Back to the default (${result.threshold.toFixed(2)})`} aria-label="Reset the threshold" />
              </div>
            </div>
          </Card>

          {/* ---------------------------------------------------------------- summary and road users */}
          <Card className="grid lg:grid-cols-2 lg:divide-x lg:divide-line">
            <div className="px-5 py-4">
              <SectionTitle title="Analysis summary" />
              <KeyValue label="Score band (highest 1 s average)">
                <LevelBadge level={stats.level} />
              </KeyValue>
              <KeyValue label="Peak score">
                <button type="button" className="font-semibold text-brand hover:underline" onClick={() => playback.seek(stats.peakT)}>
                  {stats.peak.toFixed(2)} at {clock(stats.peakT, 1)}
                </button>
              </KeyValue>
              <KeyValue label="Average score">{stats.mean.toFixed(2)}</KeyValue>
              <KeyValue label="Time at or above the reference">
                {pct(stats.alertFrac)} · {fmtDuration((stats.alertFrac * frames.length) / fps)}
              </KeyValue>
              <KeyValue label="Moments above the reference">{stats.events.length}</KeyValue>
              <KeyValue label="Road users tracked">{result.tracking ? `${result.tracking.tracks} · median ${result.tracking.median_len_sec} s in view` : "tracking did not run"}</KeyValue>
              <KeyValue label="Samples analysed">
                {frames.length} at {fps} Hz
              </KeyValue>
              {result.uses_speed && <KeyValue label="Speed entered">{result.speed_kmh} km/h</KeyValue>}
              <KeyValue label="Processing time">{fmtDuration(result.ms / 1000)}</KeyValue>
              <KeyValue label="Scored by">{scorer.short}</KeyValue>
              {scorer.model && (
                <>
                  <KeyValue label="Algorithm">
                    {scorer.model.algorithm}
                    {scorer.model.n_features ? ` · ${scorer.model.n_features} features` : ""}
                  </KeyValue>
                  <KeyValue label="Prediction target">{scorer.model.target}</KeyValue>
                  <KeyValue label="Model file">
                    <span title={scorer.model.sha256 ?? undefined}>
                      {scorer.model.file}
                      {scorer.model.sha256 && ` · ${scorer.model.sha256.slice(0, 12)}…`}
                    </span>
                  </KeyValue>
                </>
              )}
              <p className="mt-3 text-xs leading-relaxed text-ink-3">{scorer.long}</p>
              {result.detector_enforced && (
                <p className="mt-2 text-xs leading-relaxed text-ink-3">
                  {result.requested_model} was requested; {result.model} was used because the vision model was trained on its detections.
                </p>
              )}
            </div>

            <div className="border-t border-line px-5 py-4 lg:border-t-0">
              <SectionTitle title="Detected road users" />
              {users.length ? (
                <table className="w-full text-[13px]">
                  <thead>
                    <tr className="text-left text-[11px] text-ink-3">
                      <th className="pb-1.5 font-medium">Class</th>
                      {tracked && <th className="pb-1.5 text-right font-medium">Tracked</th>}
                      <th className="pb-1.5 text-right font-medium">Max / frame</th>
                      <th className="pb-1.5 text-right font-medium">Detections</th>
                    </tr>
                  </thead>
                  <tbody className="num">
                    {users.map((u) => (
                      <tr key={u.name} className="border-t border-line">
                        <td className="py-2">
                          <span className="flex items-center gap-2 text-ink">
                            <span className="size-2 rounded-full" style={{ background: classColor(u.name) }} aria-hidden />
                            {cap(u.name)}
                            {u.vru && <span className="text-[10px] font-semibold text-high">VRU</span>}
                          </span>
                        </td>
                        {tracked && <td className="py-2 text-right font-semibold text-ink">{u.tracks ?? "—"}</td>}
                        <td className="py-2 text-right text-ink-2">{u.peak}</td>
                        <td className="py-2 text-right text-ink-2">{u.detections.toLocaleString()}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              ) : (
                <p className="py-4 text-[13px] text-ink-3">No road user was detected above the confidence thresholds.</p>
              )}
              <p className="mt-3 text-[11px] leading-relaxed text-ink-3">
                Counted at the default thresholds (vulnerable road users 15 %, others 25 %). VRU: pedestrian, rider, motorcycle, bicycle.
                {tracked && " A track starts only from a detection of 50 % confidence or more, so a class can be detected yet show 0 tracked."}
              </p>
            </div>
          </Card>
        </div>

        {/* ------------------------------------------------------------------ side panel: one panel, three parts */}
        <Card>
          <div className="px-5 pt-4 pb-4">
            <SectionTitle title="Predicted risk at this moment" hint={clock(frame?.t ?? 0, 1)} />
            <RiskGauge value={frame?.risk ?? 0} threshold={threshold} max={sliderMax} size={190} label={frame ? LEVELS[levelOf(frame.risk, threshold)].label : undefined} caption={`reference ${threshold.toFixed(2)}`} />
            {frame?.sees && (
              <dl className="num mt-4 grid grid-cols-4 divide-x divide-line text-center" title="“Contact” is an image-space estimate from how fast a box grows, not a measured distance.">
                {[
                  ["Tracked", frame.sees.tracked],
                  ["In path", frame.sees.in_path],
                  ["VRU near", frame.sees.vru_near],
                  ["Contact", frame.sees.min_ttc === null ? "—" : `${frame.sees.min_ttc.toFixed(1)} s`],
                ].map(([k, v]) => (
                  <div key={k}>
                    <dd className="text-sm font-semibold text-ink">{v}</dd>
                    <dt className="mt-0.5 text-[11px] text-ink-3">{k}</dt>
                  </div>
                ))}
              </dl>
            )}
            <ScoreNote result={result} className="mt-4" />
          </div>
          <Divider />

          <div className="pt-4 pb-2">
            <div className="px-5">
              <SectionTitle title="In this frame" hint={plural(shown.length, "object")} />
            </div>
            <ul className="max-h-60 overflow-y-auto px-2" onMouseLeave={() => setHighlight(null)}>
              {shown.length === 0 && <li className="px-3 pb-3 text-[13px] text-ink-3">Nothing above the confidence thresholds.</li>}
              {shown.map((d, i) => (
                <li
                  key={`${d.id ?? "u"}-${i}`}
                  onMouseEnter={() => setHighlight(d.id ?? null)}
                  className={cx("flex items-center gap-2.5 rounded-md px-3 py-1.5 text-[13px]", d.id !== undefined && highlight === d.id && "bg-subtle")}
                >
                  <span className="size-2 shrink-0 rounded-full" style={{ background: classColor(d.name) }} aria-hidden />
                  <span className="min-w-0 flex-1 truncate text-ink">
                    {cap(d.name)}
                    {d.id !== undefined && <span className="num ml-1.5 text-xs text-ink-3">#{d.id}</span>}
                  </span>
                  {d.inpath && <span className="shrink-0 text-[11px] font-semibold text-brand">in path</span>}
                  {d.ttc !== undefined && d.ttc < 3 && <span className="num shrink-0 text-[11px] font-semibold text-high">{d.ttc.toFixed(1)} s</span>}
                  <span className="num w-9 shrink-0 text-right text-xs text-ink-2">{Math.round(d.conf * 100)}%</span>
                </li>
              ))}
            </ul>
          </div>
          <Divider />

          <div className="pt-4 pb-2">
            <div className="px-5">
              <SectionTitle title="Highest-score moments" hint={`${stats.events.length} at this threshold`} />
            </div>
            <ul className="max-h-80 divide-y divide-line overflow-y-auto px-5">
              {stats.events.length === 0 && <li className="pb-3 text-[13px] leading-relaxed text-ink-3">No moment reaches this threshold. Lower it to list the highest-scoring moments.</li>}
              {stats.events.map((e, i) => {
                const active = playback.time >= e.start - 0.01 && playback.time <= e.end + 1 / fps;
                return (
                  <li key={e.start}>
                    <button type="button" onClick={() => playback.seek(e.peak_t)} className="group flex w-full items-start gap-3 py-2.5 text-left">
                      <span className={cx("num grid size-6 shrink-0 place-items-center rounded-full text-[11px] font-bold", active ? "bg-high text-white" : "bg-high/10 text-high")}>{i + 1}</span>
                      <span className="min-w-0 flex-1">
                        <span className="num flex items-baseline justify-between gap-2 text-[13px] font-semibold text-ink group-hover:text-brand">
                          <span>
                            {clock(e.start, 1)} – {clock(e.end + 1 / fps, 1)}
                          </span>
                          <span className="text-xs text-high">peak {e.peak.toFixed(2)}</span>
                        </span>
                      </span>
                    </button>
                  </li>
                );
              })}
            </ul>
          </div>
        </Card>
      </div>
    </div>
  );
}
