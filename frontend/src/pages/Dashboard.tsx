import { AlertTriangle, Clock, Film, Gauge, Play, Route, ScanSearch, ShieldAlert, TriangleAlert } from "lucide-react";
import { useMemo } from "react";
import { Link, useNavigate } from "react-router-dom";
import { ColumnChart, Donut } from "@/components/charts";
import { RiskTimeline } from "@/components/RiskTimeline";
import { ClassIcon, DropHint, dropZoneClass, FramePreview, setPendingFile, Thumb, VideoDrop } from "@/components/shared";
import { Card, CardHeader, Divider, ErrorState, HeaderLink, LevelBadge, LinkButton, Skeleton, Stat } from "@/components/ui";
import { clock, cx, duration, relativeTime } from "@/lib/format";
import { useDocumentTitle } from "@/lib/hooks";
import { LEVELS } from "@/lib/risk";
import type { AnalysisMeta, Frame, RiskLevel } from "@/lib/types";
import { useApp } from "@/state/app";

function aggregate(items: AnalysisMeta[]) {
  const levels: Record<RiskLevel, number> = { low: 0, elevated: 0, high: 0 };
  const users = new Map<string, number>();
  let seconds = 0;
  let events = 0;
  let tracks = 0;
  let peakSum = 0;
  for (const a of items) {
    levels[a.summary.level]++;
    seconds += a.duration ?? 0;
    events += a.summary.n_events;
    tracks += a.tracking?.tracks ?? 0;
    peakSum += a.summary.peak_risk;
    for (const u of a.summary.road_users) if (u.tracks) users.set(u.name, (users.get(u.name) ?? 0) + u.tracks);
  }
  return { levels, seconds, events, tracks, meanPeak: items.length ? peakSum / items.length : 0, users: [...users.entries()].sort((a, b) => b[1] - a[1]) };
}

/** The stored risk curve of an analysis (at most 48 points, each the maximum of its time bucket) as timeline samples. */
function sparkFrames(a: AnalysisMeta): Frame[] {
  const n = a.summary.spark.length;
  return a.summary.spark.map((risk, i) => ({ t: n > 1 ? (i / (n - 1)) * Math.max(0, a.duration - 1 / a.sample_fps) : 0, risk, dets: [], n_vru: 0, reasons: [] }));
}

export default function Dashboard() {
  useDocumentTitle("Dashboard");
  const { history, system } = useApp();
  const navigate = useNavigate();
  const items = history.data ?? [];
  const agg = useMemo(() => aggregate(items), [items]);
  const latest = items[0];
  const limits = system.data?.limits;
  const accept = limits ? limits.video_ext.join(",") + ",video/*" : "video/*";
  const dropSub = limits ? `MP4, MOV, WebM, MKV or AVI · up to ${limits.video_sec} s and ${limits.video_mb} MB` : "MP4, MOV, WebM, MKV or AVI";

  const alerts = useMemo(
    () => items.flatMap((a) => a.summary.events.map((e) => ({ a, e }))).slice(0, 6),
    [items],
  );
  const columns = useMemo(() => [...items.slice(0, 8)].reverse(), [items]);

  const openWith = (f: File) => {
    setPendingFile(f);
    navigate("/analyze");
  };

  if (history.error)
    return (
      <Card>
        <ErrorState message={history.error} onRetry={history.reload} />
      </Card>
    );
  if (history.loading && !history.data)
    return (
      <div className="space-y-4">
        <div className="grid grid-cols-2 gap-4 md:grid-cols-3 xl:grid-cols-6">
          {Array.from({ length: 6 }, (_, i) => (
            <Skeleton key={i} className="h-[84px]" />
          ))}
        </div>
        <Skeleton className="h-80" />
      </div>
    );

  return (
    <div className="space-y-4">
      {/* ------------------------------------------------------------------ key figures */}
      <section aria-label="Key figures" className="grid grid-cols-2 gap-4 md:grid-cols-3 xl:grid-cols-6">
        <Stat label="Videos analysed" value={items.length} sub={latest ? `last ${relativeTime(latest.created_at)}` : "none yet"} icon={Film} />
        <Stat label="Footage analysed" value={duration(agg.seconds)} sub="total duration" icon={Clock} tone="cyan" />
        <Stat label="Average peak score" value={items.length ? agg.meanPeak.toFixed(2) : "—"} sub="predicted, from 0 to 1" icon={Gauge} tone="elevated" />
        <Stat label="High-score videos" value={agg.levels.high} sub={items.length ? `of ${items.length} analysed` : "—"} icon={ShieldAlert} tone="high" />
        <Stat label="High-score moments" value={agg.events} sub="above the reference" icon={AlertTriangle} tone="brand" />
        <Stat label="Road users tracked" value={agg.tracks.toLocaleString()} sub="distinct track ids" icon={Route} tone="low" />
      </section>

      {!latest ? (
        /* ---------------------------------------------------------------- first run */
        <Card className="animate-rise p-5 sm:p-8">
          <div className="mx-auto max-w-2xl text-center">
            <h1 className="text-xl font-semibold text-ink">Analyse your first driving video</h1>
            <p className="mt-1.5 text-[13px] leading-relaxed text-ink-2">
              DriveSight detects and tracks every road user in the video, then predicts, five times a second, whether the driver will brake hard in the next
              two seconds.
            </p>
          </div>
          <VideoDrop onFile={openWith} accept={accept} className="mx-auto mt-6 max-w-2xl">
            {(open, over) => (
              <button type="button" onClick={open} className={cx(dropZoneClass(over), "py-12")}>
                <DropHint over={over} title="Drop a driving video here, or click to choose one" sub={dropSub} />
              </button>
            )}
          </VideoDrop>
          <p className="mt-5 text-center text-xs text-ink-3">
            No video at hand?{" "}
            <Link to="/snapshot" className="font-semibold text-brand hover:underline">
              Try the detector on a photo
            </Link>
          </p>
        </Card>
      ) : (
        <>
          <div className="grid gap-4 xl:grid-cols-12">
            {/* -------------------------------------------------------------- latest analysis */}
            <Card className="animate-rise xl:col-span-5">
              <CardHeader
                title="Latest analysis"
                hint={`${latest.name} · ${relativeTime(latest.created_at)}`}
                action={<HeaderLink to={`/analysis/${latest.id}`}>Open workspace</HeaderLink>}
              />
              <Link to={`/analysis/${latest.id}${latest.thumb_t ? `?t=${latest.thumb_t}` : ""}`} className="group mx-5 block overflow-hidden rounded-lg" aria-label={`Open ${latest.name}`}>
                <FramePreview meta={latest} labels>
                  <span className="absolute right-0 bottom-0 left-0 flex items-center justify-between gap-2 bg-[#0b1626]/75 px-3 py-1.5 text-[11px] font-medium text-white">
                    <span className="flex items-center gap-1.5">
                      <Play className="size-3.5 fill-current" aria-hidden />
                      Frame at {clock(latest.thumb_t ?? latest.summary.peak_t, 1)} · highest risk
                    </span>
                    <span className="num">{clock(latest.duration)}</span>
                  </span>
                </FramePreview>
              </Link>
              <dl className="num mt-3 grid grid-cols-4 divide-x divide-line px-5 pb-4 text-center">
                <div>
                  <dd className="flex justify-center">
                    <LevelBadge level={latest.summary.level} />
                  </dd>
                  <dt className="mt-1 text-[11px] text-ink-3">Score band</dt>
                </div>
                {[
                  ["Peak score", latest.summary.peak_risk.toFixed(2)],
                  ["High-score moments", latest.summary.n_events],
                  ["Tracked", latest.tracking?.tracks ?? "—"],
                ].map(([k, v]) => (
                  <div key={k}>
                    <dd className="text-sm font-semibold text-ink">{v}</dd>
                    <dt className="mt-1 text-[11px] text-ink-3">{k}</dt>
                  </div>
                ))}
              </dl>
            </Card>

            {/* -------------------------------------------------------------- risk over time */}
            <Card className="animate-rise flex flex-col xl:col-span-4">
              <CardHeader title="Predicted risk over time" hint={`Latest analysis · ${latest.method_label}. Dashed line: reference threshold.`} action={<HeaderLink to={`/analytics/${latest.id}`}>Analytics</HeaderLink>} />
              <div className="flex-1 px-2 pb-2">
                <RiskTimeline frames={sparkFrames(latest)} duration={latest.duration} threshold={latest.threshold} events={[]} sampleFps={latest.sample_fps} height={230} />
              </div>
              <Divider />
              <dl className="num grid grid-cols-3 divide-x divide-line px-5 py-3 text-center">
                {[
                  ["Average score", latest.summary.mean_risk.toFixed(2)],
                  ["Time above reference", `${(latest.summary.alert_frac * 100).toFixed(0)}%`],
                  ["Detector", latest.model],
                ].map(([k, v]) => (
                  <div key={k}>
                    <dd className="text-sm font-semibold text-ink">{v}</dd>
                    <dt className="mt-0.5 text-[11px] text-ink-3">{k}</dt>
                  </div>
                ))}
              </dl>
            </Card>

            {/* -------------------------------------------------------------- recent alerts */}
            <Card className="animate-rise xl:col-span-3">
              <CardHeader title="Recent high-score moments" hint="Model predictions, not confirmed incidents." action={<HeaderLink to="/history">View all</HeaderLink>} />
              {alerts.length === 0 ? (
                <p className="px-5 pb-6 text-[13px] leading-relaxed text-ink-3">None so far: no analysed video reached its reference threshold.</p>
              ) : (
                <ul className="divide-y divide-line px-5 pb-2">
                  {alerts.map(({ a, e }) => (
                    <li key={`${a.id}-${e.start}`}>
                      <Link to={`/analysis/${a.id}?t=${e.peak_t}`} className="group flex items-center gap-3 py-2.5">
                        <Thumb meta={a} className="h-9 w-14 rounded-md" />
                        <span className="min-w-0 flex-1">
                          <span className="flex items-center gap-1.5 text-[13px] font-semibold text-ink group-hover:text-brand">
                            <TriangleAlert className="size-3.5 shrink-0 text-high" aria-hidden />
                            <span className="truncate">Score above reference</span>
                          </span>
                          <span className="block truncate text-[11px] text-ink-3">{a.name}</span>
                        </span>
                        <span className="num shrink-0 text-right text-[11px] text-ink-3">
                          <span className="block font-semibold text-ink-2">{clock(e.start, 1)}</span>
                          peak {e.peak.toFixed(2)}
                        </span>
                      </Link>
                    </li>
                  ))}
                </ul>
              )}
            </Card>
          </div>

          <div className="grid gap-4 xl:grid-cols-12">
            {/* -------------------------------------------------------------- peak risk per video */}
            <Card className="xl:col-span-4">
              <CardHeader title="Peak score by video" hint={`Last ${columns.length} analysed, oldest first.`} />
              <div className="px-5 pb-5">
                <ColumnChart
                  items={columns.map((a) => ({ label: a.name.replace(/\.[^.]+$/, ""), value: a.summary.peak_risk, title: `${a.name}: peak ${a.summary.peak_risk.toFixed(2)}` }))}
                  max={Math.max(0.1, ...columns.map((a) => a.summary.peak_risk))}
                  format={(v) => v.toFixed(2)}
                  height={150}
                />
              </div>
            </Card>

            {/* -------------------------------------------------------------- risk mix */}
            <Card className="xl:col-span-3">
              <CardHeader title="Score bands" hint="Analysed videos by highest 1 s average." />
              <div className="flex items-center gap-5 px-5 pb-5">
                <Donut
                  size={124}
                  centre={String(items.length)}
                  sub={items.length === 1 ? "video" : "videos"}
                  parts={(["low", "elevated", "high"] as RiskLevel[]).map((l) => ({ label: LEVELS[l].label, value: agg.levels[l], color: LEVELS[l].css }))}
                />
                <ul className="min-w-0 flex-1 space-y-2.5">
                  {(["high", "elevated", "low"] as RiskLevel[]).map((l) => (
                    <li key={l} className="flex items-center justify-between gap-2 text-[13px]">
                      <span className="flex items-center gap-2 text-ink-2">
                        <span className={cx("size-2 rounded-full", LEVELS[l].bg)} aria-hidden />
                        {LEVELS[l].label}
                      </span>
                      <span className="num font-semibold text-ink">{agg.levels[l]}</span>
                    </li>
                  ))}
                </ul>
              </div>
            </Card>

            {/* -------------------------------------------------------------- objects */}
            <Card className="xl:col-span-5">
              <CardHeader title="Object recognition summary" hint="Distinct tracked objects per class, all analyses." />
              {agg.users.length === 0 ? (
                <p className="px-5 pb-6 text-[13px] text-ink-3">No tracked object yet.</p>
              ) : (
                <ul className="grid grid-cols-3 gap-y-4 px-5 pb-5 sm:grid-cols-5">
                  {agg.users.slice(0, 5).map(([name, n]) => (
                    <li key={name} className="flex flex-col items-center text-center">
                      <ClassIcon name={name} />
                      <span className="num mt-2 text-sm font-bold text-ink">{n.toLocaleString()}</span>
                      <span className="text-[11px] text-ink-3 capitalize">{name}</span>
                    </li>
                  ))}
                </ul>
              )}
            </Card>
          </div>

          <div className="grid gap-4 xl:grid-cols-12">
            {/* -------------------------------------------------------------- archive */}
            <Card className="xl:col-span-8">
              <CardHeader title="Video archive" hint="Reopen a previous analysis." action={<HeaderLink to="/history">View all</HeaderLink>} />
              <ul className="grid grid-cols-2 gap-4 px-5 pb-5 sm:grid-cols-4">
                {items.slice(0, 4).map((a) => (
                  <li key={a.id} className="min-w-0">
                    <Link to={`/analysis/${a.id}`} className="group block">
                      <div className="relative overflow-hidden rounded-lg">
                        <Thumb meta={a} className="aspect-video w-full" />
                        <span className="absolute inset-0 grid place-items-center">
                          <span className="grid size-8 place-items-center rounded-full bg-white/90 text-ink transition-transform group-hover:scale-110">
                            <Play className="size-3.5 translate-x-px fill-current" aria-hidden />
                          </span>
                        </span>
                      </div>
                      <span className="mt-2 block truncate text-xs font-semibold text-ink group-hover:text-brand">{a.name}</span>
                      <span className="num block text-[11px] text-ink-3">
                        {relativeTime(a.created_at)} · {clock(a.duration)}
                      </span>
                    </Link>
                  </li>
                ))}
              </ul>
            </Card>

            {/* -------------------------------------------------------------- new analysis */}
            <Card className="flex flex-col xl:col-span-4">
              <CardHeader title="New analysis" action={<LinkButton to="/analyze" size="sm" variant="primary" icon={ScanSearch}>Open</LinkButton>} />
              <VideoDrop onFile={openWith} accept={accept} className="flex flex-1 px-5 pb-5">
                {(open, over) => (
                  <button type="button" onClick={open} className={cx(dropZoneClass(over), "min-h-32 flex-1 py-5")}>
                    <DropHint compact over={over} title="Drop a driving video" sub={dropSub} />
                  </button>
                )}
              </VideoDrop>
            </Card>
          </div>
        </>
      )}
    </div>
  );
}
