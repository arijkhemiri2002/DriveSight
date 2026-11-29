import { AlertTriangle, ArrowRight, BarChart3, Gauge, Lightbulb, PlayCircle, ScanSearch, ShieldAlert, Timer, TrendingUp, Users } from "lucide-react";
import { useMemo, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { BarRow, Histogram, LevelBar, RiskGauge } from "@/components/charts";
import { RiskTimeline, TimelineLegend } from "@/components/RiskTimeline";
import { nameOf, useAnalysis } from "@/components/shared";
import { Card, CardHeader, Divider, EmptyState, ErrorState, LevelBadge, LinkButton, PageHeader, RangeField, Spinner, Stat } from "@/components/ui";
import { classColor, clock, cx, duration as fmtDuration, pct, plural, relativeTime } from "@/lib/format";
import { useDocumentTitle } from "@/lib/hooks";
import { LEVELS, riskStats, type RiskStats } from "@/lib/risk";
import type { AnalysisResult, Frame } from "@/lib/types";
import { useApp } from "@/state/app";

export default function Analytics() {
  useDocumentTitle("Risk analytics");
  const { id: routeId } = useParams();
  const { history } = useApp();
  const navigate = useNavigate();
  const items = history.data ?? [];
  const id = routeId ?? items[0]?.id;
  const { result, error, loading } = useAnalysis(id);

  const picker = items.length > 0 && (
    <label className="flex items-center gap-2 text-xs text-ink-2">
      <span className="shrink-0">Analysis</span>
      <select
        value={id ?? ""}
        onChange={(e) => navigate(`/analytics/${e.target.value}`)}
        className="h-9 max-w-[min(60vw,320px)] min-w-0 truncate rounded-lg bg-surface px-3 text-[13px] font-medium text-ink"
      >
        {routeId && !items.some((a) => a.id === routeId) && <option value={routeId}>Current analysis</option>}
        {items.map((a) => (
          <option key={a.id} value={a.id}>
            {a.name} — {relativeTime(a.created_at)}
          </option>
        ))}
      </select>
    </label>
  );

  return (
    <>
      <PageHeader
        title="Risk analytics"
        subtitle={result ? `${nameOf(result)} — level, distribution, dangerous moments and what was on the road.` : "How the risk score behaves across one video."}
        actions={
          <>
            {picker}
            {id && result && (
              <LinkButton to={`/analysis/${id}`} variant="primary" icon={PlayCircle}>
                Open in workspace
              </LinkButton>
            )}
          </>
        }
      />
      {!id && history.loading && <Spinner label="Loading the history…" />}
      {!id && !history.loading && (
        <Card>
          {history.error ? (
            <ErrorState message={history.error} onRetry={history.reload} />
          ) : (
            <EmptyState icon={BarChart3} title="Nothing to analyse yet" action={<LinkButton to="/analyze" variant="primary" icon={ScanSearch}>Analyse a video</LinkButton>}>
              Risk analytics are computed from a finished video analysis. Analyse a video first and it will open here.
            </EmptyState>
          )}
        </Card>
      )}
      {id && loading && <Spinner label="Loading the analysis…" />}
      {id && error && (
        <Card>
          <ErrorState message={error} />
        </Card>
      )}
      {id && result && <AnalyticsView key={id} id={id} result={result} />}
    </>
  );
}

/** Sentences built from the numbers of this analysis. Each one states a measured fact. */
function insights(result: AnalysisResult, s: RiskStats): { tone: "high" | "elevated" | "low" | "brand"; text: string }[] {
  const out: { tone: "high" | "elevated" | "low" | "brand"; text: string }[] = [];
  const { frames, sample_fps: fps } = result;
  const secs = (n: number) => fmtDuration(n / fps);
  if (s.events.length) {
    const longest = s.events.reduce((a, b) => (b.duration > a.duration ? b : a));
    out.push({
      tone: "high",
      text: `The score reached the reference threshold in ${plural(s.events.length, "moment")}, for ${secs(s.alertFrac * frames.length)} in total (${pct(s.alertFrac)} of the video). The longest starts at ${clock(longest.start, 1)} and lasts ${fmtDuration(longest.duration)}.`,
    });
  } else {
    out.push({ tone: "low", text: `The score never reached the reference threshold of ${s.threshold.toFixed(2)}. Its highest value was ${s.peak.toFixed(2)} at ${clock(s.peakT, 1)}.` });
  }
  const vruFrames = frames.filter((f) => f.n_vru > 0).length;
  if (vruFrames) {
    const maxVru = Math.max(...frames.map((f) => f.n_vru));
    out.push({ tone: "elevated", text: `A vulnerable road user was in view for ${pct(vruFrames / frames.length)} of the video, with up to ${maxVru} at the same time.` });
  } else out.push({ tone: "low", text: "No vulnerable road user (pedestrian, rider, motorcycle, bicycle) was detected in this video." });
  const withVru = frames.filter((f) => f.n_vru > 0);
  const without = frames.filter((f) => f.n_vru === 0);
  if (withVru.length >= 5 && without.length >= 5) {
    const mean = (a: Frame[]) => a.reduce((x, f) => x + f.risk, 0) / a.length;
    out.push({ tone: "brand", text: `Average score with a vulnerable road user in view: ${mean(withVru).toFixed(2)}; without: ${mean(without).toFixed(2)}.` });
  }
  const ttc = frames.map((f) => f.sees?.min_ttc).filter((v): v is number => typeof v === "number");
  if (ttc.length) out.push({ tone: "brand", text: `Shortest contact-time estimate near the path: ${Math.min(...ttc).toFixed(1)} s (image-space proxy from box growth, not a measured distance).` });
  if (result.tracking) out.push({ tone: "brand", text: `${plural(result.tracking.tracks, "road user")} tracked by ByteTrack, staying in view for a median of ${result.tracking.median_len_sec} s.` });
  return out;
}

function AnalyticsView({ id, result }: { id: string; result: AnalysisResult }) {
  const { frames, sample_fps: fps } = result;
  const [threshold, setThreshold] = useState(result.threshold);
  const stats = useMemo(() => riskStats(frames, threshold, fps), [frames, threshold, fps]);
  const facts = useMemo(() => insights(result, stats), [result, stats]);
  const axisMax = Math.min(1, Math.max(0.5, Math.ceil(Math.max(stats.peak, threshold) * 11) / 10));
  const sliderMax = Math.min(1, Math.max(0.6, Math.ceil(Math.max(stats.peak, result.threshold) * 12) / 10));

  const moments = useMemo(() => {
    // the five highest local maxima, at least 1 s apart
    const order = frames.map((_, i) => i).sort((a, b) => frames[b].risk - frames[a].risk);
    const picked: number[] = [];
    for (const i of order) {
      if (picked.length >= 5) break;
      if (picked.every((p) => Math.abs(frames[p].t - frames[i].t) >= 1)) picked.push(i);
    }
    return picked.map((i) => frames[i]);
  }, [frames]);

  const users = result.meta?.summary.road_users ?? [];
  const usersMax = Math.max(1, ...users.map((u) => u.tracks ?? u.peak));
  const toneClass = { high: "bg-high/10 text-high", elevated: "bg-elevated/14 text-elevated", low: "bg-low/12 text-low", brand: "bg-brand/10 text-brand" };

  return (
    <div className="space-y-4">
      <section aria-label="Key figures" className="grid grid-cols-2 gap-4 xl:grid-cols-4">
        <Stat label="Peak risk score" value={stats.peak.toFixed(2)} sub={`at ${clock(stats.peakT, 1)}`} icon={TrendingUp} tone={stats.level === "high" ? "high" : stats.level === "elevated" ? "elevated" : "low"} />
        <Stat label="Average risk score" value={stats.mean.toFixed(2)} sub={`${frames.length} samples`} icon={Gauge} />
        <Stat label="Time above the reference" value={pct(stats.alertFrac)} sub={fmtDuration((stats.alertFrac * frames.length) / fps)} icon={Timer} tone="elevated" />
        <Stat label="Moments above the reference" value={stats.events.length} sub={`threshold ${threshold.toFixed(2)}`} icon={ShieldAlert} tone="high" />
      </section>

      <div className="grid gap-4 xl:grid-cols-3">
        {/* ------------------------------------------------------------------ classification */}
        <Card>
          <CardHeader title="Score band" hint="From the highest 1 s average of the predicted score." icon={ShieldAlert} />
          <div className="px-5 pb-5">
            <RiskGauge value={stats.peakSmoothed} threshold={threshold} max={sliderMax} label="highest 1 s average" caption={`reference ${threshold.toFixed(2)}`} />
            <div className="mt-4 flex justify-center">
              <LevelBadge level={stats.level} size="lg" />
            </div>
            <p className="mt-3 text-center text-xs leading-relaxed text-ink-2">{LEVELS[stats.level].blurb}</p>
            <Divider className="my-4" />
            <div>
              <RangeField
                label="Reference threshold"
                value={threshold}
                min={0.02}
                max={sliderMax}
                step={0.01}
                onChange={setThreshold}
                format={(v) => v.toFixed(2)}
                hint={threshold === result.threshold ? "Value stored with the scorer. Move it to see how the band changes. It is not a validated alarm level." : `Stored value: ${result.threshold.toFixed(2)}.`}
              />
            </div>
          </div>
        </Card>

        {/* ------------------------------------------------------------------ evolution */}
        <Card className="xl:col-span-2">
          <CardHeader title="Risk evolution" hint="Per-sample score with its 1 s average." icon={TrendingUp} />
          <div className="px-3 sm:px-4">
            <RiskTimeline frames={frames} duration={result.duration} threshold={threshold} events={stats.events} smoothed={stats.smoothed} sampleFps={fps} height={250} />
          </div>
          <div className="px-5 pt-2 pb-4">
            <TimelineLegend smoothed />
          </div>
          <Divider />
          <div className="px-5 py-4">
            <div className="mb-2.5 text-xs font-medium text-ink-2">Share of the video in each level</div>
            <LevelBar shares={stats.shares} />
          </div>
        </Card>
      </div>

      <div className="grid gap-4 xl:grid-cols-3">
        {/* ------------------------------------------------------------------ insights */}
        <Card className="xl:col-span-2">
          <CardHeader title="Analysis insights" hint="Facts measured on this video. Nothing here is estimated beyond the model output." icon={Lightbulb} />
          <ul className="divide-y divide-line px-5 pb-2">
            {facts.map((f, i) => (
              <li key={i} className="flex gap-3 py-3">
                <span className={cx("num grid size-6 shrink-0 place-items-center rounded-full text-[11px] font-bold", toneClass[f.tone])}>{i + 1}</span>
                <p className="text-[13px] leading-relaxed text-ink">{f.text}</p>
              </li>
            ))}
          </ul>
        </Card>

        {/* ------------------------------------------------------------------ distribution */}
        <Card>
          <CardHeader title="Score distribution" hint="How often each score value occurs." icon={BarChart3} />
          <div className="px-5 pb-5">
            <Histogram values={frames.map((f) => f.risk)} threshold={threshold} max={axisMax} />
            <p className="mt-3 text-[11px] leading-relaxed text-ink-3">Each bar counts the samples whose score falls in that range. Colours follow the risk levels.</p>
          </div>
        </Card>
      </div>

      {/* ------------------------------------------------------------------ dangerous moments */}
      <Card>
        <CardHeader title="Highest-score moments" hint="The five highest predicted scores, at least one second apart. A high score is a prediction, not an observed danger." icon={AlertTriangle} />
        <div className="overflow-x-auto px-5 pb-5">
          <table className="w-full min-w-[520px] text-[13px]">
            <thead>
              <tr className="text-left text-[11px] text-ink-3">
                <th className="pb-2 pr-4 font-medium">Time</th>
                <th className="pb-2 pr-4 font-medium">Score</th>
                <th className="pb-2 font-medium">Level</th>
                <th className="pb-2 text-right font-medium">VRU</th>
                <th className="pb-2" />
              </tr>
            </thead>
            <tbody>
              {moments.map((f) => {
                const lvl = f.risk >= threshold ? "high" : f.risk >= 0.6 * threshold ? "elevated" : "low";
                return (
                  <tr key={f.t} className="border-t border-line">
                    <td className="num py-2.5 pr-4 font-semibold text-ink">{clock(f.t, 1)}</td>
                    <td className="num py-2.5 pr-4">
                      <span className="flex items-center gap-2">
                        <span className="font-semibold text-ink">{f.risk.toFixed(2)}</span>
                        <span className="h-1 w-16 overflow-hidden rounded-full bg-line">
                          <span className="block h-full rounded-full" style={{ width: `${Math.min(100, (f.risk / axisMax) * 100)}%`, background: LEVELS[lvl].css }} />
                        </span>
                      </span>
                    </td>
                    <td className="py-2.5 pr-4">
                      <LevelBadge level={lvl} />
                    </td>
                    <td className="num py-2.5 text-right text-ink-2">{f.n_vru}</td>
                    <td className="py-2.5 pl-5 text-right">
                      <Link to={`/analysis/${id}?t=${f.t}`} className="inline-flex items-center gap-1 text-xs font-semibold text-brand hover:underline" title="Open the workspace at this moment">
                        View <ArrowRight className="size-3" aria-hidden />
                      </Link>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </Card>

      {/* ------------------------------------------------------------------ road users */}
      <Card>
        <CardHeader
          title="Detected road users"
          hint={result.tracking ? "Distinct tracked objects per class (ByteTrack), with the most seen in one frame." : "Most objects seen in one frame, per class."}
          icon={Users}
        />
        <div className="grid gap-x-10 px-5 pb-5 sm:grid-cols-2 xl:grid-cols-3">
          {users.length === 0 && <p className="py-6 text-sm text-ink-3 sm:col-span-2 xl:col-span-3">No road user was detected above the confidence thresholds.</p>}
          {users.map((u) => (
            <BarRow
              key={u.name}
              label={u.name}
              value={u.tracks ?? u.peak}
              max={usersMax}
              display={u.tracks === null ? `${u.peak} max` : u.tracks > 0 ? `${u.tracks} tracked` : "not tracked"}
              sub={u.tracks !== null ? `max ${u.peak} / frame` : undefined}
              color={classColor(u.name)}
              swatch
            />
          ))}
        </div>
        {result.tracking && users.some((u) => u.tracks === 0) && (
          <p className="px-5 pb-4 text-[11px] leading-relaxed text-ink-3">
            “Not tracked”: the class was detected, but never with the 50 % confidence the tracker needs to start a track.
          </p>
        )}
      </Card>
    </div>
  );
}
