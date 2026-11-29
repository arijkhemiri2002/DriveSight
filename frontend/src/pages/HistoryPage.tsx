import { ArrowDownUp, BarChart3, CheckCircle2, History, LayoutGrid, List, ScanSearch, Search, Trash2 } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { Sparkline } from "@/components/charts";
import { Thumb } from "@/components/shared";
import { Badge, Button, Card, EmptyState, ErrorState, IconButton, LevelBadge, LinkButton, Note, PageHeader, Segmented, Skeleton } from "@/components/ui";
import { api } from "@/lib/api";
import { bytes, clock, cx, dateTime, plural, relativeTime } from "@/lib/format";
import { useDocumentTitle, useLocalStorage, useMediaQuery } from "@/lib/hooks";
import { LEVELS } from "@/lib/risk";
import type { AnalysisMeta, RiskLevel } from "@/lib/types";
import { useApp } from "@/state/app";

type Sort = "newest" | "oldest" | "risk" | "name";
const SORTS: Record<Sort, { label: string; fn: (a: AnalysisMeta, b: AnalysisMeta) => number }> = {
  newest: { label: "Newest first", fn: (a, b) => b.created_at.localeCompare(a.created_at) },
  oldest: { label: "Oldest first", fn: (a, b) => a.created_at.localeCompare(b.created_at) },
  risk: { label: "Highest peak risk", fn: (a, b) => b.summary.peak_risk - a.summary.peak_risk },
  name: { label: "Name", fn: (a, b) => a.name.localeCompare(b.name) },
};

export default function HistoryPage() {
  useDocumentTitle("Analysis history");
  const { history, forgetResult, system } = useApp();
  // the search box of the top bar opens this page with ?q=...
  const [params] = useSearchParams();
  const fromUrl = params.get("q") ?? "";
  const [query, setQuery] = useState(fromUrl);
  useEffect(() => setQuery(fromUrl), [fromUrl]);
  const [level, setLevel] = useState<RiskLevel | "all">("all");
  const [sort, setSort] = useState<Sort>("newest");
  const [savedView, setView] = useLocalStorage<"list" | "grid">("drivesight.historyView", "list");
  const narrow = useMediaQuery("(max-width: 767px)");
  const view = narrow ? "grid" : savedView;
  const [confirm, setConfirm] = useState<string | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const items = history.data ?? [];

  const shown = useMemo(() => {
    const q = query.trim().toLowerCase();
    return items
      .filter((a) => (level === "all" || a.summary.level === level) && (!q || a.name.toLowerCase().includes(q) || a.model.toLowerCase().includes(q)))
      .sort(SORTS[sort].fn);
  }, [items, query, level, sort]);

  const remove = async (id: string) => {
    setBusy(id);
    setError(null);
    try {
      await api.deleteAnalysis(id);
      forgetResult(id);
      history.reload();
      system.reload();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(null);
      setConfirm(null);
    }
  };

  const actions = (a: AnalysisMeta) =>
    confirm === a.id ? (
      <span className="flex items-center gap-1.5">
        <Button size="sm" variant="danger" busy={busy === a.id} onClick={() => remove(a.id)}>
          Delete
        </Button>
        <Button size="sm" variant="ghost" onClick={() => setConfirm(null)}>
          Keep
        </Button>
      </span>
    ) : (
      <span className="flex items-center gap-0.5">
        <Link to={`/analytics/${a.id}`} aria-label={`Risk analytics of ${a.name}`} title="Risk analytics" className="grid size-9 place-items-center rounded-lg text-ink-2 transition hover:bg-subtle hover:text-brand">
          <BarChart3 className="size-[18px]" aria-hidden />
        </Link>
        <IconButton label={`Delete ${a.name}`} icon={Trash2} onClick={() => setConfirm(a.id)} />
      </span>
    );

  return (
    <>
      <PageHeader
        title="Analysis history"
        subtitle="Every finished analysis is stored on this machine and can be reopened: the timeline, the detections and the tracks. The footage itself is not kept."
        actions={
          <LinkButton to="/analyze" variant="primary" icon={ScanSearch}>
            New analysis
          </LinkButton>
        }
      />

      <div className="mb-4 flex flex-wrap items-center gap-2.5">
        <label className="relative min-w-[200px] flex-1">
          <span className="sr-only">Search by video name or model</span>
          <Search className="pointer-events-none absolute top-1/2 left-3 size-4 -translate-y-1/2 text-ink-3" aria-hidden />
          <input
            type="search"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Search by video name or model"
            className="h-9 w-full rounded-lg bg-surface pr-3 pl-9 text-[13px] text-ink placeholder:text-ink-3"
          />
        </label>
        <div className="flex flex-wrap gap-1.5" role="group" aria-label="Filter by risk level">
          {(["all", "high", "elevated", "low"] as const).map((l) => (
            <button
              key={l}
              type="button"
              aria-pressed={level === l}
              onClick={() => setLevel(l)}
              className={cx(
                "h-9 rounded-lg px-3 text-xs font-semibold transition-colors",
                level === l ? "bg-brand text-white" : "bg-surface text-ink-2 hover:text-ink",
              )}
            >
              {l === "all" ? `All (${items.length})` : `${LEVELS[l].label} (${items.filter((a) => a.summary.level === l).length})`}
            </button>
          ))}
        </div>
        <label className="flex items-center gap-1.5 text-xs text-ink-2">
          <ArrowDownUp className="size-4" aria-hidden />
          <span className="sr-only">Sort</span>
          <select value={sort} onChange={(e) => setSort(e.target.value as Sort)} className="h-9 rounded-lg bg-surface px-2.5 text-xs font-medium text-ink">
            {(Object.keys(SORTS) as Sort[]).map((s) => (
              <option key={s} value={s}>
                {SORTS[s].label}
              </option>
            ))}
          </select>
        </label>
        {!narrow && <Segmented label="View" value={view} onChange={setView} options={[{ value: "list", label: "List", icon: List }, { value: "grid", label: "Grid", icon: LayoutGrid }]} />}
      </div>

      {error && (
        <Note tone="warn" className="mb-4">
          Could not delete the analysis: {error}
        </Note>
      )}

      {history.error ? (
        <Card>
          <ErrorState message={history.error} onRetry={history.reload} />
        </Card>
      ) : history.loading && !history.data ? (
        <div className="space-y-3">
          {Array.from({ length: 4 }, (_, i) => (
            <Skeleton key={i} className="h-20" />
          ))}
        </div>
      ) : items.length === 0 ? (
        <Card>
          <EmptyState icon={History} title="The history is empty" action={<LinkButton to="/analyze" variant="primary" icon={ScanSearch}>Analyse a video</LinkButton>}>
            Analyses are added here automatically when they finish.
          </EmptyState>
        </Card>
      ) : shown.length === 0 ? (
        <Card>
          <EmptyState icon={Search} title="No analysis matches" action={<Button onClick={() => { setQuery(""); setLevel("all"); }}>Clear filters</Button>}>
            Try another name, or remove the risk-level filter.
          </EmptyState>
        </Card>
      ) : view === "grid" ? (
        <ul className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
          {shown.map((a) => (
            <li key={a.id}>
              <Card className="group overflow-hidden">
                <Link to={`/analysis/${a.id}`} className="block">
                  <div className="relative">
                    <Thumb meta={a} className="aspect-video w-full" />
                    <span className="absolute top-2.5 left-2.5">
                      <LevelBadge level={a.summary.level} />
                    </span>
                    <span className="num absolute right-2 bottom-2 rounded bg-[#0b1626]/80 px-1.5 py-0.5 text-[11px] font-medium text-white">{clock(a.duration)}</span>
                  </div>
                  <div className="px-4 pt-3">
                    <div className="truncate text-[13px] font-semibold text-ink group-hover:text-brand">{a.name}</div>
                    <div className="num mt-0.5 text-xs text-ink-2">
                      {dateTime(a.created_at)} · {a.method_label}
                    </div>
                    <Sparkline values={a.summary.spark} threshold={a.threshold} className="mt-2" height={30} />
                  </div>
                </Link>
                <div className="flex items-center justify-between gap-2 px-4 pt-1 pb-3">
                  <span className="num text-xs text-ink-2">
                    peak <strong className="font-semibold text-ink">{a.summary.peak_risk.toFixed(2)}</strong> · {plural(a.summary.n_events, "moment")}
                  </span>
                  {actions(a)}
                </div>
              </Card>
            </li>
          ))}
        </ul>
      ) : (
        <Card className="overflow-hidden">
          <div className="overflow-x-auto">
            <table className="w-full min-w-[860px] text-[13px]">
              <thead>
                <tr className="border-b border-line text-left text-[11px] text-ink-3">
                  <th className="py-3 pr-3 pl-5 font-medium">Video</th>
                  <th className="px-3 py-3 font-medium">Analysed</th>
                  <th className="px-3 py-3 font-medium">Predicted score</th>
                  <th className="px-3 py-3 font-medium">Score over time</th>
                  <th className="px-3 py-3 text-right font-medium">Moments</th>
                  <th className="px-3 py-3 text-right font-medium">Tracked</th>
                  <th className="px-3 py-3 font-medium">Status</th>
                  <th className="py-3 pr-4 pl-3" />
                </tr>
              </thead>
              <tbody>
                {shown.map((a) => (
                  <tr key={a.id} className="border-b border-line transition-colors last:border-0 hover:bg-subtle">
                    <td className="py-2.5 pr-3 pl-5">
                      <Link to={`/analysis/${a.id}`} className="group flex items-center gap-3">
                        <Thumb meta={a} className="h-11 w-[72px] rounded-md" />
                        <span className="min-w-0">
                          <span className="block max-w-[260px] truncate font-semibold text-ink group-hover:text-brand">{a.name}</span>
                          <span className="num block text-xs text-ink-2">
                            {clock(a.duration)} · {a.width}×{a.height} · {bytes(a.size_bytes)}
                          </span>
                        </span>
                      </Link>
                    </td>
                    <td className="px-3 py-2.5">
                      <span className="block text-ink" title={dateTime(a.created_at)}>
                        {relativeTime(a.created_at)}
                      </span>
                      <span className="block text-xs text-ink-3">
                        {a.model} · {a.method_label}
                      </span>
                    </td>
                    <td className="px-3 py-2.5">
                      <LevelBadge level={a.summary.level} />
                      <span className="num mt-1 block text-xs text-ink-2">
                        peak {a.summary.peak_risk.toFixed(2)} · mean {a.summary.mean_risk.toFixed(2)}
                      </span>
                    </td>
                    <td className="w-40 px-3 py-2.5">
                      <Sparkline values={a.summary.spark} threshold={a.threshold} height={32} />
                    </td>
                    <td className="num px-3 py-2.5 text-right font-semibold text-ink">{a.summary.n_events}</td>
                    <td className="num px-3 py-2.5 text-right text-ink-2">{a.tracking?.tracks ?? "—"}</td>
                    <td className="px-3 py-2.5">
                      <Badge tone="low">
                        <CheckCircle2 className="size-3" aria-hidden />
                        Completed
                      </Badge>
                    </td>
                    <td className="py-2.5 pr-4 pl-3">
                      <div className="flex justify-end">{actions(a)}</div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
      )}
      {shown.length > 0 && <p className="mt-3 text-xs text-ink-3">{plural(shown.length, "analysis", "analyses")} shown. Only finished analyses are stored; a cancelled or failed one leaves nothing behind.</p>}
    </>
  );
}
