import { BarChart3, CalendarDays, Camera, CheckCircle2, History, LayoutDashboard, Loader2, Menu, Moon, Plus, ScanSearch, Search, Sun, X, XCircle } from "lucide-react";
import { useEffect, useState, type FormEvent, type ReactNode } from "react";
import { Link, NavLink, useLocation, useNavigate } from "react-router-dom";
import { cx } from "@/lib/format";
import { jobFraction, useApp, type Job } from "@/state/app";
import { IconButton, LinkButton } from "./ui";

const NAV = [
  { to: "/", label: "Dashboard", icon: LayoutDashboard, end: true },
  { to: "/analyze", label: "Video analysis", icon: ScanSearch },
  { to: "/analytics", label: "Risk analytics", icon: BarChart3 },
  { to: "/history", label: "Analysis history", icon: History },
  { to: "/snapshot", label: "Photo detection", icon: Camera },
];

/** The DriveSight mark: a road running to the horizon, seen inside a detection frame. Same drawing as the favicon. */
export function LogoMark({ className }: { className?: string }) {
  return (
    <svg viewBox="0 0 32 32" className={className} aria-hidden>
      <rect width="32" height="32" rx="8" fill="#1f66e5" />
      <path d="M9.500 25.500h13L17.400 9.500h-2.800z" fill="#fff" />
      <path d="M15.350 20.300h1.300v3.400h-1.300zM15.350 15.500h1.300v2.700h-1.300zM15.350 11.700h1.300v1.900h-1.300z" fill="#1f66e5" />
      <path
        d="M5.500 10V6.500a1 1 0 0 1 1-1H10M22 5.500h3.500a1 1 0 0 1 1 1V10M26.500 22v3.500a1 1 0 0 1-1 1H22M10 26.500H6.500a1 1 0 0 1-1-1V22"
        fill="none"
        stroke="#8fe3ff"
        strokeWidth="1.800"
        strokeLinecap="round"
      />
    </svg>
  );
}

export function Logo({ onDark }: { onDark?: boolean }) {
  return (
    <Link to="/" className="flex items-center gap-2.5" aria-label="DriveSight, dashboard">
      <LogoMark className="size-9 shrink-0" />
      <span className="leading-tight">
        <span className={cx("block text-[17px] font-bold tracking-tight", onDark ? "text-white" : "text-ink")}>
          Drive<span className={onDark ? "text-[#8fe3ff]" : "text-brand"}>Sight</span>
        </span>
        <span className={cx("block text-[11px]", onDark ? "text-white/50" : "text-ink-3")}>Road risk analysis</span>
      </span>
    </Link>
  );
}

const PHASE_LABEL: Record<Job["phase"], string> = {
  upload: "Uploading video",
  load: "Loading detector",
  decode: "Decoding frames",
  detect: "Detecting road users",
  score: "Tracking and scoring",
};

/** Progress of the running analysis, visible from every page. */
function JobCard({ onNavigate }: { onNavigate?: () => void }) {
  const { job, resetJob } = useApp();
  if (job.status === "idle") return null;
  const frac = job.status === "done" ? 1 : jobFraction(job);
  return (
    <div className="mx-3 mb-4 rounded-lg bg-white/[0.07] p-3 text-white">
      <div className="flex items-center gap-2 text-xs font-semibold">
        {job.status === "running" && <Loader2 className="size-3.5 animate-spin text-[#8fe3ff]" aria-hidden />}
        {job.status === "done" && <CheckCircle2 className="size-3.5 text-emerald-400" aria-hidden />}
        {job.status === "error" && <XCircle className="size-3.5 text-rose-400" aria-hidden />}
        <span className="truncate">{job.status === "running" ? PHASE_LABEL[job.phase] : job.status === "done" ? "Analysis ready" : "Analysis failed"}</span>
        {job.status !== "running" && (
          <button type="button" aria-label="Dismiss" onClick={resetJob} className="ml-auto rounded p-0.5 text-white/50 hover:text-white">
            <X className="size-3.5" />
          </button>
        )}
      </div>
      <p className="mt-1 truncate text-[11px] text-white/55">{job.fileName}</p>
      <div className="mt-2 h-1 overflow-hidden rounded-full bg-white/10" role="progressbar" aria-valuenow={Math.round(frac * 100)} aria-valuemin={0} aria-valuemax={100}>
        <div className={cx("h-full rounded-full transition-[width] duration-300", job.status === "error" ? "bg-rose-400" : "bg-[#8fe3ff]")} style={{ width: `${frac * 100}%` }} />
      </div>
      <Link
        to={job.status === "done" && job.resultId ? `/analysis/${job.resultId}` : "/analyze"}
        onClick={onNavigate}
        className="mt-2 block text-[11px] font-semibold text-[#8fe3ff] hover:underline"
      >
        {job.status === "running" ? "View progress" : job.status === "done" ? "Open results" : "See what happened"}
      </Link>
    </div>
  );
}

function SidebarBody({ onNavigate }: { onNavigate?: () => void }) {
  return (
    <>
      <div className="px-5 pt-5 pb-7">
        <Logo onDark />
      </div>
      <nav aria-label="Main" className="flex-1 space-y-1 overflow-y-auto px-3">
        {NAV.map((n) => (
          <NavLink
            key={n.to}
            to={n.to}
            end={n.end}
            onClick={onNavigate}
            className={({ isActive }) =>
              cx(
                "flex items-center gap-3 rounded-lg px-3 py-2.5 text-[13px] font-medium transition-colors",
                isActive ? "bg-brand text-white" : "text-white/65 hover:bg-white/[0.07] hover:text-white",
              )
            }
          >
            <n.icon className="size-[17px] shrink-0" aria-hidden />
            {n.label}
          </NavLink>
        ))}
      </nav>
      <JobCard onNavigate={onNavigate} />
    </>
  );
}

/** Search the analysis history from anywhere: opens the history page filtered by the typed text. */
function SearchBox() {
  const navigate = useNavigate();
  const [q, setQ] = useState("");
  const submit = (e: FormEvent) => {
    e.preventDefault();
    navigate(q.trim() ? `/history?q=${encodeURIComponent(q.trim())}` : "/history");
  };
  return (
    <form onSubmit={submit} role="search" className="relative hidden w-full max-w-sm md:block">
      <Search className="pointer-events-none absolute top-1/2 left-3 size-4 -translate-y-1/2 text-ink-3" aria-hidden />
      <input
        type="search"
        value={q}
        onChange={(e) => setQ(e.target.value)}
        aria-label="Search analysed videos"
        placeholder="Search analysed videos…"
        className="h-9 w-full rounded-lg bg-subtle pr-3 pl-9 text-[13px] text-ink placeholder:text-ink-3"
      />
    </form>
  );
}

export function AppShell({ children }: { children: ReactNode }) {
  const { theme, toggleTheme } = useApp();
  const [open, setOpen] = useState(false);
  const location = useLocation();
  const today = new Date().toLocaleDateString(undefined, { weekday: "short", day: "numeric", month: "short", year: "numeric" });

  useEffect(() => setOpen(false), [location.pathname]);
  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && setOpen(false);
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open]);

  return (
    <div className="min-h-dvh lg:pl-[224px]">
      <a href="#main" className="sr-only focus:not-sr-only focus:fixed focus:top-3 focus:left-3 focus:z-50 focus:rounded-lg focus:bg-brand focus:px-3 focus:py-2 focus:text-sm focus:text-white">
        Skip to content
      </a>

      <aside className="fixed inset-y-0 left-0 z-30 hidden w-[224px] flex-col bg-side lg:flex">
        <SidebarBody />
      </aside>

      {open && (
        <div className="fixed inset-0 z-40 lg:hidden" role="dialog" aria-modal="true" aria-label="Navigation">
          <div className="absolute inset-0 bg-[#0f2444]/50" onClick={() => setOpen(false)} />
          <aside className="animate-rise absolute inset-y-0 left-0 flex w-[256px] max-w-[84vw] flex-col bg-side">
            <button type="button" aria-label="Close menu" onClick={() => setOpen(false)} className="absolute top-5 right-3 rounded-lg p-1.5 text-white/60 hover:bg-white/10 hover:text-white">
              <X className="size-5" />
            </button>
            <SidebarBody onNavigate={() => setOpen(false)} />
          </aside>
        </div>
      )}

      <header className="sticky top-0 z-20 flex h-14 items-center gap-3 border-b border-line bg-surface px-4 sm:px-6">
        <IconButton label="Open menu" icon={Menu} className="lg:hidden" onClick={() => setOpen(true)} />
        <Link to="/" className="flex items-center gap-2 lg:hidden" aria-label="DriveSight, dashboard">
          <LogoMark className="size-7" />
          <span className="text-base font-bold tracking-tight text-ink">
            Drive<span className="text-brand">Sight</span>
          </span>
        </Link>
        <SearchBox />
        <div className="ml-auto flex items-center gap-1.5 sm:gap-3">
          <span className="num hidden items-center gap-1.5 text-xs text-ink-2 xl:flex">
            <CalendarDays className="size-4 text-ink-3" aria-hidden />
            {today}
          </span>
          <IconButton label={theme === "dark" ? "Switch to light theme" : "Switch to dark theme"} icon={theme === "dark" ? Sun : Moon} onClick={toggleTheme} />
          <LinkButton to="/analyze" variant="primary" icon={Plus} className="max-sm:px-2.5">
            <span className="max-sm:sr-only">New analysis</span>
          </LinkButton>
        </div>
      </header>

      <main id="main" className="mx-auto w-full max-w-[1480px] px-4 py-5 sm:px-6 sm:py-6">
        {children}
      </main>
    </div>
  );
}
