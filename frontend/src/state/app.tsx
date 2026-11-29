import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { analyseVideo, api, ApiError } from "@/lib/api";
import { useAsync, type Async } from "@/lib/hooks";
import type { AnalysisMeta, AnalysisResult, StreamProgress, SystemInfo } from "@/lib/types";

export type JobPhase = "upload" | StreamProgress["stage"];

export interface Job {
  status: "idle" | "running" | "done" | "error";
  fileName: string;
  fileSize: number;
  model: string;
  phase: JobPhase;
  uploadFrac: number;
  done: number;
  total: number;
  startedAt: number;
  error?: string;
  /** id under which the finished result can be opened */
  resultId?: string;
}

const IDLE: Job = { status: "idle", fileName: "", fileSize: 0, model: "", phase: "upload", uploadFrac: 0, done: 0, total: 0, startedAt: 0 };

interface AppState {
  system: Async<SystemInfo>;
  history: Async<AnalysisMeta[]>;
  job: Job;
  startJob: (file: File, opts: { model: string; speed: number }) => void;
  cancelJob: () => void;
  resetJob: () => void;
  /** full result by id: from this session's cache, else from the API */
  loadResult: (id: string) => Promise<AnalysisResult>;
  forgetResult: (id: string) => void;
  /** object URL of the video of an analysis, if the file was given in this browser session */
  videoUrl: (id: string) => string | undefined;
  attachVideo: (id: string, file: File) => string;
  theme: "light" | "dark";
  toggleTheme: () => void;
}

const Ctx = createContext<AppState | null>(null);

export function AppProvider({ children }: { children: ReactNode }) {
  const system = useAsync(() => api.system(), []);
  const history = useAsync(() => api.analyses(), []);
  const [job, setJob] = useState<Job>(IDLE);
  const cancelRef = useRef<(() => void) | null>(null);
  const results = useRef(new Map<string, AnalysisResult>());
  const videos = useRef(new Map<string, string>());
  const [, bump] = useState(0);

  const [theme, setTheme] = useState<"light" | "dark">(() =>
    document.documentElement.dataset.theme === "dark" ? "dark" : "light",
  );
  const toggleTheme = useCallback(() => {
    setTheme((t) => {
      const next = t === "dark" ? "light" : "dark";
      document.documentElement.dataset.theme = next;
      try {
        localStorage.setItem("drivesight.theme", next);
      } catch {
        /* ignore */
      }
      return next;
    });
  }, []);

  const attachVideo = useCallback((id: string, file: File) => {
    const old = videos.current.get(id);
    if (old) URL.revokeObjectURL(old);
    const url = URL.createObjectURL(file);
    videos.current.set(id, url);
    bump((n) => n + 1);
    return url;
  }, []);

  const startJob = useCallback(
    (file: File, opts: { model: string; speed: number }) => {
      cancelRef.current?.();
      setJob({ ...IDLE, status: "running", fileName: file.name, fileSize: file.size, model: opts.model, startedAt: Date.now() });
      const { promise, cancel } = analyseVideo(file, opts, {
        onUpload: (uploadFrac) => setJob((j) => (j.status === "running" && j.phase === "upload" ? { ...j, uploadFrac } : j)),
        onProgress: (p) => setJob((j) => (j.status === "running" ? { ...j, phase: p.stage, done: p.done, total: p.total, uploadFrac: 1 } : j)),
      });
      cancelRef.current = cancel;
      promise.then(
        (result) => {
          cancelRef.current = null;
          // not stored in the history (write error): still openable for this session under a local id
          const id = result.meta?.id ?? `local-${Date.now().toString(36)}`;
          if (!result.meta) (result as AnalysisResult & { localName?: string }).localName = file.name;
          results.current.set(id, result);
          attachVideo(id, file);
          setJob((j) => ({ ...j, status: "done", resultId: id }));
          history.reload();
          system.reload();
        },
        (e: unknown) => {
          cancelRef.current = null;
          if (e instanceof ApiError && e.status === -1) return setJob(IDLE);
          setJob((j) => ({ ...j, status: "error", error: e instanceof Error ? e.message : String(e) }));
        },
      );
    },
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [attachVideo, history.reload, system.reload],
  );

  const cancelJob = useCallback(() => cancelRef.current?.(), []);
  const resetJob = useCallback(() => setJob((j) => (j.status === "running" ? j : IDLE)), []);

  const loadResult = useCallback(async (id: string) => {
    const cached = results.current.get(id);
    if (cached) return cached;
    if (id.startsWith("local-")) throw new ApiError("This analysis was not stored and is no longer in memory.", 404);
    const r = await api.analysis(id);
    results.current.set(id, r);
    return r;
  }, []);

  const forgetResult = useCallback((id: string) => {
    results.current.delete(id);
    const url = videos.current.get(id);
    if (url) URL.revokeObjectURL(url);
    videos.current.delete(id);
  }, []);

  const videoUrl = useCallback((id: string) => videos.current.get(id), []);

  // warn before closing the tab while an analysis is running (the upload would be lost)
  useEffect(() => {
    if (job.status !== "running") return;
    const warn = (e: BeforeUnloadEvent) => e.preventDefault();
    window.addEventListener("beforeunload", warn);
    return () => window.removeEventListener("beforeunload", warn);
  }, [job.status]);

  const value = useMemo<AppState>(
    () => ({ system, history, job, startJob, cancelJob, resetJob, loadResult, forgetResult, videoUrl, attachVideo, theme, toggleTheme }),
    [system, history, job, startJob, cancelJob, resetJob, loadResult, forgetResult, videoUrl, attachVideo, theme, toggleTheme],
  );
  return <Ctx.Provider value={value}>{children}</Ctx.Provider>;
}

export function useApp(): AppState {
  const v = useContext(Ctx);
  if (!v) throw new Error("useApp must be used inside <AppProvider>");
  return v;
}

/** 0..1 overall progress of a running job (upload 10 %, decoding 10 %, detection 70 %, scoring 10 %). */
export function jobFraction(job: Job): number {
  switch (job.phase) {
    case "upload":
      return 0.1 * job.uploadFrac;
    case "load":
      return 0.12;
    case "decode":
      return 0.16;
    case "detect":
      return 0.2 + 0.7 * (job.total ? job.done / job.total : 0);
    case "score":
      return 0.94;
  }
}
