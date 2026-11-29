import type { AnalysisMeta, AnalysisResult, PhotoResult, StreamProgress, SystemInfo } from "./types";

export class ApiError extends Error {
  constructor(message: string, public status = 0) {
    super(message);
  }
}

const OFFLINE = "The DriveSight API is not reachable. Start it with: python -m uvicorn app.server:app --port 8000";

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(path, init);
  } catch {
    throw new ApiError(OFFLINE);
  }
  if (!res.ok) {
    let detail = `${res.status} ${res.statusText}`;
    try {
      const body = await res.json();
      if (typeof body?.detail === "string") detail = body.detail;
    } catch {
      /* not JSON: keep the status text */
    }
    if (res.status === 502 || res.status === 504) detail = OFFLINE;
    throw new ApiError(detail, res.status);
  }
  return res.json() as Promise<T>;
}

export const api = {
  system: () => request<SystemInfo>("/api/system"),
  analyses: () => request<{ analyses: AnalysisMeta[] }>("/api/analyses").then((r) => r.analyses),
  analysis: (id: string) => request<AnalysisResult>(`/api/analyses/${id}`),
  deleteAnalysis: (id: string) => request<{ deleted: string }>(`/api/analyses/${id}`, { method: "DELETE" }),
  thumbnailUrl: (id: string) => `/api/analyses/${id}/thumbnail`,

  detect(file: File, model: string) {
    const body = new FormData();
    body.append("file", file);
    body.append("model", model);
    return request<PhotoResult>("/api/detect", { method: "POST", body });
  },
};

export interface VideoJobHandlers {
  onUpload: (fraction: number) => void;
  onProgress: (p: StreamProgress) => void;
}

/**
 * POST /api/risk/stream. XMLHttpRequest is used instead of fetch because it reports the upload progress;
 * the NDJSON answer is parsed as it arrives. Returns the promise and a function that cancels the request.
 */
export function analyseVideo(
  file: File,
  opts: { model: string; speed: number },
  handlers: VideoJobHandlers,
): { promise: Promise<AnalysisResult>; cancel: () => void } {
  const xhr = new XMLHttpRequest();
  const promise = new Promise<AnalysisResult>((resolve, reject) => {
    let read = 0;
    let settled = false;
    const finish = (fn: () => void) => {
      if (!settled) {
        settled = true;
        fn();
      }
    };
    const pump = (final: boolean) => {
      const text = xhr.responseText;
      let nl: number;
      while ((nl = text.indexOf("\n", read)) !== -1 || (final && read < text.length)) {
        const line = text.slice(read, nl === -1 ? text.length : nl).trim();
        read = nl === -1 ? text.length : nl + 1;
        if (!line) continue;
        let ev: { result?: AnalysisResult; error?: string } & Partial<StreamProgress>;
        try {
          ev = JSON.parse(line);
        } catch {
          continue;
        }
        if (ev.error) return finish(() => reject(new ApiError(ev.error!)));
        if (ev.result) return finish(() => resolve(ev.result!));
        if (ev.stage) handlers.onProgress(ev as StreamProgress);
      }
    };

    xhr.open("POST", "/api/risk/stream");
    xhr.upload.onprogress = (e) => e.lengthComputable && handlers.onUpload(e.loaded / e.total);
    xhr.upload.onload = () => handlers.onUpload(1);
    xhr.onprogress = () => xhr.status === 200 && pump(false);
    xhr.onerror = () => finish(() => reject(new ApiError(OFFLINE)));
    xhr.onabort = () => finish(() => reject(new ApiError("Analysis cancelled", -1)));
    xhr.onload = () => {
      if (xhr.status !== 200) {
        let detail = xhr.status === 502 || xhr.status === 504 ? OFFLINE : `${xhr.status} ${xhr.statusText}`;
        try {
          const body = JSON.parse(xhr.responseText);
          if (typeof body?.detail === "string") detail = body.detail;
        } catch {
          /* keep the status text */
        }
        return finish(() => reject(new ApiError(detail, xhr.status)));
      }
      pump(true);
      finish(() => reject(new ApiError("The analysis ended without a result")));
    };

    const body = new FormData();
    body.append("file", file);
    body.append("model", opts.model);
    body.append("speed", String(opts.speed));
    xhr.send(body);
  });
  return { promise, cancel: () => xhr.abort() };
}
