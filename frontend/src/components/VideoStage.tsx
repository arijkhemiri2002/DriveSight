import { ChevronLeft, ChevronRight, Film, Maximize, Minimize, Pause, Play, Upload } from "lucide-react";
import { useCallback, useEffect, useRef, useState, type CSSProperties, type RefObject } from "react";
import { classColor, clock, cx, VRU } from "@/lib/format";
import { frameIndexAt, LEVELS, levelOf } from "@/lib/risk";
import type { AnalysisResult, FrameDet } from "@/lib/types";
import { useApp } from "@/state/app";

// ---------------------------------------------------------------------------------------------- playback
export interface Playback {
  videoRef: RefObject<HTMLVideoElement>;
  /** current time, refreshed about 12 times a second (for React panels) */
  time: number;
  /** current time, exact, for the canvas */
  timeRef: RefObject<number>;
  playing: boolean;
  rate: number;
  duration: number;
  /** true when the browser is playing the real footage; false = box-only replay */
  hasVideo: boolean;
  toggle: () => void;
  seek: (t: number) => void;
  setRate: (r: number) => void;
  onVideoError: () => void;
  onVideoReady: () => void;
}

/**
 * One clock for the workspace. With a playable video it follows the <video> element; without one (analysis
 * reopened from the history, or a codec the browser cannot play) it runs its own timer so the detections can
 * still be replayed.
 */
export function usePlayback(duration: number, videoUrl: string | undefined): Playback {
  const videoRef = useRef<HTMLVideoElement>(null);
  const timeRef = useRef(0);
  const [time, setTime] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [rate, setRateState] = useState(1);
  const [videoOk, setVideoOk] = useState(false);
  const hasVideo = !!videoUrl && videoOk;

  useEffect(() => {
    setVideoOk(false);
    setPlaying(false);
  }, [videoUrl]);

  useEffect(() => {
    let raf = 0;
    let last = performance.now();
    let lastPush = 0;
    const loop = (now: number) => {
      const dt = (now - last) / 1000;
      last = now;
      const v = videoRef.current;
      if (hasVideo && v) {
        timeRef.current = v.currentTime;
        if (v.ended || v.paused !== !playing) setPlaying(!v.paused && !v.ended);
      } else if (playing) {
        timeRef.current = Math.min(duration, timeRef.current + dt * rate);
        if (timeRef.current >= duration) setPlaying(false);
      }
      if (now - lastPush > 80) {
        lastPush = now;
        setTime((t) => (Math.abs(t - timeRef.current) > 0.005 ? timeRef.current : t));
      }
      raf = requestAnimationFrame(loop);
    };
    raf = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(raf);
  }, [hasVideo, playing, rate, duration]);

  const seek = useCallback(
    (t: number) => {
      const clamped = Math.max(0, Math.min(duration, t));
      timeRef.current = clamped;
      setTime(clamped);
      const v = videoRef.current;
      if (hasVideo && v) v.currentTime = clamped;
    },
    [duration, hasVideo],
  );

  const toggle = useCallback(() => {
    const v = videoRef.current;
    if (hasVideo && v) {
      if (v.paused) void v.play().catch(() => setPlaying(false));
      else v.pause();
      return;
    }
    setPlaying((p) => {
      if (!p && timeRef.current >= duration - 0.01) {
        timeRef.current = 0;
        setTime(0);
      }
      return !p;
    });
  }, [hasVideo, duration]);

  const setRate = useCallback((r: number) => {
    setRateState(r);
    if (videoRef.current) videoRef.current.playbackRate = r;
  }, []);

  const onVideoError = useCallback(() => setVideoOk(false), []);
  const onVideoReady = useCallback(() => {
    setVideoOk(true);
    const v = videoRef.current;
    if (v) {
      v.playbackRate = rate;
      if (timeRef.current > 0) v.currentTime = timeRef.current;
    }
  }, [rate]);

  return { videoRef, time, timeRef, playing, rate, duration, hasVideo, toggle, seek, setRate, onVideoError, onVideoReady };
}

// ---------------------------------------------------------------------------------------------- overlay
export interface OverlayOptions {
  boxes: boolean;
  labels: boolean;
  ids: boolean;
  confidence: boolean;
  corridor: boolean;
  vruOnly: boolean;
  confVru: number;
  confOther: number;
  hidden: Set<string>;
}

export function isShown(d: FrameDet, o: OverlayOptions): boolean {
  const vru = VRU.has(d.name);
  if (o.vruOnly && !vru) return false;
  if (o.hidden.has(d.name)) return false;
  return d.conf >= (vru ? o.confVru : o.confOther);
}

// The ego-path corridor of the risk features (src/fusion/fusion_config.py): from 45 % of the image height
// down, half-width 0.06 growing to 0.28 at the bottom edge. Fixed geometry, no lane detection.
const CORRIDOR = { yTop: 0.45, halfTop: 0.06, halfBottom: 0.28 };

function roundRect(ctx: CanvasRenderingContext2D, x: number, y: number, w: number, h: number, r: number) {
  const rr = Math.min(r, w / 2, h / 2);
  ctx.beginPath();
  ctx.moveTo(x + rr, y);
  ctx.arcTo(x + w, y, x + w, y + h, rr);
  ctx.arcTo(x + w, y + h, x, y + h, rr);
  ctx.arcTo(x, y + h, x, y, rr);
  ctx.arcTo(x, y, x + w, y, rr);
  ctx.closePath();
}

/** Backdrop of the box-only replay: a flat road scene in the colours of the theme (horizon and lane lines). */
function drawBackdrop(ctx: CanvasRenderingContext2D, x: number, y: number, w: number, h: number, fill: string, line: string) {
  ctx.fillStyle = fill;
  ctx.fillRect(x, y, w, h);
  ctx.strokeStyle = line;
  ctx.lineWidth = 1;
  const hy = y + h * CORRIDOR.yTop;
  ctx.beginPath();
  ctx.moveTo(x, hy);
  ctx.lineTo(x + w, hy);
  for (const k of [-3, -1, 1, 3]) {
    ctx.moveTo(x + w / 2 + k * w * 0.012, hy);
    ctx.lineTo(x + w / 2 + k * w * 0.2, y + h);
  }
  ctx.stroke();
}

interface StageProps {
  result: AnalysisResult;
  videoUrl?: string;
  playback: Playback;
  overlay: OverlayOptions;
  threshold: number;
  highlightId?: number | null;
  onAttachVideo?: (file: File) => void;
  videoNote?: string;
}

export function VideoStage({ result, videoUrl, playback, overlay, threshold, highlightId, onAttachVideo, videoNote }: StageProps) {
  const box = useRef<HTMLDivElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const picker = useRef<HTMLInputElement>(null);
  const [fullscreen, setFullscreen] = useState(false);
  const overlayRef = useRef(overlay);
  overlayRef.current = overlay;
  const highlightRef = useRef(highlightId);
  highlightRef.current = highlightId;
  const { frames, sample_fps: fps } = result;
  const aspect = result.width / result.height;
  const { hasVideo, timeRef } = playback;
  const { theme } = useApp();

  // ---- draw loop
  useEffect(() => {
    const cv = canvas.current;
    const host = box.current;
    if (!cv || !host) return;
    const ctx = cv.getContext("2d");
    if (!ctx) return;
    let raf = 0;
    const css = getComputedStyle(document.documentElement);
    const backdrop = css.getPropertyValue("--ds-backdrop").trim() || "#dfecf8";
    const backdropLine = css.getPropertyValue("--ds-backdrop-line").trim() || "#c3d8ec";
    const nextIds = new Map<number, Map<number, FrameDet>>();
    const idsOf = (i: number) => {
      let m = nextIds.get(i);
      if (!m) {
        m = new Map();
        for (const d of frames[i]?.dets ?? []) if (d.id !== undefined) m.set(d.id, d);
        nextIds.set(i, m);
      }
      return m;
    };

    const draw = () => {
      raf = requestAnimationFrame(draw);
      const dpr = Math.min(2, window.devicePixelRatio || 1);
      const cw = host.clientWidth;
      const ch = host.clientHeight;
      if (cv.width !== Math.round(cw * dpr) || cv.height !== Math.round(ch * dpr)) {
        cv.width = Math.round(cw * dpr);
        cv.height = Math.round(ch * dpr);
      }
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, cw, ch);
      // the picture is fitted ("contain") into the stage
      let w = cw;
      let h = cw / aspect;
      if (h > ch) {
        h = ch;
        w = ch * aspect;
      }
      const ox = (cw - w) / 2;
      const oy = (ch - h) / 2;
      const o = overlayRef.current;
      const s = Math.max(0.72, Math.min(1.5, w / 900));
      if (!hasVideo) drawBackdrop(ctx, ox, oy, w, h, backdrop, backdropLine);

      if (o.corridor) {
        const c = CORRIDOR;
        ctx.beginPath();
        ctx.moveTo(ox + (0.5 - c.halfTop) * w, oy + c.yTop * h);
        ctx.lineTo(ox + (0.5 + c.halfTop) * w, oy + c.yTop * h);
        ctx.lineTo(ox + (0.5 + c.halfBottom) * w, oy + h);
        ctx.lineTo(ox + (0.5 - c.halfBottom) * w, oy + h);
        ctx.closePath();
        ctx.fillStyle = "rgba(31,102,229,0.14)";
        ctx.fill();
        ctx.setLineDash([8 * s, 6 * s]);
        ctx.strokeStyle = "rgba(31,102,229,0.85)";
        ctx.lineWidth = 1.5 * s;
        ctx.stroke();
        ctx.setLineDash([]);
      }

      const t = timeRef.current ?? 0;
      const i = frameIndexAt(frames, t, fps);
      const frame = frames[i];
      if (!frame || !o.boxes) return;
      const alpha = Math.max(0, Math.min(1, (t - frame.t) * fps));
      const next = i + 1 < frames.length ? idsOf(i + 1) : null;
      ctx.font = `600 ${Math.round(11 * s)}px "Inter Variable", system-ui, sans-serif`;
      ctx.textBaseline = "middle";

      // far boxes first so near ones (larger) are drawn on top
      const dets = frame.dets.filter((d) => isShown(d, o)).sort((a, b) => a.box[3] - b.box[3]);
      for (const d of dets) {
        let [x1, y1, x2, y2] = d.box;
        const n = d.id !== undefined ? next?.get(d.id) : undefined;
        if (n) {
          // same tracked object in the next sample: glide between the two boxes
          x1 += (n.box[0] - x1) * alpha;
          y1 += (n.box[1] - y1) * alpha;
          x2 += (n.box[2] - x2) * alpha;
          y2 += (n.box[3] - y2) * alpha;
        }
        const px = ox + x1 * w;
        const py = oy + y1 * h;
        const pw = (x2 - x1) * w;
        const ph = (y2 - y1) * h;
        const color = classColor(d.name);
        const hot = d.inpath || highlightRef.current === d.id;
        const urgent = d.ttc !== undefined && d.ttc < 3;

        ctx.lineWidth = (hot ? 2.8 : 1.6) * s;
        ctx.strokeStyle = color;
        roundRect(ctx, px, py, pw, ph, 3 * s);
        ctx.stroke();
        ctx.fillStyle = color + (hot ? "33" : "1c");
        ctx.fill();

        if (o.labels) {
          let text = d.name;
          if (o.ids && d.id !== undefined) text += ` #${d.id}`;
          if (o.confidence) text += ` ${Math.round(d.conf * 100)}%`;
          const padX = 5 * s;
          const lh = 17 * s;
          const tw = ctx.measureText(text).width + padX * 2;
          const extra = urgent ? ` ${d.ttc!.toFixed(1)} s` : "";
          const ew = extra ? ctx.measureText(extra).width + padX * 2 : 0;
          let lx = Math.max(ox, Math.min(px, ox + w - tw - ew));
          let ly = py - lh - 2 * s;
          if (ly < oy) ly = py + 2 * s;
          lx = Math.round(lx);
          ctx.fillStyle = color;
          roundRect(ctx, lx, ly, tw, lh, 3 * s);
          ctx.fill();
          ctx.fillStyle = "#ffffff";
          ctx.fillText(text, lx + padX, ly + lh / 2 + 0.5);
          if (extra) {
            ctx.fillStyle = "#0b1626";
            roundRect(ctx, lx + tw + 2 * s, ly, ew, lh, 3 * s);
            ctx.fill();
            ctx.fillStyle = "#fff";
            ctx.fillText(extra.trim(), lx + tw + 2 * s + padX, ly + lh / 2 + 0.5);
          }
        }
      }
    };
    raf = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(raf);
  }, [frames, fps, aspect, hasVideo, timeRef, theme]);

  useEffect(() => {
    const onChange = () => setFullscreen(document.fullscreenElement === box.current?.parentElement);
    document.addEventListener("fullscreenchange", onChange);
    return () => document.removeEventListener("fullscreenchange", onChange);
  }, []);

  const toggleFullscreen = () => {
    const el = box.current?.parentElement;
    if (!el) return;
    if (document.fullscreenElement) void document.exitFullscreen();
    else void el.requestFullscreen?.().catch(() => undefined);
  };

  const i = frameIndexAt(frames, playback.time, fps);
  const frame = frames[i];
  const level = frame ? LEVELS[levelOf(frame.risk, threshold)] : LEVELS.low;
  const step = 1 / fps;
  const fill = playback.duration > 0 ? (playback.time / playback.duration) * 100 : 0;

  return (
    <div
      className={cx("flex flex-col overflow-hidden", fullscreen && "h-full bg-stage")}
      onKeyDown={(e) => {
        if (e.target instanceof HTMLInputElement) return;
        if (e.key === " " || e.key === "k") {
          e.preventDefault();
          playback.toggle();
        } else if (e.key === "ArrowRight") playback.seek(playback.time + step);
        else if (e.key === "ArrowLeft") playback.seek(playback.time - step);
        else if (e.key === "f") toggleFullscreen();
      }}
    >
      <div ref={box} className={cx("relative w-full bg-stage", fullscreen && "min-h-0 flex-1")} style={fullscreen ? undefined : { aspectRatio: `${aspect}`, maxHeight: "68vh" }}>
        {videoUrl && (
          <video
            ref={playback.videoRef}
            src={videoUrl}
            className={cx("absolute inset-0 size-full object-contain", !hasVideo && "invisible")}
            playsInline
            muted
            preload="auto"
            onLoadedData={playback.onVideoReady}
            onError={playback.onVideoError}
          />
        )}
        <canvas ref={canvas} className="absolute inset-0 size-full" onClick={playback.toggle} aria-hidden />

        {/* live read-out */}
        {frame && (
          <div className="pointer-events-none absolute top-3 left-3 flex items-center gap-2">
            <span className="flex items-center gap-2 rounded-md bg-[#0b1626]/80 py-1 pr-2.5 pl-1.5 text-xs font-semibold text-white">
              <span className="size-2.5 rounded-full" style={{ background: level.css }} />
              <span className="num">Risk {frame.risk.toFixed(2)}</span>
              <span className="text-white/50">·</span>
              <span>{level.label}</span>
            </span>
          </div>
        )}
        <div className="pointer-events-none absolute top-3 right-3 flex flex-col items-end gap-1.5">
          <span className="num rounded-md bg-[#0b1626]/80 px-2 py-1 text-[11px] font-medium text-white/90">
            sample {i + 1}/{frames.length} · {fps} Hz
          </span>
          {!hasVideo && (
            <span className="flex items-center gap-1.5 rounded-md bg-[#0b1626]/80 px-2 py-1 text-[11px] font-medium text-white/90">
              <Film className="size-3" aria-hidden />
              Detection replay
            </span>
          )}
        </div>

        {!hasVideo && (
          <div className="absolute inset-x-0 bottom-3 flex justify-center px-3">
            <div className="flex max-w-full flex-wrap items-center justify-center gap-x-3 gap-y-1.5 rounded-lg bg-[#0b1626]/85 px-3 py-2 text-center text-[11px] leading-snug text-white/85">
              <span className="max-sm:hidden">{videoNote ?? "The footage is not stored. The boxes are the real detections of this analysis."}</span>
              {onAttachVideo && (
                <>
                  <button
                    type="button"
                    onClick={() => picker.current?.click()}
                    className="inline-flex items-center gap-1.5 rounded-lg bg-white/15 px-2.5 py-1 font-semibold text-white transition hover:bg-white/25"
                  >
                    <Upload className="size-3" aria-hidden />
                    Attach the video file
                  </button>
                  <input
                    ref={picker}
                    type="file"
                    accept="video/*,.mkv,.avi"
                    className="hidden"
                    onChange={(e) => {
                      const f = e.target.files?.[0];
                      if (f) onAttachVideo(f);
                      e.target.value = "";
                    }}
                  />
                </>
              )}
            </div>
          </div>
        )}
      </div>

      {/* transport */}
      <div className="flex items-center gap-1 border-b border-line bg-surface px-2 py-1.5 sm:gap-2 sm:px-3">
        <StageButton label={playback.playing ? "Pause (space)" : "Play (space)"} onClick={playback.toggle} primary>
          {playback.playing ? <Pause className="size-4" /> : <Play className="size-4 translate-x-px" />}
        </StageButton>
        <StageButton label="Previous sample (←)" onClick={() => playback.seek(playback.time - step)}>
          <ChevronLeft className="size-4" />
        </StageButton>
        <StageButton label="Next sample (→)" onClick={() => playback.seek(playback.time + step)}>
          <ChevronRight className="size-4" />
        </StageButton>
        <span className="num hidden shrink-0 text-xs font-medium text-ink sm:block">
          {clock(playback.time, 1)} <span className="text-ink-3">/ {clock(playback.duration, 1)}</span>
        </span>
        <input
          type="range"
          aria-label="Seek"
          className="ds-range mx-1 min-w-0 flex-1"
          style={{ "--fill": `${fill}%` } as CSSProperties}
          min={0}
          max={playback.duration}
          step={0.01}
          value={playback.time}
          onChange={(e) => playback.seek(Number(e.target.value))}
        />
        <select
          aria-label="Playback speed"
          value={playback.rate}
          onChange={(e) => playback.setRate(Number(e.target.value))}
          className="num h-8 shrink-0 rounded-lg bg-subtle px-1.5 text-xs font-medium text-ink"
        >
          {[0.25, 0.5, 1, 2].map((r) => (
            <option key={r} value={r}>
              {r}×
            </option>
          ))}
        </select>
        <StageButton label={fullscreen ? "Exit full screen (f)" : "Full screen (f)"} onClick={toggleFullscreen}>
          {fullscreen ? <Minimize className="size-4" /> : <Maximize className="size-4" />}
        </StageButton>
      </div>
    </div>
  );
}

function StageButton({ label, onClick, primary, children }: { label: string; onClick: () => void; primary?: boolean; children: React.ReactNode }) {
  return (
    <button
      type="button"
      aria-label={label}
      title={label}
      onClick={onClick}
      className={cx(
        "grid size-8 shrink-0 place-items-center rounded-lg transition",
        primary ? "bg-brand text-white hover:brightness-110" : "text-ink-2 hover:bg-subtle hover:text-ink",
      )}
    >
      {children}
    </button>
  );
}
