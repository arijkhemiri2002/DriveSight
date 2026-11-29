import { AlertTriangle, Download, Eye, ImagePlus, ScanEye, SlidersHorizontal, Trash2 } from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { BarRow, RiskGauge } from "@/components/charts";
import { DropHint, dropZoneClass, VideoDrop } from "@/components/shared";
import { Button, Card, CardHeader, ErrorState, PageHeader, RangeField, Segmented, Toggle } from "@/components/ui";
import { api } from "@/lib/api";
import { bytes, classColor, cx, pct, plural, VRU } from "@/lib/format";
import { useDocumentTitle, useLocalStorage } from "@/lib/hooks";
import type { PhotoDet, PhotoResult } from "@/lib/types";
import { useApp } from "@/state/app";

const ACCEPT = "image/jpeg,image/png,image/webp,image/gif,image/bmp";

export default function Snapshot() {
  useDocumentTitle("Photo detection");
  const { system } = useApp();
  const sys = system.data;
  const [file, setFile] = useState<File | null>(null);
  const [url, setUrl] = useState<string | null>(null);
  const [model, setModel] = useLocalStorage<string>("drivesight.model", "");
  const [result, setResult] = useState<PhotoResult | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [confVru, setConfVru] = useState(0.15);
  const [confOther, setConfOther] = useState(0.25);
  const [boxes, setBoxes] = useState(true);
  const [hover, setHover] = useState<number | null>(null);
  const run = useRef(0);
  const chosen = sys?.models.find((m) => m.key === model && m.available)?.key ?? sys?.default_model ?? "";

  const detect = useCallback(async (f: File, m: string) => {
    const id = ++run.current;
    setBusy(true);
    setError(null);
    try {
      const r = await api.detect(f, m);
      if (id === run.current) setResult(r);
    } catch (e) {
      if (id === run.current) {
        setResult(null);
        setError(e instanceof Error ? e.message : String(e));
      }
    } finally {
      if (id === run.current) setBusy(false);
    }
  }, []);

  const pick = (f: File) => {
    if (sys && f.size > sys.limits.image_mb * 1024 ** 2) {
      setError(`This image is ${bytes(f.size)}; the limit is ${sys.limits.image_mb} MB.`);
      return;
    }
    setUrl((old) => {
      if (old) URL.revokeObjectURL(old);
      return URL.createObjectURL(f);
    });
    setFile(f);
    setResult(null);
  };

  useEffect(() => {
    if (file && chosen) void detect(file, chosen);
  }, [file, chosen, detect]);

  // paste an image from the clipboard
  useEffect(() => {
    const onPaste = (e: ClipboardEvent) => {
      const f = [...(e.clipboardData?.files ?? [])].find((x) => x.type.startsWith("image/"));
      if (f) pick(f);
    };
    window.addEventListener("paste", onPaste);
    return () => window.removeEventListener("paste", onPaste);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [sys]);

  const shown = useMemo(
    () => (result ? result.detections.filter((d) => d.conf >= (VRU.has(d.name) ? confVru : confOther)) : []),
    [result, confVru, confOther],
  );
  const counts = useMemo(() => {
    const m = new Map<string, number>();
    for (const d of shown) m.set(d.name, (m.get(d.name) ?? 0) + 1);
    return [...m.entries()].sort((a, b) => b[1] - a[1]);
  }, [shown]);
  const vruCount = shown.filter((d) => VRU.has(d.name)).length;

  return (
    <>
      <PageHeader
        title="Photo detection"
        subtitle="Runs the same detectors on a single image. A photo has no motion, so it gets a proximity index instead of the video risk score."
      />
      <div className="grid gap-4 xl:grid-cols-[minmax(0,1fr)_360px]">
        <div className="min-w-0 space-y-4">
          <Card className="overflow-hidden">
            {url ? (
              <>
                <PhotoCanvas url={url} dets={boxes ? shown : []} hover={hover} busy={busy} />
                <div className="flex flex-wrap items-center gap-x-4 gap-y-2 px-5 py-3.5">
                  <div className="min-w-0 flex-1">
                    <div className="truncate text-sm font-semibold text-ink">{file?.name}</div>
                    <div className="num mt-0.5 text-xs text-ink-2">
                      {result ? `${result.width}×${result.height} · ${result.model} · ${result.ms.toFixed(0)} ms` : busy ? "Detecting…" : file ? bytes(file.size) : ""}
                    </div>
                  </div>
                  <VideoDrop onFile={pick} accept={ACCEPT}>
                    {(open) => (
                      <Button size="sm" icon={ImagePlus} onClick={open}>
                        Change
                      </Button>
                    )}
                  </VideoDrop>
                  <Button size="sm" icon={Download} disabled={!result} onClick={() => url && result && download(url, shown, file?.name ?? "photo")}>
                    Download
                  </Button>
                  <Button
                    size="sm"
                    variant="ghost"
                    icon={Trash2}
                    onClick={() => {
                      run.current++;
                      setFile(null);
                      setResult(null);
                      setBusy(false);
                      setUrl((old) => {
                        if (old) URL.revokeObjectURL(old);
                        return null;
                      });
                    }}
                  >
                    Remove
                  </Button>
                </div>
              </>
            ) : (
              <VideoDrop onFile={pick} accept={ACCEPT} className="p-5">
                {(open, over) => (
                  <button
                    type="button"
                    onClick={open}
                    className={cx(dropZoneClass(over), "min-h-[380px] py-10")}
                  >
                    <DropHint over={over} title="Drop a road photo, click to choose, or paste with Ctrl+V" sub={`JPG, PNG, WebP, GIF or BMP · up to ${sys?.limits.image_mb ?? 15} MB · processed in memory, never saved`} />
                  </button>
                )}
              </VideoDrop>
            )}
          </Card>
          {error && (
            <Card>
              <ErrorState message={error} onRetry={file && chosen ? () => detect(file, chosen) : undefined} />
            </Card>
          )}
        </div>

        <Card className="divide-y divide-line">
          <div>
            <CardHeader title="Detector" icon={ScanEye} />
            <div className="px-5 pb-5">
              {sys && (
                <Segmented label="Detector" value={chosen} onChange={setModel} options={sys.models.filter((m) => m.available).map((m) => ({ value: m.key, label: m.label }))} />
              )}
              <p className="mt-2 text-xs text-ink-2 first-letter:uppercase">{sys?.models.find((m) => m.key === chosen)?.note}</p>
            </div>
          </div>

          {result?.danger && (
            <div>
              <CardHeader title="Proximity index" hint="How close road users are to the car's path in this photo." icon={AlertTriangle} />
              <div className="px-5 pb-5">
                <RiskGauge value={result.danger.score} threshold={0.7} label={result.danger.level === "hi" ? "High" : result.danger.level === "mid" ? "Medium" : "Low"} caption="high from 0.70" />
                <p className="mt-3 text-xs leading-relaxed text-ink-3">Not a braking prediction: that needs motion, so it needs a video. This index only uses box sizes and positions.</p>
              </div>
            </div>
          )}

          <div>
            <CardHeader title="Detections" hint={result ? `${plural(shown.length, "object")} shown, ${vruCount} vulnerable` : "Results appear after a photo is analysed."} icon={Eye} />
            <div className="px-5 pb-4">
              {counts.map(([name, n]) => (
                <BarRow key={name} label={name} value={n} max={counts[0][1]} display={String(n)} color={classColor(name)} swatch />
              ))}
              {result && counts.length === 0 && <p className="py-4 text-center text-sm text-ink-3">No class above the thresholds.</p>}
            </div>
            {shown.length > 0 && (
              <ul className="max-h-56 overflow-y-auto border-t border-line px-2 py-2" onMouseLeave={() => setHover(null)}>
                {shown.map((d, i) => (
                  <li key={i} onMouseEnter={() => setHover(i)} className={cx("flex items-center gap-2.5 rounded-md px-3 py-1.5 text-[13px]", hover === i && "bg-subtle")}>
                    <span className="size-2 shrink-0 rounded-full" style={{ background: classColor(d.name) }} aria-hidden />
                    <span className="flex-1 truncate text-ink capitalize">{d.name}</span>
                    <span className="num text-xs font-medium text-ink-2">{Math.round(d.conf * 100)}%</span>
                  </li>
                ))}
              </ul>
            )}
          </div>

          <div>
            <CardHeader title="Display" icon={SlidersHorizontal} />
            <div className="space-y-3 px-5 pb-5">
              <Toggle label="Bounding boxes" checked={boxes} onChange={setBoxes} />
              <RangeField label="Vulnerable road users" value={confVru} min={0.05} max={0.95} step={0.05} onChange={setConfVru} format={(v) => pct(v)} />
              <RangeField label="Other objects" value={confOther} min={0.05} max={0.95} step={0.05} onChange={setConfOther} format={(v) => pct(v)} hint="Minimum confidence for a box to be shown and counted." />
            </div>
          </div>
        </Card>
      </div>
    </>
  );
}

function drawDets(ctx: CanvasRenderingContext2D, dets: PhotoDet[], w: number, h: number, hover: number | null) {
  const s = Math.max(0.8, Math.min(3, w / 900));
  ctx.font = `600 ${Math.round(12 * s)}px "Inter Variable", system-ui, sans-serif`;
  ctx.textBaseline = "middle";
  [...dets.keys()]
    .sort((a, b) => dets[a].box[3] - dets[b].box[3])
    .forEach((i) => {
      const d = dets[i];
      const [x1, y1, x2, y2] = d.box;
      const color = classColor(d.name);
      const hot = hover === i;
      ctx.strokeStyle = color;
      ctx.lineWidth = (hot ? 3 : 1.8) * s;
      ctx.strokeRect(x1 * w, y1 * h, (x2 - x1) * w, (y2 - y1) * h);
      ctx.fillStyle = color + (hot ? "33" : "1c");
      ctx.fillRect(x1 * w, y1 * h, (x2 - x1) * w, (y2 - y1) * h);
      const text = `${d.name} ${Math.round(d.conf * 100)}%`;
      const tw = ctx.measureText(text).width + 10 * s;
      const lh = 18 * s;
      const lx = Math.min(x1 * w, w - tw);
      const ly = y1 * h - lh - 2 * s < 0 ? y1 * h + 2 * s : y1 * h - lh - 2 * s;
      ctx.fillStyle = color;
      ctx.fillRect(lx, ly, tw, lh);
      ctx.fillStyle = "#ffffff";
      ctx.fillText(text, lx + 5 * s, ly + lh / 2 + 0.5);
    });
}

function PhotoCanvas({ url, dets, hover, busy }: { url: string; dets: PhotoDet[]; hover: number | null; busy: boolean }) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const [img, setImg] = useState<HTMLImageElement | null>(null);
  useEffect(() => {
    const i = new Image();
    i.onload = () => setImg(i);
    i.src = url;
    return () => {
      i.onload = null;
    };
  }, [url]);
  useEffect(() => {
    const cv = canvas.current;
    if (!cv || !img) return;
    const scale = Math.min(1, 1920 / img.naturalWidth);
    cv.width = Math.round(img.naturalWidth * scale);
    cv.height = Math.round(img.naturalHeight * scale);
    const ctx = cv.getContext("2d");
    if (!ctx) return;
    ctx.drawImage(img, 0, 0, cv.width, cv.height);
    drawDets(ctx, dets, cv.width, cv.height, hover);
  }, [img, dets, hover]);
  return (
    <div className="relative grid min-h-[240px] place-items-center bg-stage">
      <canvas ref={canvas} className="max-h-[70vh] max-w-full" role="img" aria-label="Photo with the detected road users outlined" />
      {busy && (
        <div className="absolute inset-0 overflow-hidden bg-black/35" role="status" aria-label="Detecting">
          <div className="animate-sweep absolute inset-y-0 w-1/3 bg-white/15" />
        </div>
      )}
    </div>
  );
}

function download(url: string, dets: PhotoDet[], name: string) {
  const img = new Image();
  img.onload = () => {
    const cv = document.createElement("canvas");
    cv.width = img.naturalWidth;
    cv.height = img.naturalHeight;
    const ctx = cv.getContext("2d");
    if (!ctx) return;
    ctx.drawImage(img, 0, 0);
    drawDets(ctx, dets, cv.width, cv.height, null);
    cv.toBlob((blob) => {
      if (!blob) return;
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = `${name.replace(/\.[^.]+$/, "")}.drivesight.png`;
      a.click();
      setTimeout(() => URL.revokeObjectURL(a.href), 1000);
    }, "image/png");
  };
  img.src = url;
}
