export const VRU = new Set(["pedestrian", "rider", "motorcycle", "bicycle"]);

/** One colour per detector class. Warm = vulnerable road users, cool = vehicles, neutral = signals. */
export const CLASS_COLOR: Record<string, string> = {
  pedestrian: "#e5386a",
  rider: "#ee7325",
  motorcycle: "#d99400",
  bicycle: "#c94fc0",
  car: "#2a7df0",
  truck: "#7a5cf0",
  bus: "#0ea5c9",
  "traffic light": "#12a67c",
  "traffic sign": "#6f84a6",
};
export const classColor = (name: string) => CLASS_COLOR[name] ?? "#9aa8c2";

export function clock(sec: number, decimals = 0): string {
  const s = Math.max(0, sec);
  const m = Math.floor(s / 60);
  const rest = s - m * 60;
  const whole = decimals ? rest.toFixed(decimals).padStart(3 + decimals, "0") : String(Math.floor(rest)).padStart(2, "0");
  return `${m}:${whole}`;
}

export function duration(sec: number): string {
  if (sec < 60) return `${sec.toFixed(sec < 10 ? 1 : 0)} s`;
  const m = Math.floor(sec / 60);
  if (m < 60) return `${m} min ${Math.round(sec - m * 60)} s`;
  return `${Math.floor(m / 60)} h ${m % 60} min`;
}

export function bytes(n: number): string {
  if (n < 1024 ** 2) return `${(n / 1024).toFixed(0)} KB`;
  if (n < 1024 ** 3) return `${(n / 1024 ** 2).toFixed(1)} MB`;
  return `${(n / 1024 ** 3).toFixed(2)} GB`;
}

export const pct = (v: number, d = 0) => `${(100 * v).toFixed(d)}%`;
export const score = (v: number) => v.toFixed(2);

export function dateTime(iso: string): string {
  const d = new Date(iso);
  return d.toLocaleString(undefined, { day: "2-digit", month: "short", year: "numeric", hour: "2-digit", minute: "2-digit" });
}

export function relativeTime(iso: string): string {
  const diff = (Date.now() - new Date(iso).getTime()) / 1000;
  if (diff < 60) return "just now";
  if (diff < 3600) return `${Math.floor(diff / 60)} min ago`;
  if (diff < 86400) return `${Math.floor(diff / 3600)} h ago`;
  if (diff < 7 * 86400) return `${Math.floor(diff / 86400)} d ago`;
  return new Date(iso).toLocaleDateString(undefined, { day: "2-digit", month: "short", year: "numeric" });
}

export const plural = (n: number, one: string, many = `${one}s`) => `${n} ${n === 1 ? one : many}`;
export const cap = (s: string) => s.charAt(0).toUpperCase() + s.slice(1);
export const cx = (...parts: (string | false | null | undefined)[]) => parts.filter(Boolean).join(" ");
