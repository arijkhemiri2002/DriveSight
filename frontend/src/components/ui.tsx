// Shared building blocks of the DriveSight design system: flat white panels on a sky-blue page,
// hairline separators instead of boxes, blue and cyan accents.
import { AlertTriangle, Info, Loader2, type LucideIcon } from "lucide-react";
import type { ButtonHTMLAttributes, CSSProperties, HTMLAttributes, ReactNode } from "react";
import { Link } from "react-router-dom";
import { cx } from "@/lib/format";
import { LEVELS } from "@/lib/risk";
import type { RiskLevel } from "@/lib/types";

// ---------------------------------------------------------------------------------------------- panel
/** A white panel. Group related content in one panel and separate its parts with <Divider/>. */
export function Card({ className, children, ...rest }: HTMLAttributes<HTMLDivElement>) {
  return (
    <div className={cx("min-w-0 rounded-card bg-surface", className)} {...rest}>
      {children}
    </div>
  );
}

export function CardHeader({ title, hint, action }: { title: string; hint?: ReactNode; action?: ReactNode; icon?: LucideIcon }) {
  return (
    <div className="flex items-start justify-between gap-3 px-5 pt-4 pb-3">
      <div className="min-w-0">
        <h2 className="truncate text-sm font-semibold text-ink">{title}</h2>
        {hint && <p className="mt-0.5 text-xs leading-relaxed text-ink-3">{hint}</p>}
      </div>
      {action && <div className="shrink-0">{action}</div>}
    </div>
  );
}

export function Divider({ className }: { className?: string }) {
  return <hr className={cx("border-0 border-t border-line", className)} />;
}

/** Small "View all →" style link used in panel headers. */
export function HeaderLink({ to, children }: { to: string; children: ReactNode }) {
  return (
    <Link to={to} className="text-xs font-semibold text-brand hover:underline">
      {children}
    </Link>
  );
}

// ---------------------------------------------------------------------------------------------- button
type Variant = "primary" | "secondary" | "ghost" | "danger";
const VARIANT: Record<Variant, string> = {
  primary: "bg-brand text-white hover:brightness-110 active:brightness-95",
  secondary: "bg-surface text-ink border border-line hover:bg-subtle",
  ghost: "text-ink-2 hover:bg-subtle hover:text-ink",
  danger: "bg-high/10 text-high hover:bg-high/15",
};
const SIZE = { sm: "h-8 px-3 text-xs gap-1.5", md: "h-9 px-3.5 text-[13px] gap-2", lg: "h-11 px-5 text-sm gap-2" };

interface ButtonProps extends ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: Variant;
  size?: keyof typeof SIZE;
  icon?: LucideIcon;
  busy?: boolean;
}
const buttonClass = (variant: Variant, size: keyof typeof SIZE, className?: string) =>
  cx(
    "inline-flex shrink-0 items-center justify-center rounded-lg font-semibold whitespace-nowrap transition-colors disabled:opacity-50",
    VARIANT[variant],
    SIZE[size],
    className,
  );

export function Button({ variant = "secondary", size = "md", icon: Icon, busy, className, children, ...rest }: ButtonProps) {
  return (
    <button type="button" className={buttonClass(variant, size, className)} disabled={busy || rest.disabled} {...rest}>
      {busy ? <Loader2 className="size-4 animate-spin" aria-hidden /> : Icon && <Icon className="size-4" aria-hidden />}
      {children}
    </button>
  );
}

export function LinkButton({ to, variant = "secondary", size = "md", icon: Icon, className, children }: {
  to: string; variant?: Variant; size?: keyof typeof SIZE; icon?: LucideIcon; className?: string; children: ReactNode;
}) {
  return (
    <Link to={to} className={buttonClass(variant, size, className)}>
      {Icon && <Icon className="size-4" aria-hidden />}
      {children}
    </Link>
  );
}

export function IconButton({ label, icon: Icon, active, className, ...rest }: ButtonHTMLAttributes<HTMLButtonElement> & { label: string; icon: LucideIcon; active?: boolean }) {
  return (
    <button
      type="button"
      aria-label={label}
      title={label}
      aria-pressed={active}
      className={cx(
        "inline-flex size-9 shrink-0 items-center justify-center rounded-lg transition-colors disabled:opacity-40",
        active ? "bg-brand/10 text-brand" : "text-ink-2 hover:bg-subtle hover:text-ink",
        className,
      )}
      {...rest}
    >
      <Icon className="size-[18px]" aria-hidden />
    </button>
  );
}

// ---------------------------------------------------------------------------------------------- badges
export function Badge({ children, tone = "neutral", className }: { children: ReactNode; tone?: "neutral" | "brand" | "low" | "elevated" | "high"; className?: string }) {
  const tones = {
    neutral: "bg-subtle text-ink-2",
    brand: "bg-brand/10 text-brand",
    low: "bg-low/12 text-low",
    elevated: "bg-elevated/14 text-elevated",
    high: "bg-high/10 text-high",
  };
  return (
    <span className={cx("inline-flex items-center gap-1.5 rounded-md px-2 py-0.5 text-[11px] font-semibold whitespace-nowrap", tones[tone], className)}>
      {children}
    </span>
  );
}

export function LevelBadge({ level, size = "sm" }: { level: RiskLevel; size?: "sm" | "lg" }) {
  const l = LEVELS[level];
  return (
    <span className={cx("inline-flex items-center gap-1.5 rounded-md font-semibold whitespace-nowrap", l.soft, l.text, size === "lg" ? "px-2.5 py-1 text-xs" : "px-2 py-0.5 text-[11px]")}>
      <span className={cx("size-1.5 rounded-full", l.bg)} aria-hidden />
      {l.label}
    </span>
  );
}

// ---------------------------------------------------------------------------------------------- KPI tile
const TONES = {
  brand: { num: "text-brand", icon: "bg-brand/10 text-brand" },
  cyan: { num: "text-brand-2", icon: "bg-brand-2/12 text-brand-2" },
  low: { num: "text-low", icon: "bg-low/12 text-low" },
  elevated: { num: "text-elevated", icon: "bg-elevated/14 text-elevated" },
  high: { num: "text-high", icon: "bg-high/10 text-high" },
  ink: { num: "text-ink", icon: "bg-subtle text-ink-2" },
};

/** Key figure: small label, large coloured number, one line of context, round icon on the right. */
export function Stat({ label, value, sub, icon: Icon, tone = "brand" }: {
  label: string; value: ReactNode; sub?: ReactNode; icon: LucideIcon; tone?: keyof typeof TONES;
}) {
  return (
    <Card className="flex items-center justify-between gap-3 px-4 py-3.5">
      <div className="min-w-0">
        <p className="text-xs leading-tight font-medium text-ink-2">{label}</p>
        <p className={cx("num mt-1 text-[22px] leading-tight font-bold tracking-tight", TONES[tone].num)}>{value}</p>
        {sub && <p className="mt-0.5 text-[11px] leading-tight text-ink-3">{sub}</p>}
      </div>
      <span className={cx("grid size-9 shrink-0 place-items-center rounded-full", TONES[tone].icon)}>
        <Icon className="size-[18px]" aria-hidden />
      </span>
    </Card>
  );
}

// ---------------------------------------------------------------------------------------------- states
export function EmptyState({ icon: Icon, title, children, action }: { icon: LucideIcon; title: string; children?: ReactNode; action?: ReactNode }) {
  return (
    <div className="flex flex-col items-center justify-center px-6 py-12 text-center">
      <span className="grid size-12 place-items-center rounded-full bg-brand/10 text-brand">
        <Icon className="size-6" aria-hidden />
      </span>
      <h3 className="mt-4 text-[15px] font-semibold text-ink">{title}</h3>
      {children && <p className="mt-1.5 max-w-md text-[13px] leading-relaxed text-ink-2">{children}</p>}
      {action && <div className="mt-5">{action}</div>}
    </div>
  );
}

export function ErrorState({ message, onRetry }: { message: string; onRetry?: () => void }) {
  return (
    <div role="alert" className="flex flex-col items-center justify-center px-6 py-10 text-center">
      <span className="grid size-11 place-items-center rounded-full bg-high/10 text-high">
        <AlertTriangle className="size-5" aria-hidden />
      </span>
      <h3 className="mt-3 text-sm font-semibold text-ink">Something went wrong</h3>
      <p className="mt-1 max-w-lg text-[13px] leading-relaxed break-words text-ink-2">{message}</p>
      {onRetry && (
        <Button className="mt-4" size="sm" onClick={onRetry}>
          Try again
        </Button>
      )}
    </div>
  );
}

export function Skeleton({ className, style }: { className?: string; style?: CSSProperties }) {
  return <div className={cx("animate-pulse rounded-card bg-surface/70", className)} style={style} aria-hidden />;
}

export function Spinner({ label }: { label: string }) {
  return (
    <div className="flex items-center justify-center gap-2.5 py-12 text-[13px] text-ink-2" role="status">
      <Loader2 className="size-4 animate-spin text-brand" aria-hidden />
      {label}
    </div>
  );
}

/** A short explanatory note. `tone="warn"` is for limits the user should know before trusting a number. */
export function Note({ children, tone = "info", className }: { children: ReactNode; tone?: "info" | "warn"; className?: string }) {
  return (
    <div className={cx("flex gap-2.5 rounded-lg px-3 py-2.5 text-xs leading-relaxed text-ink-2", tone === "warn" ? "bg-elevated/10" : "bg-subtle", className)}>
      {tone === "warn" ? <AlertTriangle className="mt-px size-4 shrink-0 text-elevated" aria-hidden /> : <Info className="mt-px size-4 shrink-0 text-brand" aria-hidden />}
      <div className="min-w-0">{children}</div>
    </div>
  );
}

// ---------------------------------------------------------------------------------------------- inputs
export function Toggle({ checked, onChange, label, disabled }: { checked: boolean; onChange: (v: boolean) => void; label: string; disabled?: boolean }) {
  return (
    <label className={cx("flex items-center justify-between gap-3 py-1.5 text-[13px]", disabled ? "text-ink-3" : "cursor-pointer text-ink")}>
      <span>{label}</span>
      <button
        type="button"
        role="switch"
        aria-checked={checked}
        aria-label={label}
        disabled={disabled}
        onClick={() => onChange(!checked)}
        className={cx("relative h-[18px] w-8 shrink-0 rounded-full transition-colors", checked ? "bg-brand" : "bg-line", disabled && "opacity-50")}
      >
        <span className={cx("absolute top-0.5 left-0.5 size-3.5 rounded-full bg-white transition-transform", checked && "translate-x-3.5")} />
      </button>
    </label>
  );
}

/** A pressable chip: an on/off option shown inline (overlay options, class filters). */
export function Chip({ on, onClick, children, disabled, swatch }: { on: boolean; onClick: () => void; children: ReactNode; disabled?: boolean; swatch?: string }) {
  return (
    <button
      type="button"
      aria-pressed={on}
      disabled={disabled}
      onClick={onClick}
      className={cx(
        "inline-flex h-7 items-center gap-1.5 rounded-md px-2.5 text-xs font-medium whitespace-nowrap transition-colors disabled:opacity-45",
        on ? "bg-brand/10 text-brand" : "bg-subtle text-ink-3 hover:text-ink-2",
      )}
    >
      {swatch && <span className="size-2 rounded-full" style={{ background: on ? swatch : "var(--ds-ink-3)" }} aria-hidden />}
      {children}
    </button>
  );
}

export function RangeField({ label, value, min, max, step, onChange, format, disabled, hint }: {
  label: string; value: number; min: number; max: number; step: number; onChange: (v: number) => void;
  format: (v: number) => string; disabled?: boolean; hint?: string;
}) {
  const fill = ((value - min) / (max - min)) * 100;
  return (
    <label className="block">
      <span className="flex items-baseline justify-between gap-2 text-[13px] text-ink-2">
        <span>{label}</span>
        <span className="num text-xs font-semibold text-ink">{format(value)}</span>
      </span>
      <input
        type="range"
        className="ds-range"
        style={{ "--fill": `${fill}%` } as CSSProperties}
        min={min}
        max={max}
        step={step}
        value={value}
        disabled={disabled}
        onChange={(e) => onChange(Number(e.target.value))}
      />
      {hint && <span className="block text-[11px] leading-snug text-ink-3">{hint}</span>}
    </label>
  );
}

export function Segmented<T extends string>({ value, onChange, options, label }: {
  value: T; onChange: (v: T) => void; options: { value: T; label: string; icon?: LucideIcon }[]; label: string;
}) {
  return (
    <div role="tablist" aria-label={label} className="inline-flex rounded-lg bg-subtle p-0.5">
      {options.map((o) => (
        <button
          key={o.value}
          type="button"
          role="tab"
          aria-selected={value === o.value}
          onClick={() => onChange(o.value)}
          className={cx(
            "inline-flex h-8 items-center gap-1.5 rounded-md px-3 text-xs font-semibold transition-colors",
            value === o.value ? "bg-brand text-white" : "text-ink-2 hover:text-ink",
          )}
        >
          {o.icon && <o.icon className="size-3.5" aria-hidden />}
          {o.label}
        </button>
      ))}
    </div>
  );
}

// ---------------------------------------------------------------------------------------------- page frame
export function PageHeader({ title, subtitle, actions }: { title: ReactNode; subtitle?: ReactNode; actions?: ReactNode; eyebrow?: ReactNode }) {
  return (
    <div className="mb-5 flex flex-wrap items-end justify-between gap-x-6 gap-y-3">
      <div className="min-w-0">
        <h1 className="truncate text-xl font-semibold text-ink">{title}</h1>
        {subtitle && <p className="mt-1 max-w-3xl text-[13px] leading-relaxed text-ink-2">{subtitle}</p>}
      </div>
      {actions && <div className="flex flex-wrap items-center gap-2">{actions}</div>}
    </div>
  );
}

export function KeyValue({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div className="flex items-baseline justify-between gap-4 border-b border-line py-2 text-[13px] last:border-0">
      <span className="text-ink-2">{label}</span>
      <span className="num min-w-0 text-right font-medium break-words text-ink">{children}</span>
    </div>
  );
}
