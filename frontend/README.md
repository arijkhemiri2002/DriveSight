# DriveSight web app (front end)

React 18 + TypeScript + Vite + Tailwind CSS 4. It talks to the FastAPI server in `../app` through `/api` only.

```bash
npm install
npm run dev        # http://127.0.0.1:5173, proxies /api to http://127.0.0.1:8000 (start the API first)
npm run build      # type-check, then write dist/ (served by FastAPI on port 8000)
npm run typecheck
```

Set `DRIVESIGHT_API` to point the dev proxy at another API address.

## Layout

```text
src/
  main.tsx, App.tsx          entry point and routes
  styles/index.css           design tokens (light and dark), Tailwind theme, shared classes
  state/app.tsx              app state: system info, history, the running analysis job, results and videos of this session
  lib/
    api.ts                   every call to the API (the video upload streams NDJSON progress)
    types.ts                 shapes of the API answers
    risk.ts                  level, alert events and statistics derived from the per-frame score (same rules as app/history.py)
    benchmarks.ts            published evaluation figures, with their source in the repository
    format.ts, hooks.ts      formatting, class colours, small hooks
  components/
    AppShell.tsx             side bar, top bar (history search), mobile drawer, job indicator, the DriveSight logo
    ui.tsx                   Card (panel), Divider, Button, Badge, Stat, Chip, Note, RangeField, Segmented, empty / error / loading states
    charts.tsx               Sparkline, RiskGauge, Donut, BarRow, LevelBar, Histogram, ColumnChart (plain SVG / CSS)
    RiskTimeline.tsx         interactive risk-over-time chart
    VideoStage.tsx           video player + canvas overlay (boxes, labels, track ids, ego-path corridor) and playback clock
    shared.tsx               frame preview with its detections, class icons, drop zone, analysis loader
  pages/
    Dashboard, Analyze, Workspace, Analytics, HistoryPage, Snapshot
```

## Conventions

- The look is flat and light: white panels on a sky-blue page, no gradients or shadows, hairline separators (`<Divider/>`, `divide-line`)
  instead of boxes inside boxes. Group related content in one panel rather than adding a card.
- Colours come from the tokens in `styles/index.css` (`bg-surface`, `text-ink`, `text-high`, ...); switching `data-theme` on `<html>`
  re-colours the whole app. Do not hard-code colours outside the video stage, which is always dark.
- Nothing on screen is invented: numbers come from the API or from `lib/benchmarks.ts`, which names the report each figure is from.
- Without a playable video (an analysis reopened from the history, or a codec the browser cannot play) the workspace replays the
  stored detections on a neutral backdrop; the user can re-attach the file, which stays in the browser.
