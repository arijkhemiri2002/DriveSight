import { Compass } from "lucide-react";
import { lazy, Suspense } from "react";
import { BrowserRouter, Route, Routes } from "react-router-dom";
import { AppShell } from "@/components/AppShell";
import { Card, EmptyState, LinkButton, Spinner } from "@/components/ui";
import { AppProvider } from "@/state/app";
import Dashboard from "@/pages/Dashboard";

const Analyze = lazy(() => import("@/pages/Analyze"));
const Workspace = lazy(() => import("@/pages/Workspace"));
const Analytics = lazy(() => import("@/pages/Analytics"));
const HistoryPage = lazy(() => import("@/pages/HistoryPage"));
const Snapshot = lazy(() => import("@/pages/Snapshot"));

function NotFound() {
  return (
    <Card>
      <EmptyState icon={Compass} title="This page does not exist" action={<LinkButton to="/" variant="primary">Back to the dashboard</LinkButton>}>
        The address may be mistyped, or the analysis it pointed to was deleted.
      </EmptyState>
    </Card>
  );
}

export default function App() {
  return (
    <BrowserRouter future={{ v7_startTransition: true, v7_relativeSplatPath: true }}>
      <AppProvider>
        <AppShell>
          <Suspense fallback={<Spinner label="Loading…" />}>
            <Routes>
              <Route path="/" element={<Dashboard />} />
              <Route path="/analyze" element={<Analyze />} />
              <Route path="/analysis/:id" element={<Workspace />} />
              <Route path="/analytics" element={<Analytics />} />
              <Route path="/analytics/:id" element={<Analytics />} />
              <Route path="/history" element={<HistoryPage />} />
              <Route path="/snapshot" element={<Snapshot />} />
              <Route path="*" element={<NotFound />} />
            </Routes>
          </Suspense>
        </AppShell>
      </AppProvider>
    </BrowserRouter>
  );
}
