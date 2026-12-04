import React, { useCallback, useEffect, useState } from "react";
import { api } from "./api/client";
import AlertBanner from "./components/AlertBanner";
import Header from "./components/Header";
import Sidebar from "./components/Sidebar";
import AboutProject from "./pages/AboutProject";
import AlertHistory from "./pages/AlertHistory";
import AnalyticsPage from "./pages/AnalyticsPage";
import AudioClassification from "./pages/AudioClassification";
import LiveMonitoring from "./pages/LiveMonitoring";
import ModelPerformance from "./pages/ModelPerformance";
import OverviewDashboard from "./pages/OverviewDashboard";

export default function App() {
  const [activePage, setActivePage] = useState("overview");
  const [mobileOpen, setMobileOpen] = useState(false);
  const [health, setHealth] = useState(null);
  const [analytics, setAnalytics] = useState(null);
  const [history, setHistory] = useState([]);

  const refreshDashboardData = useCallback(async () => {
    try {
      const [h, a, hist] = await Promise.all([
        api.getHealth().catch(() => null),
        api.getAnalytics().catch(() => null),
        api.getHistory({ limit: 30 }).catch(() => ({ items: [] })),
      ]);
      setHealth(h);
      setAnalytics(a);
      setHistory(hist?.items || []);
    } catch {
      // handled gracefully by child banners
    }
  }, []);

  useEffect(() => {
    refreshDashboardData();
    const timer = setInterval(refreshDashboardData, 15000);
    return () => clearInterval(timer);
  }, [refreshDashboardData]);

  const renderPage = () => {
    switch (activePage) {
      case "overview":
        return (
          <OverviewDashboard
            analytics={analytics}
            history={history}
            health={health}
            onNavigate={setActivePage}
          />
        );
      case "live":
        return (
          <LiveMonitoring
            health={health}
            onNewClassification={refreshDashboardData}
          />
        );
      case "classify":
        return (
          <AudioClassification
            health={health}
            onNewClassification={refreshDashboardData}
          />
        );
      case "analytics":
        return <AnalyticsPage analytics={analytics} />;
      case "alerts":
        return <AlertHistory />;
      case "performance":
        return <ModelPerformance />;
      case "about":
        return <AboutProject />;
      default:
        return null;
    }
  };

  return (
    <div className="app-shell">
      <Sidebar
        activePage={activePage}
        onSelectPage={setActivePage}
        mobileOpen={mobileOpen}
        onCloseMobile={() => setMobileOpen(false)}
      />

      <div className="main-wrapper">
        <Header
          health={health}
          onToggleMobile={() => setMobileOpen((prev) => !prev)}
          onRefresh={refreshDashboardData}
        />

        <main className="page-content">
          <AlertBanner health={health} />
          {renderPage()}
        </main>
      </div>
    </div>
  );
}
