import React from "react";
import { Menu, RefreshCw } from "lucide-react";
import StatusBadge from "./StatusBadge";

export default function Header({ health, onToggleMobile, onRefresh }) {
  const apiOnline = Boolean(health && health.status === "ok");
  const modelReady = Boolean(health && health.model_loaded);

  return (
    <header className="top-header">
      <div className="header-left">
        <button className="mobile-menu-btn" onClick={onToggleMobile} aria-label="Open navigation">
          <Menu size={20} />
        </button>
        <div>
          <h1 className="header-title">SMART CITY AUDIO INTELLIGENCE</h1>
          <p className="header-subtitle">
            Real-Time Audio Classification for Intelligent Traffic and Road Monitoring
          </p>
        </div>
      </div>

      <div className="header-status-group">
        <StatusBadge
          variant={apiOnline ? "emerald" : "rose"}
          label={apiOnline ? "API Online" : "API Offline"}
        />
        <StatusBadge
          variant={modelReady ? "cyan" : "amber"}
          label={modelReady ? "CNN Model Ready" : "Model Not Trained"}
        />
        <button className="btn btn-secondary" onClick={onRefresh} style={{ padding: "7px 12px" }}>
          <RefreshCw size={15} />
          <span>Refresh</span>
        </button>
      </div>
    </header>
  );
}
