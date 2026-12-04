import React from "react";
import {
  Activity,
  AlertTriangle,
  BarChart3,
  Cpu,
  FileAudio,
  Info,
  LayoutDashboard,
  Radio,
  X,
} from "lucide-react";

const NAV_ITEMS = [
  { id: "overview", label: "Overview Dashboard", icon: LayoutDashboard },
  { id: "live", label: "Live Monitoring", icon: Radio },
  { id: "classify", label: "Audio Classification", icon: FileAudio },
  { id: "analytics", label: "Analytics", icon: BarChart3 },
  { id: "alerts", label: "Alert History", icon: AlertTriangle },
  { id: "performance", label: "Model Performance", icon: Cpu },
  { id: "about", label: "About Project", icon: Info },
];

export default function Sidebar({ activePage, onSelectPage, mobileOpen, onCloseMobile }) {
  return (
    <aside className={`sidebar ${mobileOpen ? "open" : ""}`}>
      <div className="sidebar-brand">
        <div className="brand-icon">
          <Activity size={22} />
        </div>
        <div style={{ flex: 1 }}>
          <div className="brand-title">SMART CITY</div>
          <div className="brand-sub">Audio Intelligence</div>
        </div>
        {mobileOpen && (
          <button className="mobile-menu-btn" onClick={onCloseMobile} aria-label="Close menu">
            <X size={18} />
          </button>
        )}
      </div>

      <nav className="nav-list">
        {NAV_ITEMS.map((item) => {
          const Icon = item.icon;
          const isActive = activePage === item.id;
          return (
            <button
              key={item.id}
              className={`nav-btn ${isActive ? "active" : ""}`}
              onClick={() => {
                onSelectPage(item.id);
                onCloseMobile();
              }}
            >
              <Icon size={18} />
              <span>{item.label}</span>
            </button>
          );
        })}
      </nav>

      <div className="sidebar-footer">
        <div>UrbanSound8K • 2D CNN</div>
        <div style={{ marginTop: 4 }}>AI-Assisted Road Monitoring</div>
      </div>
    </aside>
  );
}
