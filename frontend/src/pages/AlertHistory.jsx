import React, { useEffect, useState } from "react";
import { AlertTriangle, Check, Search } from "lucide-react";
import { api } from "../api/client";
import StatusBadge, { severityToVariant } from "../components/StatusBadge";

export default function AlertHistory() {
  const [alerts, setAlerts] = useState([]);
  const [severity, setSeverity] = useState("ALL");
  const [search, setSearch] = useState("");
  const [loading, setLoading] = useState(false);

  const loadAlerts = async () => {
    setLoading(true);
    try {
      const data = await api.getAlerts({ severity, search, limit: 150 });
      setAlerts(data.items || []);
    } catch {
      setAlerts([]);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadAlerts();
  }, [severity]);

  const handleSearchSubmit = (e) => {
    e.preventDefault();
    loadAlerts();
  };

  const handleAcknowledge = async (id) => {
    try {
      await api.acknowledgeAlert(id);
      setAlerts((prev) =>
        prev.map((item) => (item.id === id ? { ...item, acknowledged: true } : item))
      );
    } catch {
      // ignore transient errors
    }
  };

  return (
    <>
      <div className="banner banner-info">
        <AlertTriangle size={18} style={{ flexShrink: 0, marginTop: 2 }} />
        <div>
          All entries below are <strong>AI-detected sound events</strong> generated when
          predicted probabilities satisfy confidence thresholds and live temporal confirmation.
          They are advisory signals, not confirmed emergency incidents.
        </div>
      </div>

      <div className="card">
        <div className="card-header" style={{ flexWrap: "wrap" }}>
          <div className="card-title">
            <AlertTriangle size={18} color="#fb7185" />
            <span>Alert History</span>
          </div>

          <form
            onSubmit={handleSearchSubmit}
            style={{ display: "flex", gap: 10, flexWrap: "wrap", alignItems: "center" }}
          >
            <div style={{ position: "relative" }}>
              <Search
                size={15}
                style={{
                  position: "absolute",
                  left: 10,
                  top: "50%",
                  transform: "translateY(-50%)",
                  color: "#64748b",
                }}
              />
              <input
                className="input"
                style={{ paddingLeft: 32, width: 220 }}
                placeholder="Search sound or alert..."
                value={search}
                onChange={(e) => setSearch(e.target.value)}
              />
            </div>

            <select
              className="select"
              value={severity}
              onChange={(e) => setSeverity(e.target.value)}
            >
              <option value="ALL">All Severities</option>
              <option value="HIGH">HIGH (Siren)</option>
              <option value="MEDIUM">MEDIUM (Car Horn)</option>
              <option value="LOW">LOW (Environmental)</option>
            </select>

            <button type="submit" className="btn btn-secondary">
              Filter
            </button>
          </form>
        </div>

        {loading ? (
          <div style={{ padding: "36px 0", textAlign: "center", color: "#94a3b8" }}>
            Loading alert history...
          </div>
        ) : alerts.length === 0 ? (
          <div style={{ padding: "42px 0", textAlign: "center", color: "#64748b" }}>
            No alerts match the current filter.
          </div>
        ) : (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Severity</th>
                  <th>Alert Type</th>
                  <th>Sound Class</th>
                  <th>Confidence</th>
                  <th>Source</th>
                  <th>Timestamp</th>
                  <th>Status</th>
                </tr>
              </thead>
              <tbody>
                {alerts.map((al) => (
                  <tr key={al.id}>
                    <td>
                      <StatusBadge
                        variant={severityToVariant(al.alert_severity)}
                        label={al.alert_severity}
                      />
                    </td>
                    <td>
                      <div style={{ fontWeight: 600 }}>{al.alert_type}</div>
                      <div style={{ fontSize: "0.78rem", color: "#94a3b8" }}>{al.message}</div>
                    </td>
                    <td>{al.sound_category}</td>
                    <td>{al.confidence}%</td>
                    <td>
                      <StatusBadge
                        variant={al.input_type === "live_mic" ? "cyan" : "neutral"}
                        label={al.input_type === "live_mic" ? "Live Mic" : "Upload"}
                      />
                    </td>
                    <td style={{ fontSize: "0.8rem", color: "#94a3b8" }}>
                      {new Date(al.timestamp).toLocaleString()}
                    </td>
                    <td>
                      {al.acknowledged ? (
                        <StatusBadge variant="emerald" label="Acknowledged" />
                      ) : (
                        <button
                          className="btn btn-secondary"
                          style={{ padding: "5px 10px", fontSize: "0.78rem" }}
                          onClick={() => handleAcknowledge(al.id)}
                        >
                          <Check size={14} />
                          <span>Acknowledge</span>
                        </button>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </>
  );
}
