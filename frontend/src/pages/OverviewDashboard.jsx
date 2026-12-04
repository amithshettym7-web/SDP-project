import React from "react";
import {
  Activity,
  AlertTriangle,
  Car,
  CheckCircle2,
  Clock,
  Siren,
  Volume2,
} from "lucide-react";
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import StatCard from "../components/StatCard";
import StatusBadge, { severityToVariant } from "../components/StatusBadge";

export default function OverviewDashboard({ analytics, history, health, onNavigate }) {
  const summary = analytics?.summary || {
    total_classifications: 0,
    total_siren_detections: 0,
    total_car_horn_detections: 0,
    total_environmental_detections: 0,
    avg_confidence: 0,
    total_alerts: 0,
  };

  const distribution = analytics?.class_distribution || [];
  const activityData = (analytics?.recent_activity || []).map((item, idx) => ({
    index: `#${idx + 1}`,
    time: new Date(item.timestamp).toLocaleTimeString([], {
      hour: "2-digit",
      minute: "2-digit",
      second: "2-digit",
    }),
    confidence: item.confidence,
    sound: item.predicted_class,
  }));

  return (
    <>
      <div className="grid-4">
        <StatCard
          title="Total Samples Classified"
          value={summary.total_classifications}
          hint={`Avg confidence: ${summary.avg_confidence}%`}
          icon={Activity}
          tone="blue"
        />
        <StatCard
          title="Siren Detections"
          value={summary.total_siren_detections}
          hint="AI-detected siren audio events"
          icon={Siren}
          tone="rose"
        />
        <StatCard
          title="Car Horn Detections"
          value={summary.total_car_horn_detections}
          hint="Traffic horn acoustic patterns"
          icon={Car}
          tone="amber"
        />
        <StatCard
          title="Environmental Sounds"
          value={summary.total_environmental_detections}
          hint="Engine, construction & ambient"
          icon={Volume2}
          tone="cyan"
        />
      </div>

      <div className="grid-3">
        <div className="card">
          <div className="card-header">
            <div className="card-title">
              <CheckCircle2 size={18} color="#22d3ee" />
              <span>Monitoring Status</span>
            </div>
            <StatusBadge
              variant={health?.model_loaded ? "emerald" : "amber"}
              label={health?.model_loaded ? "Inference Ready" : "Training Required"}
            />
          </div>
          <p className="card-subtitle" style={{ marginBottom: 14 }}>
            {health?.model_loaded
              ? "Trained UrbanSound8K CNN model is loaded in memory and ready for real-time microphone or file analysis."
              : "Backend API is running, waiting for trained model weights in saved_models/cnn_urbansound8k.keras."}
          </p>
          <div style={{ display: "flex", gap: 10, flexWrap: "wrap" }}>
            <button className="btn btn-primary" onClick={() => onNavigate("live")}>
              Open Live Monitor
            </button>
            <button className="btn btn-secondary" onClick={() => onNavigate("classify")}>
              Upload Audio
            </button>
          </div>
        </div>

        <div className="card" style={{ gridColumn: "span 2" }}>
          <div className="card-header">
            <div className="card-title">
              <Activity size={18} color="#38bdf8" />
              <span>Live Activity Graph (Confidence Trend)</span>
            </div>
            <span className="card-subtitle">Last {activityData.length} classifications</span>
          </div>
          {activityData.length === 0 ? (
            <div style={{ padding: "48px 0", textAlign: "center", color: "#64748b" }}>
              No classifications recorded yet. Analyze an audio file or start Live Monitoring.
            </div>
          ) : (
            <div style={{ width: "100%", height: 220 }}>
              <ResponsiveContainer>
                <AreaChart data={activityData}>
                  <defs>
                    <linearGradient id="confGrad" x1="0" y1="0" x2="0" y2="1">
                      <stop offset="5%" stopColor="#22d3ee" stopOpacity={0.45} />
                      <stop offset="95%" stopColor="#22d3ee" stopOpacity={0} />
                    </linearGradient>
                  </defs>
                  <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" />
                  <XAxis dataKey="time" stroke="#94a3b8" fontSize={11} />
                  <YAxis domain={[0, 100]} stroke="#94a3b8" fontSize={11} unit="%" />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: "#0a1324",
                      border: "1px solid rgba(56,189,248,0.3)",
                      borderRadius: 10,
                    }}
                  />
                  <Area
                    type="monotone"
                    dataKey="confidence"
                    stroke="#22d3ee"
                    strokeWidth={2.2}
                    fill="url(#confGrad)"
                  />
                </AreaChart>
              </ResponsiveContainer>
            </div>
          )}
        </div>
      </div>

      <div className="grid-2">
        <div className="card">
          <div className="card-header">
            <div className="card-title">
              <AlertTriangle size={18} color="#38bdf8" />
              <span>Sound Classification Distribution</span>
            </div>
            <span className="card-subtitle">Counts per detected class</span>
          </div>
          {distribution.length === 0 ? (
            <div style={{ padding: "56px 0", textAlign: "center", color: "#64748b" }}>
              Classification distribution will appear after processing audio samples.
            </div>
          ) : (
            <div style={{ width: "100%", height: 280 }}>
              <ResponsiveContainer>
                <BarChart data={distribution} margin={{ bottom: 28 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" />
                  <XAxis
                    dataKey="predicted_class"
                    stroke="#94a3b8"
                    fontSize={11}
                    angle={-25}
                    textAnchor="end"
                    interval={0}
                  />
                  <YAxis stroke="#94a3b8" fontSize={11} allowDecimals={false} />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: "#0a1324",
                      border: "1px solid rgba(56,189,248,0.3)",
                      borderRadius: 10,
                    }}
                  />
                  <Bar dataKey="count" fill="#3b82f6" radius={[6, 6, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          )}
        </div>

        <div className="card">
          <div className="card-header">
            <div className="card-title">
              <Clock size={18} color="#22d3ee" />
              <span>Recent Predictions</span>
            </div>
            <button className="btn btn-secondary" style={{ padding: "6px 12px" }} onClick={() => onNavigate("alerts")}>
              View Alerts
            </button>
          </div>
          {history.length === 0 ? (
            <div style={{ padding: "56px 0", textAlign: "center", color: "#64748b" }}>
              No recent predictions stored in SQLite yet.
            </div>
          ) : (
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Sound Class</th>
                    <th>Confidence</th>
                    <th>Source</th>
                    <th>Severity</th>
                    <th>Time</th>
                  </tr>
                </thead>
                <tbody>
                  {history.slice(0, 8).map((row) => (
                    <tr key={row.id}>
                      <td style={{ fontWeight: 600 }}>{row.predicted_class}</td>
                      <td>{row.confidence}%</td>
                      <td>
                        <StatusBadge
                          variant={row.input_type === "live_mic" ? "cyan" : "neutral"}
                          label={row.input_type === "live_mic" ? "Live Mic" : "Upload"}
                        />
                      </td>
                      <td>
                        <StatusBadge
                          variant={severityToVariant(row.alert_severity)}
                          label={row.alert_severity}
                        />
                      </td>
                      <td style={{ color: "#94a3b8", fontSize: "0.8rem" }}>
                        {new Date(row.timestamp).toLocaleTimeString()}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      </div>
    </>
  );
}
