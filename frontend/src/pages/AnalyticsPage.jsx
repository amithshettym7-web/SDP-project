import React from "react";
import { BarChart3 } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Line,
  LineChart,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

const PIE_COLORS = [
  "#22d3ee",
  "#3b82f6",
  "#f43f5e",
  "#f59e0b",
  "#10b981",
  "#8b5cf6",
  "#ec4899",
  "#06b6d4",
  "#6366f1",
  "#14b8a6",
];

export default function AnalyticsPage({ analytics }) {
  const classDist = analytics?.class_distribution || [];
  const confDist = analytics?.confidence_distribution || [];
  const activity = (analytics?.recent_activity || []).map((item, idx) => ({
    sample: `#${idx + 1}`,
    time: new Date(item.timestamp).toLocaleTimeString([], {
      hour: "2-digit",
      minute: "2-digit",
    }),
    confidence: item.confidence,
    label: item.predicted_class,
  }));

  return (
    <>
      <div className="grid-2">
        <div className="card">
          <div className="card-header">
            <div className="card-title">
              <BarChart3 size={18} color="#22d3ee" />
              <span>Sound Distribution (Pie Chart)</span>
            </div>
          </div>
          {classDist.length === 0 ? (
            <div style={{ padding: "60px 0", textAlign: "center", color: "#64748b" }}>
              No classification records available yet.
            </div>
          ) : (
            <div style={{ width: "100%", height: 300 }}>
              <ResponsiveContainer>
                <PieChart>
                  <Pie
                    data={classDist}
                    dataKey="count"
                    nameKey="predicted_class"
                    cx="50%"
                    cy="50%"
                    outerRadius={95}
                    label
                  >
                    {classDist.map((entry, idx) => (
                      <Cell key={entry.class_key} fill={PIE_COLORS[idx % PIE_COLORS.length]} />
                    ))}
                  </Pie>
                  <Tooltip
                    contentStyle={{
                      backgroundColor: "#0a1324",
                      border: "1px solid rgba(56,189,248,0.3)",
                      borderRadius: 10,
                    }}
                  />
                  <Legend />
                </PieChart>
              </ResponsiveContainer>
            </div>
          )}
        </div>

        <div className="card">
          <div className="card-header">
            <div className="card-title">Classification Counts (Bar Chart)</div>
          </div>
          {classDist.length === 0 ? (
            <div style={{ padding: "60px 0", textAlign: "center", color: "#64748b" }}>
              No classification records available yet.
            </div>
          ) : (
            <div style={{ width: "100%", height: 300 }}>
              <ResponsiveContainer>
                <BarChart data={classDist} margin={{ bottom: 28 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" />
                  <XAxis
                    dataKey="predicted_class"
                    stroke="#94a3b8"
                    fontSize={11}
                    angle={-25}
                    textAnchor="end"
                    interval={0}
                  />
                  <YAxis stroke="#94a3b8" allowDecimals={false} fontSize={11} />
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
      </div>

      <div className="grid-2">
        <div className="card">
          <div className="card-header">
            <div className="card-title">Detection Activity (Line Chart)</div>
            <span className="card-subtitle">Confidence across recent classifications</span>
          </div>
          {activity.length === 0 ? (
            <div style={{ padding: "50px 0", textAlign: "center", color: "#64748b" }}>
              Activity timeline will populate once audio samples are classified.
            </div>
          ) : (
            <div style={{ width: "100%", height: 270 }}>
              <ResponsiveContainer>
                <LineChart data={activity}>
                  <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" />
                  <XAxis dataKey="sample" stroke="#94a3b8" fontSize={11} />
                  <YAxis domain={[0, 100]} stroke="#94a3b8" unit="%" fontSize={11} />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: "#0a1324",
                      border: "1px solid rgba(56,189,248,0.3)",
                      borderRadius: 10,
                    }}
                  />
                  <Line
                    type="monotone"
                    dataKey="confidence"
                    stroke="#22d3ee"
                    strokeWidth={2.3}
                    dot={{ r: 3 }}
                  />
                </LineChart>
              </ResponsiveContainer>
            </div>
          )}
        </div>

        <div className="card">
          <div className="card-header">
            <div className="card-title">Prediction Confidence Distribution</div>
            <span className="card-subtitle">Histogram across confidence intervals</span>
          </div>
          <div style={{ width: "100%", height: 270 }}>
            <ResponsiveContainer>
              <BarChart data={confDist}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" />
                <XAxis dataKey="range" stroke="#94a3b8" fontSize={11} />
                <YAxis stroke="#94a3b8" allowDecimals={false} fontSize={11} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "#0a1324",
                    border: "1px solid rgba(56,189,248,0.3)",
                    borderRadius: 10,
                  }}
                />
                <Bar dataKey="count" fill="#22d3ee" radius={[6, 6, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      <div className="card">
        <div className="card-header">
          <div className="card-title">Class-Wise Statistics</div>
        </div>
        {classDist.length === 0 ? (
          <div style={{ color: "#64748b", padding: "12px 0" }}>No class statistics recorded yet.</div>
        ) : (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Sound Class</th>
                  <th>Total Detections</th>
                  <th>Average Confidence</th>
                  <th>Min Confidence</th>
                  <th>Max Confidence</th>
                </tr>
              </thead>
              <tbody>
                {classDist.map((row) => (
                  <tr key={row.class_key}>
                    <td style={{ fontWeight: 600 }}>{row.predicted_class}</td>
                    <td>{row.count}</td>
                    <td>{row.avg_confidence}%</td>
                    <td>{row.min_confidence}%</td>
                    <td>{row.max_confidence}%</td>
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
