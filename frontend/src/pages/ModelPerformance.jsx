import React, { useEffect, useState } from "react";
import { Award, Cpu, Database, Target, TrendingUp } from "lucide-react";
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api, apiUrl } from "../api/client";
import StatCard from "../components/StatCard";

export default function ModelPerformance() {
  const [metrics, setMetrics] = useState(null);
  const [modelInfo, setModelInfo] = useState(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    Promise.all([api.getModelMetrics(), api.getModelInfo()])
      .then(([m, info]) => {
        setMetrics(m);
        setModelInfo(info);
      })
      .catch(() => {})
      .finally(() => setLoading(false));
  }, []);

  if (loading) {
    return (
      <div className="card" style={{ textAlign: "center", padding: 48, color: "#94a3b8" }}>
        Loading genuine evaluation metrics...
      </div>
    );
  }

  const classes = modelInfo?.classes || [];

  if (!metrics || !metrics.available) {
    return (
      <>
        <div className="card">
          <div className="card-header">
            <div className="card-title">
              <Cpu size={18} color="#f59e0b" />
              <span>Model Performance Not Yet Available</span>
            </div>
          </div>
          <p style={{ color: "#cbd5e1", marginBottom: 14 }}>
            This dashboard strictly displays <strong>real evaluation results</strong> generated
            after training and evaluating the CNN on the UrbanSound8K dataset (never fabricated
            values).
          </p>
          <div className="code-block">
            {`# 1. Place UrbanSound8K under dataset/UrbanSound8K/\n# 2. Train the 2D CNN model (reproducible seed, official fold split):\npython -m ml.train --epochs 50 --batch-size 32\n\n# 3. Re-run evaluation anytime:\npython -m ml.evaluate`}
          </div>
        </div>

        <div className="card">
          <div className="card-header">
            <div className="card-title">
              <Database size={18} color="#22d3ee" />
              <span>UrbanSound8K Dataset & Leakage-Safe Split</span>
            </div>
          </div>
          <p className="card-subtitle" style={{ marginBottom: 14 }}>
            Official 10-fold split: Folds 1–8 for Training, Fold 9 for Validation, Fold 10 for
            Testing. Splitting by official folds guarantees that all slices from the same
            Freesound source recording (<code>fsID</code>) stay in one split.
          </p>
          <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
            {classes.map((cls) => (
              <span key={cls.key} className="badge cyan">
                {cls.index}: {cls.label}
              </span>
            ))}
          </div>
        </div>
      </>
    );
  }

  const history = metrics.training_history || {};
  const epochsCount = (history.loss || []).length;
  const curveData = Array.from({ length: epochsCount }, (_, idx) => ({
    epoch: idx + 1,
    trainAcc: Number(((history.accuracy?.[idx] || 0) * 100).toFixed(2)),
    valAcc: Number(((history.val_accuracy?.[idx] || 0) * 100).toFixed(2)),
    trainLoss: Number((history.loss?.[idx] || 0).toFixed(4)),
    valLoss: Number((history.val_loss?.[idx] || 0).toFixed(4)),
  }));

  return (
    <>
      <div className="grid-4">
        <StatCard
          title="Test Accuracy"
          value={`${(metrics.accuracy * 100).toFixed(2)}%`}
          hint={`Evaluated on ${metrics.test_samples} unseen Fold ${metrics.test_folds?.join(", ")} clips`}
          icon={Award}
          tone="cyan"
        />
        <StatCard
          title="Macro Precision"
          value={`${(metrics.precision_macro * 100).toFixed(2)}%`}
          hint={`Weighted: ${(metrics.precision_weighted * 100).toFixed(2)}%`}
          icon={Target}
          tone="blue"
        />
        <StatCard
          title="Macro Recall"
          value={`${(metrics.recall_macro * 100).toFixed(2)}%`}
          hint={`Weighted: ${(metrics.recall_weighted * 100).toFixed(2)}%`}
          icon={TrendingUp}
          tone="emerald"
        />
        <StatCard
          title="Macro F1-Score"
          value={`${(metrics.f1_macro * 100).toFixed(2)}%`}
          hint={`Weighted: ${(metrics.f1_weighted * 100).toFixed(2)}%`}
          icon={Cpu}
          tone="amber"
        />
      </div>

      {curveData.length > 0 && (
        <div className="grid-2">
          <div className="card">
            <div className="card-header">
              <div className="card-title">Training vs Validation Accuracy</div>
            </div>
            <div style={{ width: "100%", height: 270 }}>
              <ResponsiveContainer>
                <LineChart data={curveData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" />
                  <XAxis dataKey="epoch" stroke="#94a3b8" fontSize={11} />
                  <YAxis domain={[0, 100]} unit="%" stroke="#94a3b8" fontSize={11} />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: "#0a1324",
                      border: "1px solid rgba(56,189,248,0.3)",
                      borderRadius: 10,
                    }}
                  />
                  <Legend />
                  <Line type="monotone" dataKey="trainAcc" name="Train Acc (%)" stroke="#3b82f6" dot={false} strokeWidth={2} />
                  <Line type="monotone" dataKey="valAcc" name="Val Acc (%)" stroke="#22d3ee" dot={false} strokeWidth={2} />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="card">
            <div className="card-header">
              <div className="card-title">Training vs Validation Loss</div>
            </div>
            <div style={{ width: "100%", height: 270 }}>
              <ResponsiveContainer>
                <LineChart data={curveData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" />
                  <XAxis dataKey="epoch" stroke="#94a3b8" fontSize={11} />
                  <YAxis stroke="#94a3b8" fontSize={11} />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: "#0a1324",
                      border: "1px solid rgba(56,189,248,0.3)",
                      borderRadius: 10,
                    }}
                  />
                  <Legend />
                  <Line type="monotone" dataKey="trainLoss" name="Train Loss" stroke="#38bdf8" dot={false} strokeWidth={2} />
                  <Line type="monotone" dataKey="valLoss" name="Val Loss" stroke="#f59e0b" dot={false} strokeWidth={2} />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>
      )}

      <div className="card">
        <div className="card-header">
          <div className="card-title">Per-Class Evaluation Metrics</div>
          <span className="card-subtitle">Generated from evaluation_results/metrics.json</span>
        </div>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Class</th>
                <th>Precision</th>
                <th>Recall</th>
                <th>F1-Score</th>
                <th>Support</th>
              </tr>
            </thead>
            <tbody>
              {(metrics.per_class_metrics || []).map((row) => (
                <tr key={row.key}>
                  <td style={{ fontWeight: 600 }}>{row.label}</td>
                  <td>{(row.precision * 100).toFixed(2)}%</td>
                  <td>{(row.recall * 100).toFixed(2)}%</td>
                  <td>{(row.f1_score * 100).toFixed(2)}%</td>
                  <td>{row.support}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      <div className="grid-2">
        <div className="card">
          <div className="card-header">
            <div className="card-title">Confusion Matrix</div>
          </div>
          <div className="table-wrap">
            <table className="confusion-table">
              <thead>
                <tr>
                  <th>True \ Pred</th>
                  {(metrics.class_labels || []).map((lbl) => (
                    <th key={lbl}>{lbl.slice(0, 8)}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {(metrics.confusion_matrix || []).map((row, rIdx) => (
                  <tr key={metrics.class_labels[rIdx]}>
                    <th style={{ textAlign: "left" }}>{metrics.class_labels[rIdx]}</th>
                    {row.map((val, cIdx) => (
                      <td
                        key={`${rIdx}-${cIdx}`}
                        style={{
                          background:
                            rIdx === cIdx
                              ? "rgba(34, 211, 238, 0.2)"
                              : val > 0
                              ? "rgba(59, 130, 246, 0.08)"
                              : "transparent",
                          fontWeight: rIdx === cIdx ? 700 : 400,
                        }}
                      >
                        {val}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        <div className="card">
          <div className="card-header">
            <div className="card-title">Saved Evaluation Figures</div>
          </div>
          {metrics.artifacts?.confusion_matrix_image && (
            <img
              src={apiUrl(`/api/results/${metrics.artifacts.confusion_matrix_image}`)}
              alt="Confusion Matrix"
              style={{ width: "100%", borderRadius: 10, marginBottom: 14 }}
            />
          )}
          {metrics.artifacts?.training_curves_image && (
            <img
              src={apiUrl(`/api/results/${metrics.artifacts.training_curves_image}`)}
              alt="Training Curves"
              style={{ width: "100%", borderRadius: 10 }}
            />
          )}
        </div>
      </div>

      {modelInfo?.metadata && (
        <div className="card">
          <div className="card-header">
            <div className="card-title">Dataset & Training Configuration</div>
          </div>
          <div className="grid-3" style={{ fontSize: "0.86rem", color: "#cbd5e1" }}>
            <div>
              <strong>Architecture:</strong> {modelInfo.metadata.architecture}
            </div>
            <div>
              <strong>Total Parameters:</strong>{" "}
              {modelInfo.metadata.total_parameters?.toLocaleString()}
            </div>
            <div>
              <strong>Random Seed:</strong> {modelInfo.metadata.random_seed}
            </div>
            <div>
              <strong>Train Folds:</strong> {modelInfo.metadata.train_folds?.join(", ")} (
              {modelInfo.metadata.train_samples} clips)
            </div>
            <div>
              <strong>Val Fold:</strong> {modelInfo.metadata.val_folds?.join(", ")} (
              {modelInfo.metadata.val_samples} clips)
            </div>
            <div>
              <strong>Test Fold:</strong> {modelInfo.metadata.test_folds?.join(", ")} (
              {metrics.test_samples} clips)
            </div>
          </div>
        </div>
      )}
    </>
  );
}
