import React, { useEffect, useRef, useState } from "react";
import { AlertTriangle, FileAudio, Play, UploadCloud } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api } from "../api/client";
import StatusBadge, { severityToVariant } from "../components/StatusBadge";

export default function AudioClassification({ health, onNewClassification }) {
  const [selectedFile, setSelectedFile] = useState(null);
  const [audioUrl, setAudioUrl] = useState("");
  const [isDragging, setIsDragging] = useState(false);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [result, setResult] = useState(null);
  const [errorMsg, setErrorMsg] = useState("");
  const fileInputRef = useRef(null);

  useEffect(() => {
    return () => {
      if (audioUrl) URL.revokeObjectURL(audioUrl);
    };
  }, [audioUrl]);

  const handleFileSelect = (file) => {
    if (!file) return;
    const ext = file.name.split(".").pop()?.toLowerCase();
    if (!["wav", "mp3"].includes(ext)) {
      setErrorMsg("Unsupported file format. Please upload a .wav or .mp3 file.");
      return;
    }
    if (audioUrl) URL.revokeObjectURL(audioUrl);
    setSelectedFile(file);
    setAudioUrl(URL.createObjectURL(file));
    setResult(null);
    setErrorMsg("");
  };

  const handleAnalyze = async () => {
    if (!selectedFile) return;
    setIsAnalyzing(true);
    setErrorMsg("");
    try {
      const response = await api.predictFile(selectedFile);
      setResult(response);
      onNewClassification?.();
    } catch (err) {
      setErrorMsg(err.message || "Audio classification failed.");
    } finally {
      setIsAnalyzing(false);
    }
  };

  return (
    <>
      <div className="grid-2">
        <div className="card">
          <div className="card-header">
            <div>
              <div className="card-title">
                <FileAudio size={18} color="#22d3ee" />
                <span>Upload Audio Clip</span>
              </div>
              <p className="card-subtitle">Supported formats: WAV, MP3 (max 20 MB)</p>
            </div>
            <StatusBadge variant="cyan" label="WAV / MP3" />
          </div>

          <div
            className={`dropzone ${isDragging ? "dragging" : ""}`}
            onClick={() => fileInputRef.current?.click()}
            onDragOver={(e) => {
              e.preventDefault();
              setIsDragging(true);
            }}
            onDragLeave={() => setIsDragging(false)}
            onDrop={(e) => {
              e.preventDefault();
              setIsDragging(false);
              const file = e.dataTransfer.files?.[0];
              handleFileSelect(file);
            }}
          >
            <input
              ref={fileInputRef}
              type="file"
              accept=".wav,.mp3,audio/wav,audio/mpeg"
              style={{ display: "none" }}
              onChange={(e) => handleFileSelect(e.target.files?.[0])}
            />
            <UploadCloud size={38} color="#22d3ee" style={{ marginBottom: 10 }} />
            <div style={{ fontWeight: 600, fontSize: "1rem" }}>
              {selectedFile ? selectedFile.name : "Drag & drop audio file here or click to browse"}
            </div>
            <div style={{ color: "#94a3b8", fontSize: "0.82rem", marginTop: 6 }}>
              {selectedFile
                ? `Size: ${(selectedFile.size / 1024).toFixed(1)} KB`
                : "Audio is resampled to 22,050 Hz and converted to a 128-band Mel Spectrogram"}
            </div>
          </div>

          {audioUrl && (
            <div style={{ marginTop: 18 }}>
              <div style={{ fontSize: "0.82rem", color: "#94a3b8", marginBottom: 6 }}>
                Audio Preview Player
              </div>
              <audio controls src={audioUrl} style={{ width: "100%" }} />
            </div>
          )}

          <div style={{ marginTop: 18, display: "flex", gap: 12 }}>
            <button
              className="btn btn-primary"
              onClick={handleAnalyze}
              disabled={!selectedFile || isAnalyzing || !health?.model_loaded}
            >
              <Play size={16} />
              <span>{isAnalyzing ? "Analyzing..." : "Analyze Audio"}</span>
            </button>
          </div>

          {errorMsg && (
            <div className="banner banner-danger" style={{ marginTop: 16 }}>
              <AlertTriangle size={18} />
              <span>{errorMsg}</span>
            </div>
          )}
        </div>

        <div className="card">
          <div className="card-header">
            <div className="card-title">Classification Result</div>
            {result?.alert && (
              <StatusBadge
                variant={severityToVariant(result.alert.severity)}
                label={`Alert: ${result.alert.severity}`}
              />
            )}
          </div>

          {!result ? (
            <div style={{ padding: "80px 0", textAlign: "center", color: "#64748b" }}>
              Upload a WAV or MP3 recording and click <strong>Analyze Audio</strong> to view CNN
              classification probabilities.
            </div>
          ) : (
            <div>
              <div
                style={{
                  background: "rgba(34, 211, 238, 0.08)",
                  border: "1px solid rgba(34, 211, 238, 0.28)",
                  borderRadius: 12,
                  padding: 18,
                  marginBottom: 16,
                }}
              >
                <div style={{ fontSize: "0.78rem", color: "#94a3b8", textTransform: "uppercase" }}>
                  Predicted Sound Class
                </div>
                <div style={{ fontSize: "1.9rem", fontWeight: 700, marginTop: 4 }}>
                  {result.predicted_class}
                </div>
                <div
                  style={{
                    display: "flex",
                    gap: 18,
                    marginTop: 10,
                    flexWrap: "wrap",
                    fontSize: "0.86rem",
                    color: "#cbd5e1",
                  }}
                >
                  <span>
                    Confidence: <strong style={{ color: "#22d3ee" }}>{result.confidence}%</strong>
                  </span>
                  <span>
                    Duration: <strong>{result.audio_duration}s</strong>
                  </span>
                  <span>
                    Timestamp: <strong>{new Date(result.timestamp).toLocaleString()}</strong>
                  </span>
                </div>
              </div>

              {result.alert?.triggered && (
                <div
                  className={`banner ${
                    result.alert.severity === "HIGH"
                      ? "banner-danger"
                      : result.alert.severity === "MEDIUM"
                      ? "banner-warning"
                      : "banner-info"
                  }`}
                  style={{ marginBottom: 14 }}
                >
                  <div>
                    <strong>{result.alert.alert_type}:</strong> {result.alert.message}
                  </div>
                </div>
              )}

              <div style={{ fontSize: "0.8rem", color: "#94a3b8" }}>{result.disclaimer}</div>
            </div>
          )}
        </div>
      </div>

      {result && (
        <div className="card">
          <div className="card-header">
            <div className="card-title">Class Probability Distribution (All 10 Classes)</div>
            <span className="card-subtitle">Softmax confidence scores (%)</span>
          </div>
          <div style={{ width: "100%", height: 320 }}>
            <ResponsiveContainer>
              <BarChart
                data={result.probabilities}
                layout="vertical"
                margin={{ left: 32, right: 20 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" />
                <XAxis type="number" domain={[0, 100]} stroke="#94a3b8" unit="%" fontSize={11} />
                <YAxis
                  type="category"
                  dataKey="label"
                  stroke="#e2e8f0"
                  width={130}
                  fontSize={12}
                />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "#0a1324",
                    border: "1px solid rgba(56,189,248,0.3)",
                    borderRadius: 10,
                  }}
                />
                <Bar dataKey="percentage" fill="#22d3ee" radius={[0, 6, 6, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      )}
    </>
  );
}
