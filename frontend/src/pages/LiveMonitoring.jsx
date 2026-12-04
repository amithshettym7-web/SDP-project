import React, { useEffect, useRef, useState } from "react";
import {
  AlertTriangle,
  Mic,
  MicOff,
  Radio,
  Settings2,
  Sliders,
  Volume2,
} from "lucide-react";
import { api } from "../api/client";
import AudioWaveform from "../components/AudioWaveform";
import StatusBadge, { severityToVariant } from "../components/StatusBadge";
import { encodeWavBlob } from "../utils/wavEncoder";

const CHUNK_SECONDS = 3;

export default function LiveMonitoring({ health, onNewClassification }) {
  const [isMonitoring, setIsMonitoring] = useState(false);
  const [micPermission, setMicPermission] = useState("prompt");
  const [analyserNode, setAnalyserNode] = useState(null);
  const [currentPrediction, setCurrentPrediction] = useState(null);
  const [liveHistory, setLiveHistory] = useState([]);
  const [liveAlerts, setLiveAlerts] = useState([]);
  const [errorMsg, setErrorMsg] = useState("");
  const [isSending, setIsSending] = useState(false);

  const [alertConfig, setAlertConfig] = useState({
    high_threshold: 0.65,
    medium_threshold: 0.6,
    low_threshold: 0.55,
    temporal_confirmations: 2,
  });
  const [configSavedMsg, setConfigSavedMsg] = useState("");

  const streamRef = useRef(null);
  const audioCtxRef = useRef(null);
  const processorRef = useRef(null);
  const pcmChunksRef = useRef([]);
  const sampleCountRef = useRef(0);
  const isSendingRef = useRef(false);
  const monitoringRef = useRef(false);

  useEffect(() => {
    api
      .getAlertConfig()
      .then((cfg) => setAlertConfig(cfg))
      .catch(() => {});

    return () => {
      stopMonitoringCleanup();
    };
  }, []);

  const stopMonitoringCleanup = () => {
    monitoringRef.current = false;
    setIsMonitoring(false);

    if (processorRef.current) {
      processorRef.current.disconnect();
      processorRef.current.onaudioprocess = null;
      processorRef.current = null;
    }
    if (audioCtxRef.current) {
      audioCtxRef.current.close().catch(() => {});
      audioCtxRef.current = null;
    }
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }
    pcmChunksRef.current = [];
    sampleCountRef.current = 0;
    setAnalyserNode(null);
  };

  const mergeFloat32Chunks = (chunks, totalSamples) => {
    const merged = new Float32Array(totalSamples);
    let offset = 0;
    for (const chunk of chunks) {
      merged.set(chunk, offset);
      offset += chunk.length;
    }
    return merged;
  };

  const flushChunkToBackend = async (samples, sampleRate) => {
    if (!monitoringRef.current || isSendingRef.current) return;
    isSendingRef.current = true;
    setIsSending(true);
    try {
      const wavBlob = encodeWavBlob(samples, sampleRate);
      const result = await api.predictLiveChunk(wavBlob, `live_${Date.now()}.wav`);
      setCurrentPrediction(result);
      setErrorMsg("");

      if (!result.is_silent) {
        setLiveHistory((prev) => [result, ...prev].slice(0, 20));
        if (result.alert?.triggered) {
          setLiveAlerts((prev) => [result.alert, ...prev].slice(0, 12));
        }
        onNewClassification?.();
      }
    } catch (err) {
      setErrorMsg(err.message || "Failed to classify live audio chunk.");
    } finally {
      isSendingRef.current = false;
      setIsSending(false);
    }
  };

  const handleStartMonitoring = async () => {
    setErrorMsg("");
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      setMicPermission("unsupported");
      setErrorMsg("Browser microphone API (getUserMedia) is unavailable in this environment.");
      return;
    }

    try {
      await api.resetAlertBuffer().catch(() => {});
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: false,
          noiseSuppression: false,
          autoGainControl: true,
        },
      });
      setMicPermission("granted");
      streamRef.current = stream;

      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      const audioCtx = new AudioCtx();
      audioCtxRef.current = audioCtx;
      const sampleRate = audioCtx.sampleRate;

      const source = audioCtx.createMediaStreamSource(stream);
      const analyser = audioCtx.createAnalyser();
      analyser.fftSize = 2048;
      source.connect(analyser);
      setAnalyserNode(analyser);

      // Capture raw mono PCM chunks and encode as WAV for cross-platform compatibility
      const processor = audioCtx.createScriptProcessor(4096, 1, 1);
      processorRef.current = processor;
      pcmChunksRef.current = [];
      sampleCountRef.current = 0;

      const targetChunkSamples = Math.floor(sampleRate * CHUNK_SECONDS);

      processor.onaudioprocess = (event) => {
        if (!monitoringRef.current) return;
        const input = event.inputBuffer.getChannelData(0);
        const copy = new Float32Array(input.length);
        copy.set(input);
        pcmChunksRef.current.push(copy);
        sampleCountRef.current += copy.length;

        if (sampleCountRef.current >= targetChunkSamples) {
          const captured = mergeFloat32Chunks(pcmChunksRef.current, sampleCountRef.current);
          pcmChunksRef.current = [];
          sampleCountRef.current = 0;
          flushChunkToBackend(captured, sampleRate);
        }
      };

      // Connect through a zero-gain node to keep ScriptProcessor active without speaker feedback
      const silentGain = audioCtx.createGain();
      silentGain.gain.value = 0;
      source.connect(processor);
      processor.connect(silentGain);
      silentGain.connect(audioCtx.destination);

      monitoringRef.current = true;
      setIsMonitoring(true);
    } catch (err) {
      setMicPermission("denied");
      setErrorMsg(
        err.name === "NotAllowedError"
          ? "Microphone permission was denied. Allow microphone access in browser settings."
          : `Could not start microphone capture: ${err.message}`
      );
      stopMonitoringCleanup();
    }
  };

  const handleStopMonitoring = () => {
    stopMonitoringCleanup();
  };

  const handleSaveConfig = async () => {
    try {
      const updated = await api.updateAlertConfig(alertConfig);
      setAlertConfig(updated);
      setConfigSavedMsg("Alert thresholds updated.");
      setTimeout(() => setConfigSavedMsg(""), 3000);
    } catch (err) {
      setErrorMsg(err.message);
    }
  };

  const permVariant =
    micPermission === "granted"
      ? "emerald"
      : micPermission === "denied" || micPermission === "unsupported"
      ? "rose"
      : "neutral";

  return (
    <>
      <div className="card">
        <div className="card-header">
          <div>
            <div className="card-title">
              <Radio size={18} color="#22d3ee" />
              <span>Real-Time Microphone Capture</span>
            </div>
            <p className="card-subtitle">
              Captures {CHUNK_SECONDS}-second mono PCM WAV audio windows and runs CNN inference
              via Flask REST API.
            </p>
          </div>
          <div style={{ display: "flex", gap: 10, alignItems: "center", flexWrap: "wrap" }}>
            <StatusBadge variant={permVariant} label={`Mic Permission: ${micPermission}`} />
            <StatusBadge
              variant={isMonitoring ? "emerald" : "neutral"}
              label={isMonitoring ? (isSending ? "Analyzing Chunk..." : "Monitoring Active") : "Stopped"}
            />
          </div>
        </div>

        <div style={{ display: "flex", gap: 12, marginBottom: 18, flexWrap: "wrap" }}>
          <button
            className="btn btn-primary"
            onClick={handleStartMonitoring}
            disabled={isMonitoring || !health?.model_loaded}
          >
            <Mic size={17} />
            <span>Start Monitoring</span>
          </button>
          <button className="btn btn-danger" onClick={handleStopMonitoring} disabled={!isMonitoring}>
            <MicOff size={17} />
            <span>Stop Monitoring</span>
          </button>
        </div>

        {!health?.model_loaded && (
          <div className="banner banner-warning" style={{ marginBottom: 16 }}>
            <AlertTriangle size={18} />
            <span>
              Live classification requires a trained model. Run <code>python -m ml.train</code>{" "}
              first.
            </span>
          </div>
        )}

        {errorMsg && (
          <div className="banner banner-danger" style={{ marginBottom: 16 }}>
            <AlertTriangle size={18} />
            <span>{errorMsg}</span>
          </div>
        )}

        <AudioWaveform analyserNode={analyserNode} isActive={isMonitoring} />
      </div>

      <div className="grid-2">
        <div className="card">
          <div className="card-header">
            <div className="card-title">
              <Volume2 size={18} color="#38bdf8" />
              <span>Current Detected Sound</span>
            </div>
            {currentPrediction && (
              <StatusBadge
                variant={
                  currentPrediction.is_silent
                    ? "neutral"
                    : severityToVariant(currentPrediction.alert?.severity)
                }
                label={
                  currentPrediction.is_silent
                    ? "SILENT"
                    : `${currentPrediction.alert?.severity || "NONE"}`
                }
              />
            )}
          </div>

          {!currentPrediction ? (
            <div style={{ padding: "40px 0", textAlign: "center", color: "#64748b" }}>
              Waiting for first {CHUNK_SECONDS}-second audio chunk...
            </div>
          ) : (
            <div>
              <div style={{ fontSize: "2rem", fontWeight: 700, color: "#f8fafc" }}>
                {currentPrediction.is_silent
                  ? "Ambient Silence"
                  : currentPrediction.predicted_class}
              </div>
              <div style={{ color: "#22d3ee", fontSize: "1.1rem", fontWeight: 600, marginBottom: 12 }}>
                Confidence: {currentPrediction.confidence}%
              </div>
              {currentPrediction.alert?.status === "pending_confirmation" && (
                <div className="banner banner-warning" style={{ marginBottom: 14 }}>
                  <span>{currentPrediction.alert.message}</span>
                </div>
              )}

              <div style={{ display: "flex", flexDirection: "column", gap: 8, marginTop: 12 }}>
                {currentPrediction.probabilities.slice(0, 5).map((item) => (
                  <div key={item.key}>
                    <div
                      style={{
                        display: "flex",
                        justifyContent: "space-between",
                        fontSize: "0.82rem",
                        marginBottom: 4,
                      }}
                    >
                      <span>{item.label}</span>
                      <span style={{ color: "#94a3b8" }}>{item.percentage}%</span>
                    </div>
                    <div className="progress-bar-bg">
                      <div
                        className="progress-bar-fill"
                        style={{ width: `${Math.min(100, item.percentage)}%` }}
                      />
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>

        <div className="card">
          <div className="card-header">
            <div className="card-title">
              <AlertTriangle size={18} color="#fb7185" />
              <span>Live Alert Notifications</span>
            </div>
            <span className="card-subtitle">AI-detected sound events</span>
          </div>

          {liveAlerts.length === 0 ? (
            <div style={{ padding: "32px 0", textAlign: "center", color: "#64748b" }}>
              No confirmed alerts in this live session yet.
            </div>
          ) : (
            <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
              {liveAlerts.map((al, i) => (
                <div
                  key={`${al.timestamp}-${i}`}
                  className={`banner ${
                    al.severity === "HIGH"
                      ? "banner-danger"
                      : al.severity === "MEDIUM"
                      ? "banner-warning"
                      : "banner-info"
                  }`}
                >
                  <div style={{ flex: 1 }}>
                    <div style={{ display: "flex", justifyContent: "space-between", gap: 8 }}>
                      <strong>
                        {al.alert_type} ({al.sound_category})
                      </strong>
                      <StatusBadge variant={severityToVariant(al.severity)} label={al.severity} />
                    </div>
                    <div style={{ fontSize: "0.8rem", marginTop: 4 }}>{al.message}</div>
                    <div style={{ fontSize: "0.75rem", opacity: 0.8, marginTop: 4 }}>
                      Confidence: {al.confidence}% • {new Date(al.timestamp).toLocaleTimeString()}
                    </div>
                  </div>
                </div>
              ))}
            </div>
          )}

          <div style={{ marginTop: 22, paddingTop: 16, borderTop: "1px solid rgba(148,163,184,0.15)" }}>
            <div className="card-title" style={{ fontSize: "0.92rem", marginBottom: 12 }}>
              <Sliders size={16} color="#38bdf8" />
              <span>Alert Thresholds & Temporal Confirmation</span>
            </div>
            <div className="grid-2" style={{ gap: 10 }}>
              <label style={{ fontSize: "0.8rem", color: "#94a3b8" }}>
                HIGH (Siren) Threshold
                <input
                  type="number"
                  step="0.05"
                  min="0.1"
                  max="0.99"
                  className="input"
                  style={{ width: "100%", marginTop: 4 }}
                  value={alertConfig.high_threshold}
                  onChange={(e) =>
                    setAlertConfig({ ...alertConfig, high_threshold: Number(e.target.value) })
                  }
                />
              </label>
              <label style={{ fontSize: "0.8rem", color: "#94a3b8" }}>
                MEDIUM (Car Horn) Threshold
                <input
                  type="number"
                  step="0.05"
                  min="0.1"
                  max="0.99"
                  className="input"
                  style={{ width: "100%", marginTop: 4 }}
                  value={alertConfig.medium_threshold}
                  onChange={(e) =>
                    setAlertConfig({ ...alertConfig, medium_threshold: Number(e.target.value) })
                  }
                />
              </label>
              <label style={{ fontSize: "0.8rem", color: "#94a3b8" }}>
                LOW Threshold
                <input
                  type="number"
                  step="0.05"
                  min="0.1"
                  max="0.99"
                  className="input"
                  style={{ width: "100%", marginTop: 4 }}
                  value={alertConfig.low_threshold}
                  onChange={(e) =>
                    setAlertConfig({ ...alertConfig, low_threshold: Number(e.target.value) })
                  }
                />
              </label>
              <label style={{ fontSize: "0.8rem", color: "#94a3b8" }}>
                Consecutive Confirmations
                <input
                  type="number"
                  min="1"
                  max="10"
                  className="input"
                  style={{ width: "100%", marginTop: 4 }}
                  value={alertConfig.temporal_confirmations}
                  onChange={(e) =>
                    setAlertConfig({
                      ...alertConfig,
                      temporal_confirmations: Number(e.target.value),
                    })
                  }
                />
              </label>
            </div>
            <div style={{ display: "flex", alignItems: "center", gap: 12, marginTop: 12 }}>
              <button className="btn btn-secondary" onClick={handleSaveConfig}>
                <Settings2 size={15} />
                <span>Apply Thresholds</span>
              </button>
              {configSavedMsg && (
                <span style={{ fontSize: "0.82rem", color: "#34d399" }}>{configSavedMsg}</span>
              )}
            </div>
          </div>
        </div>
      </div>

      <div className="card">
        <div className="card-header">
          <div className="card-title">Live Prediction History</div>
          <span className="card-subtitle">Non-silent chunks from current session</span>
        </div>
        {liveHistory.length === 0 ? (
          <div style={{ color: "#64748b", padding: "18px 0" }}>
            No non-silent live predictions captured yet.
          </div>
        ) : (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Time</th>
                  <th>Predicted Class</th>
                  <th>Confidence</th>
                  <th>RMS Energy</th>
                  <th>Alert Status</th>
                </tr>
              </thead>
              <tbody>
                {liveHistory.map((item, idx) => (
                  <tr key={`${item.timestamp}-${idx}`}>
                    <td>{new Date(item.timestamp).toLocaleTimeString()}</td>
                    <td style={{ fontWeight: 600 }}>{item.predicted_class}</td>
                    <td>{item.confidence}%</td>
                    <td>{item.rms_energy}</td>
                    <td>
                      <StatusBadge
                        variant={severityToVariant(item.alert?.severity)}
                        label={`${item.alert?.severity || "NONE"} (${item.alert?.status})`}
                      />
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
