import React from "react";
import { Cpu, Layers, ShieldCheck, Users } from "lucide-react";

export default function AboutProject() {
  return (
    <>
      <div className="card">
        <div className="card-header">
          <div className="card-title">
            <Cpu size={18} color="#22d3ee" />
            <span>Project Overview</span>
          </div>
        </div>
        <p style={{ color: "#cbd5e1", lineHeight: 1.7 }}>
          <strong>Smart City Audio Intelligence</strong> is an end-to-end deep learning system for
          environmental sound classification in intelligent traffic and road monitoring. Using a
          2D Convolutional Neural Network (CNN) trained on Mel Spectrograms from the UrbanSound8K
          dataset, the platform classifies live microphone streams and uploaded audio recordings
          across 10 urban sound classes and triggers confidence-gated, temporally confirmed alerts.
        </p>
      </div>

      <div className="grid-2">
        <div className="card">
          <div className="card-header">
            <div className="card-title">Problem Statement</div>
          </div>
          <p style={{ color: "#cbd5e1", fontSize: "0.92rem", lineHeight: 1.65 }}>
            Traditional road monitoring relies almost exclusively on cameras and inductive loop
            sensors, which degrade in fog, heavy rain, night conditions, or occluded intersections.
            Acoustic sensing provides an affordable, privacy-preserving complementary modality that
            detects sirens, traffic horns, idling engines, and road construction sounds in real
            time.
          </p>
        </div>

        <div className="card">
          <div className="card-header">
            <div className="card-title">Key Objectives</div>
          </div>
          <ul style={{ paddingLeft: 18, color: "#cbd5e1", fontSize: "0.92rem", lineHeight: 1.75 }}>
            <li>Build a leakage-free UrbanSound8K CNN pipeline using official dataset folds.</li>
            <li>Convert 4-second audio windows into normalized 128-band Mel Spectrograms.</li>
            <li>Support both live browser microphone streaming and WAV/MP3 file uploads.</li>
            <li>Persist classification & alert history in SQLite for smart-city analytics.</li>
            <li>Clearly distinguish AI predictions from verified real-world emergencies.</li>
          </ul>
        </div>
      </div>

      <div className="grid-2">
        <div className="card">
          <div className="card-header">
            <div className="card-title">
              <Layers size={18} color="#38bdf8" />
              <span>System Architecture</span>
            </div>
          </div>
          <div className="code-block">
            {`Microphone / Audio Upload
          |
          v
React Frontend (Vite + Recharts)
          |
          v
Flask REST API + Validation
          |
          v
Audio Preprocessing (22,050 Hz, 4s)
          |
          v
Mel Spectrogram Extraction (128x173x1)
          |
          v
Trained 2D CNN Model (TensorFlow/Keras)
          |
          v
Sound Classification + Alert Processing
          |
          v
SQLite Database -> React Dashboard`}
          </div>
        </div>

        <div className="card">
          <div className="card-header">
            <div className="card-title">
              <ShieldCheck size={18} color="#10b981" />
              <span>Responsible AI & Limitations</span>
            </div>
          </div>
          <ul style={{ paddingLeft: 18, color: "#cbd5e1", fontSize: "0.9rem", lineHeight: 1.75 }}>
            <li>
              <strong>Siren != Ambulance:</strong> UrbanSound8K labels generic siren acoustics; the
              model cannot distinguish ambulance, police, or fire sirens.
            </li>
            <li>
              <strong>No Accident Detection:</strong> Acoustic classification alone cannot confirm
              specific vehicles or verify road collisions.
            </li>
            <li>
              <strong>Temporal Confirmation:</strong> Live alerts require consecutive high-confidence
              frames to avoid single-chunk false alarms.
            </li>
          </ul>
        </div>
      </div>

      <div className="grid-2">
        <div className="card">
          <div className="card-header">
            <div className="card-title">Technologies Used</div>
          </div>
          <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
            {[
              "Python",
              "TensorFlow / Keras",
              "2D CNN",
              "Librosa",
              "NumPy & Pandas",
              "Scikit-learn",
              "Matplotlib & Seaborn",
              "Flask & Flask-CORS",
              "SQLite",
              "React.js & Vite",
              "Recharts",
              "Lucide Icons",
            ].map((tech) => (
              <span key={tech} className="badge cyan">
                {tech}
              </span>
            ))}
          </div>
        </div>

        <div className="card">
          <div className="card-header">
            <div className="card-title">
              <Users size={18} color="#22d3ee" />
              <span>Project Team & Future Scope</span>
            </div>
          </div>
          <p style={{ color: "#cbd5e1", fontSize: "0.9rem", marginBottom: 10 }}>
            <strong>Team Members:</strong> Kishan K R, Amith Shetty M
          </p>
          <p style={{ color: "#94a3b8", fontSize: "0.86rem", lineHeight: 1.65 }}>
            <strong>Future Enhancements:</strong> Edge deployment on Raspberry Pi road nodes,
            multi-microphone direction-of-arrival estimation, YamNet/PANN transfer learning, and
            fusion with CCTV traffic feeds.
          </p>
        </div>
      </div>
    </>
  );
}
