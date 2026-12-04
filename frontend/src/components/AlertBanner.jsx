import React from "react";
import { AlertTriangle, Info, ShieldAlert } from "lucide-react";

export default function AlertBanner({ health }) {
  if (!health) {
    return (
      <div className="banner banner-danger">
        <AlertTriangle size={18} style={{ flexShrink: 0, marginTop: 2 }} />
        <div>
          <strong>Backend API unreachable:</strong> Start the Flask server with{" "}
          <code>python -m backend.app</code> on port 5000.
        </div>
      </div>
    );
  }

  if (!health.model_loaded) {
    return (
      <div className="banner banner-warning">
        <ShieldAlert size={18} style={{ flexShrink: 0, marginTop: 2 }} />
        <div>
          <strong>Trained CNN Model Not Found:</strong> Audio inference is paused until the
          UrbanSound8K model is trained. Place UrbanSound8K in{" "}
          <code>dataset/UrbanSound8K</code> and run <code>python -m ml.train</code>.
        </div>
      </div>
    );
  }

  return (
    <div className="banner banner-info">
      <Info size={18} style={{ flexShrink: 0, marginTop: 2 }} />
      <div>
        <strong>AI Event Awareness Notice:</strong> Sound detections (including Siren and Car
        Horn) represent AI acoustic classifications and require human verification—never treat an
        automated alert as a confirmed road accident or emergency.
      </div>
    </div>
  );
}
