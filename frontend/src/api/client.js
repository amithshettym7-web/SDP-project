const API_BASE = (import.meta.env.VITE_API_BASE_URL || "").replace(/\/$/, "");

export function apiUrl(path) {
  return `${API_BASE}${path}`;
}

async function request(path, options = {}) {
  const res = await fetch(apiUrl(path), options);
  const contentType = res.headers.get("content-type") || "";
  const data = contentType.includes("application/json")
    ? await res.json()
    : await res.text();

  if (!res.ok) {
    const message =
      typeof data === "object" && data !== null && data.error
        ? data.error
        : `Request failed with status ${res.status}`;
    const error = new Error(message);
    error.status = res.status;
    error.data = data;
    throw error;
  }
  return data;
}

export const api = {
  getHealth: () => request("/api/health"),
  getModelInfo: () => request("/api/model-info"),
  getModelMetrics: () => request("/api/model-metrics"),
  getAnalytics: () => request("/api/analytics"),
  getHistory: ({ limit = 50, inputType = "all", classKey = "all" } = {}) => {
    const params = new URLSearchParams({
      limit: String(limit),
      input_type: inputType,
      class_key: classKey,
    });
    return request(`/api/history?${params.toString()}`);
  },
  getAlerts: ({ limit = 100, severity = "ALL", search = "" } = {}) => {
    const params = new URLSearchParams({
      limit: String(limit),
      severity,
      search,
    });
    return request(`/api/alerts?${params.toString()}`);
  },
  acknowledgeAlert: (alertId) =>
    request(`/api/alerts/${alertId}/acknowledge`, { method: "PATCH" }),
  getAlertConfig: () => request("/api/alert-config"),
  updateAlertConfig: (payload) =>
    request("/api/alert-config", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  resetAlertBuffer: () =>
    request("/api/alerts/reset-buffer", { method: "POST" }),
  predictFile: (file) => {
    const formData = new FormData();
    formData.append("file", file);
    return request("/api/predict", { method: "POST", body: formData });
  },
  predictLiveChunk: (wavBlob, filename = "live_chunk.wav") => {
    const formData = new FormData();
    formData.append("file", wavBlob, filename);
    return request("/api/predict/live", { method: "POST", body: formData });
  },
};
