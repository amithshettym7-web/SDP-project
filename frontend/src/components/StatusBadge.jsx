import React from "react";

export default function StatusBadge({ label, variant = "neutral" }) {
  return <span className={`badge ${variant}`}>{label}</span>;
}

export function severityToVariant(severity) {
  const s = (severity || "").toUpperCase();
  if (s === "HIGH") return "high";
  if (s === "MEDIUM") return "medium";
  if (s === "LOW") return "low";
  return "neutral";
}
