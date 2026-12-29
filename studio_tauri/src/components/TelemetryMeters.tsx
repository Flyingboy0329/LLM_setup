import React from "react";

interface RingMeterProps {
  title: string;
  percent: number;
  subtext: string;
}

export const RingMeter: React.FC<RingMeterProps> = ({ title, percent, subtext }) => {
  const clamped = Math.max(0, Math.min(100, percent));
  const r = 46;
  const c = 2 * Math.PI * r;
  const offset = c * (1 - clamped / 100);
  const gradId = React.useId();

  return (
    <div style={{ display: "flex", flexDirection: "column", alignItems: "center", gap: 4 }}>
      <svg width="124" height="124" viewBox="0 0 120 120">
        <defs>
          <linearGradient id={gradId} x1="0%" y1="0%" x2="100%" y2="100%">
            <stop offset="0%" stopColor="var(--accent-1)" />
            <stop offset="100%" stopColor="var(--accent-2)" />
          </linearGradient>
        </defs>
        <circle cx="60" cy="60" r={r} fill="none" stroke="var(--track-bg)" strokeWidth="9" />
        <circle
          cx="60"
          cy="60"
          r={r}
          fill="none"
          stroke={`url(#${gradId})`}
          strokeWidth="9"
          strokeLinecap="round"
          strokeDasharray={c}
          strokeDashoffset={offset}
          transform="rotate(-90 60 60)"
          style={{ transition: "stroke-dashoffset 350ms ease" }}
        />
        <text x="60" y="42" textAnchor="middle" fill="var(--fg-muted)" fontSize="9.5" fontWeight="600">
          {title}
        </text>
        <text x="60" y="66" textAnchor="middle" fill="var(--fg)" fontSize="20" fontWeight="700">
          {Math.round(clamped)}%
        </text>
        <text x="60" y="84" textAnchor="middle" fill="var(--accent-2)" fontSize="9.5" fontWeight="600">
          {subtext}
        </text>
      </svg>
    </div>
  );
};

interface RamTankProps {
  percent: number;
  subtext: string;
}

export const RamTank: React.FC<RamTankProps> = ({ percent, subtext }) => {
  const clamped = Math.max(0, Math.min(100, percent));
  return (
    <div
      style={{
        width: 118,
        height: 118,
        borderRadius: 20,
        background: "var(--track-bg)",
        border: "1px solid var(--glass-border)",
        position: "relative",
        overflow: "hidden",
        display: "flex",
        flexDirection: "column",
        alignItems: "center",
        justifyContent: "center",
        padding: 8,
      }}
    >
      <div
        style={{
          position: "absolute",
          left: 4,
          right: 4,
          bottom: 4,
          height: `calc(${clamped}% - 8px)`,
          borderRadius: 15,
          background: "var(--accent-grad)",
          opacity: 0.82,
          transition: "height 350ms ease",
        }}
      />
      <span style={{ position: "relative", fontSize: 10, fontWeight: 700, color: "var(--fg-muted)" }}>RAM</span>
      <span style={{ position: "relative", fontSize: 20, fontWeight: 700, color: "var(--fg)", margin: "2px 0" }}>
        {Math.round(clamped)}%
      </span>
      <span style={{ position: "relative", fontSize: 10, fontWeight: 600, color: "var(--fg)" }}>{subtext}</span>
    </div>
  );
};

interface ThermoBarProps {
  tempC: number | null;
}

export const ThermoBar: React.FC<ThermoBarProps> = ({ tempC }) => {
  const ratio = tempC !== null ? Math.max(0, Math.min(100, ((tempC - 25) / 70) * 100)) : 0;
  const color =
    tempC === null ? "var(--fg-muted)" : tempC < 68 ? "var(--ok)" : tempC < 82 ? "var(--warn)" : "var(--danger)";

  return (
    <div style={{ display: "flex", flexDirection: "column", alignItems: "center", gap: 6 }}>
      <div
        style={{
          width: 10,
          height: 92,
          borderRadius: 999,
          background: "var(--track-bg)",
          position: "relative",
          overflow: "hidden",
        }}
      >
        <div
          style={{
            position: "absolute",
            left: 0,
            right: 0,
            bottom: 0,
            height: `${ratio}%`,
            borderRadius: 999,
            background: color,
            transition: "height 350ms ease",
          }}
        />
      </div>
      <span style={{ fontSize: 10.5, fontWeight: 700, color }}>{tempC !== null ? `${Math.round(tempC)}°C` : "N/A"}</span>
    </div>
  );
};
