import React from "react";

interface SpeedCapsulesProps {
  speeds: { llama: number; strata: number; magnitude?: number; basalt: number };
}

function speedClass(tps: number): string {
  if (tps >= 51) return "speed-pill speed-green";
  if (tps >= 20) return "speed-pill speed-yellow";
  return "speed-pill speed-red";
}

export const EngineSpeedCapsules: React.FC<SpeedCapsulesProps> = ({ speeds }) => {
  return (
    <div style={{ display: "inline-flex", gap: 6, alignItems: "center", flexWrap: "wrap" }}>
      <span className={speedClass(speeds.llama)} title="llama.cpp 預估速度">
        L {speeds.llama} t/s
      </span>
      <span className={speedClass(speeds.strata)} title="Strata 預估速度">
        S {speeds.strata} t/s
      </span>
      {typeof speeds.magnitude === "number" && (
        <span className={speedClass(speeds.magnitude)} title="Magnitude 預估速度（NVFP4 / VRAM+RAM+SSD 串流）">
          M {speeds.magnitude} t/s
        </span>
      )}
      <span className={speedClass(speeds.basalt)} title="Basalt (Blackwell) 預估速度">
        B {speeds.basalt} t/s
      </span>
    </div>
  );
};
