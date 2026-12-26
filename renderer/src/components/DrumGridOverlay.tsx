import React from "react";
import { useCurrentFrame, useVideoConfig } from "remotion";
import type { DrumHitEvent, DrumLane, RenderMode, SongMeta } from "../types/project";
import { FONT_MONO } from "./LetterboxLayout";
import { safeAccent } from "./TopCommentary";

interface DrumGridOverlayProps {
  hits: DrumHitEvent[];
  meta: SongMeta;
  accentColor: string;
  renderMode: RenderMode;
}

const LANES: { id: DrumLane; label: string; color: string }[] = [
  { id: "hihat", label: "镲 Hi-Hat", color: "#38BDF8" },
  { id: "tom", label: "嗵鼓 Tom", color: "#A78BFA" },
  { id: "snare", label: "军鼓 Snare", color: "#FF2A9D" },
  { id: "kick", label: "底鼓 Kick", color: "#F59E0B" },
];

export const DrumGridOverlay: React.FC<DrumGridOverlayProps> = ({
  hits,
  meta,
  accentColor,
  renderMode,
}) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();
  const sec = frame / fps;

  const beatDur = 60 / meta.bpm;
  const stepDur = beatDur / 4;
  const beatsPerBar = meta.timeSignature[0];
  const stepsPerBar = beatsPerBar * 4;
  const relSec = Math.max(0, sec - meta.beatOffsetSec);
  const totalStep = Math.floor(relSec / stepDur);
  const currentBar = Math.floor(totalStep / stepsPerBar) + 1;
  const currentStep = totalStep % stepsPerBar;

  const barHits = hits.filter((h) => h.bar === currentBar);
  const hitMap = new Map<string, DrumHitEvent>();
  for (const h of barHits) {
    hitMap.set(`${h.lane}-${h.step16}`, h);
  }

  const accent = safeAccent(accentColor, renderMode);

  return (
    <div
      style={{
        position: "absolute",
        left: 64,
        right: 64,
        bottom: 26,
        backgroundColor: "rgba(8, 11, 20, 0.82)",
        border: "1px solid rgba(255,255,255,0.16)",
        borderRadius: 14,
        padding: "16px 22px 18px",
      }}
    >
      <div
        style={{
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
          marginBottom: 12,
        }}
      >
        <div style={{ fontSize: 16, fontWeight: 800, color: "#FFFFFF" }}>
          鼓组 16 分音符步进网格 · Drums Step Sequencer
        </div>
        <div style={{ fontFamily: FONT_MONO, fontSize: 15, color: accent, fontWeight: 700 }}>
          BAR {currentBar} · STEP {String(currentStep + 1).padStart(2, "0")}/{stepsPerBar} · 本小节击打 {barHits.length} 次
        </div>
      </div>

      {/* Beat index ruler */}
      <div
        style={{
          display: "grid",
          gridTemplateColumns: `140px repeat(${stepsPerBar}, 1fr)`,
          gap: 6,
          marginBottom: 6,
          fontFamily: FONT_MONO,
          fontSize: 12,
          color: "rgba(255,255,255,0.5)",
          textAlign: "center",
        }}
      >
        <div />
        {Array.from({ length: stepsPerBar }, (_, s) => (
          <div key={s} style={{ color: s === currentStep ? accent : s % 4 === 0 ? "#FFFFFF" : undefined }}>
            {s % 4 === 0 ? `${s / 4 + 1}` : "·"}
          </div>
        ))}
      </div>

      {/* 4 Percussion Lanes */}
      <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
        {LANES.map((lane) => {
          const laneColor = safeAccent(lane.color, renderMode);
          return (
            <div
              key={lane.id}
              style={{
                display: "grid",
                gridTemplateColumns: `140px repeat(${stepsPerBar}, 1fr)`,
                gap: 6,
                alignItems: "center",
              }}
            >
              <div style={{ fontSize: 15, fontWeight: 700, color: laneColor }}>{lane.label}</div>
              {Array.from({ length: stepsPerBar }, (_, step) => {
                const hit = hitMap.get(`${lane.id}-${step}`);
                const isCursor = step === currentStep;
                const isTriggered = Boolean(hit && isCursor);
                return (
                  <div
                    key={step}
                    style={{
                      height: 30,
                      borderRadius: 6,
                      backgroundColor: hit
                        ? isTriggered
                          ? "#FFFFFF"
                          : `${laneColor}${Math.round(hit.intensity * 210)
                              .toString(16)
                              .padStart(2, "0")}`
                        : isCursor
                          ? "rgba(255,255,255,0.14)"
                          : step % 4 === 0
                            ? "rgba(255,255,255,0.08)"
                            : "rgba(255,255,255,0.04)",
                      border: isCursor ? `2px solid ${accent}` : "1px solid rgba(255,255,255,0.08)",
                      boxShadow: isTriggered ? `0 0 14px ${laneColor}` : undefined,
                      transform: isTriggered ? "scale(1.06)" : undefined,
                    }}
                  />
                );
              })}
            </div>
          );
        })}
      </div>
    </div>
  );
};
