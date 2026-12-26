import React from "react";
import { interpolate, useCurrentFrame, useVideoConfig } from "remotion";
import type { CommentaryItem, RenderMode, SongSection } from "../types/project";

interface TopCommentaryProps {
  commentary: CommentaryItem[];
  activeSection?: SongSection;
  showSectionCard: boolean;
  renderMode: RenderMode;
}

export function safeAccent(color: string, renderMode: RenderMode): string {
  // Avoid chroma-key green collisions when exporting green screen
  if (renderMode === "greenscreen") {
    const lower = color.toLowerCase();
    if (lower.includes("22c55e") || lower.includes("10b981") || lower.includes("00ff00")) {
      return "#38BDF8";
    }
  }
  return color;
}

export const TopCommentary: React.FC<TopCommentaryProps> = ({
  commentary,
  activeSection,
  showSectionCard,
  renderMode,
}) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();
  const sec = frame / fps;

  const activeItem = commentary.find((c) => sec >= c.startSec && sec < c.endSec);
  const accent = safeAccent(activeSection?.accentColor ?? "#FF2A9D", renderMode);

  let opacity = 0;
  let translateY = 8;
  if (activeItem) {
    const fadeDur = Math.min(0.22, (activeItem.endSec - activeItem.startSec) / 4);
    opacity = interpolate(
      sec,
      [activeItem.startSec, activeItem.startSec + fadeDur, activeItem.endSec - fadeDur, activeItem.endSec],
      [0, 1, 1, 0],
      { extrapolateLeft: "clamp", extrapolateRight: "clamp" },
    );
    translateY = interpolate(
      sec,
      [activeItem.startSec, activeItem.startSec + fadeDur],
      [10, 0],
      { extrapolateLeft: "clamp", extrapolateRight: "clamp" },
    );
  }

  return (
    <div
      style={{
        width: "100%",
        height: "100%",
        position: "relative",
        display: "flex",
        alignItems: "flex-end",
        justifyContent: "center",
      }}
    >
      {/* Left compact section index badge (Video 1 inspired) */}
      {activeSection && (
        <div
          style={{
            position: "absolute",
            left: 0,
            top: 8,
            display: "flex",
            alignItems: "center",
            gap: 14,
          }}
        >
          <span
            style={{
              fontSize: 44,
              fontWeight: 800,
              color: accent,
              lineHeight: 1,
              fontVariantNumeric: "tabular-nums",
            }}
          >
            {String(activeSection.index).padStart(2, "0")}
          </span>
          <div style={{ display: "flex", flexDirection: "column", gap: 4 }}>
            {activeSection.tag && (
              <span
                style={{
                  fontSize: 13,
                  fontWeight: 700,
                  letterSpacing: 1.5,
                  color: accent,
                  backgroundColor: "rgba(255,255,255,0.08)",
                  border: `1px solid ${accent}66`,
                  borderRadius: 999,
                  padding: "2px 10px",
                  width: "fit-content",
                }}
              >
                {activeSection.tag}
              </span>
            )}
            <span style={{ fontSize: 18, color: "rgba(255,255,255,0.82)", fontWeight: 600 }}>
              {activeSection.name}
            </span>
          </div>
        </div>
      )}

      {/* Center bold Video 2 commentary headline */}
      {activeItem && (
        <div
          style={{
            opacity,
            transform: `translateY(${translateY}px)`,
            textAlign: "center",
            maxWidth: "66%",
          }}
        >
          <div
            style={{
              fontSize: 52,
              fontWeight: 800,
              letterSpacing: 1.2,
              color: activeItem.accentColor ?? "#FFFFFF",
              textShadow: "0 2px 14px rgba(0,0,0,0.85)",
              lineHeight: 1.2,
            }}
          >
            {activeItem.text}
          </div>
          {activeItem.subtext && (
            <div style={{ marginTop: 6, fontSize: 20, color: "rgba(255,255,255,0.75)", fontWeight: 500 }}>
              {activeItem.subtext}
            </div>
          )}
        </div>
      )}

      {/* Right compact theory insight callout card (Video 1 inspired) */}
      {showSectionCard && activeSection?.noteCardTitle && (
        <div
          style={{
            position: "absolute",
            right: 0,
            top: 4,
            width: 390,
            backgroundColor: "rgba(15, 23, 42, 0.84)",
            border: "1px solid rgba(255,255,255,0.14)",
            borderTop: `3px solid ${accent}`,
            borderRadius: 10,
            padding: "10px 14px",
          }}
        >
          <div style={{ fontSize: 15, fontWeight: 700, color: accent, marginBottom: 4 }}>
            {activeSection.noteCardTitle}
          </div>
          <div style={{ fontSize: 14, color: "rgba(255,255,255,0.86)", lineHeight: 1.45 }}>
            {activeSection.noteCardBody}
          </div>
        </div>
      )}
    </div>
  );
};
