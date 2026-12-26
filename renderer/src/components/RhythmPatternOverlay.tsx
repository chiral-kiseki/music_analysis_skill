import React from "react";
import { useCurrentFrame, useVideoConfig } from "remotion";
import type { ChordItem, LegibilityMode, RenderMode, RhythmPatternBlock } from "../types/project";
import { FONT_MONO } from "./LetterboxLayout";
import { safeAccent } from "./TopCommentary";

interface RhythmPatternOverlayProps {
  patterns: RhythmPatternBlock[];
  chords: ChordItem[];
  bpm: number;
  beatOffsetSec: number;
  renderMode: RenderMode;
}

function legibilityStyles(mode: LegibilityMode): React.CSSProperties {
  switch (mode) {
    case "glass":
      return {
        backgroundColor: "rgba(8, 11, 20, 0.72)",
        padding: "10px 18px",
        borderRadius: 10,
        border: "1px solid rgba(255,255,255,0.16)",
        color: "#FFFFFF",
      };
    case "raw-dark":
      return { color: "#0B0F19" };
    case "raw-light":
      return { color: "#FFFFFF" };
    case "stroke":
    default:
      return {
        color: "#FFFFFF",
        textShadow:
          "-2px -2px 0 rgba(0,0,0,0.88), 2px -2px 0 rgba(0,0,0,0.88), -2px 2px 0 rgba(0,0,0,0.88), 2px 2px 0 rgba(0,0,0,0.88), 0 4px 14px rgba(0,0,0,0.7)",
      };
  }
}

export const RhythmPatternOverlay: React.FC<RhythmPatternOverlayProps> = ({
  patterns,
  chords,
  bpm,
  beatOffsetSec,
  renderMode,
}) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();
  const sec = frame / fps;

  const activePattern = patterns.find((p) => sec >= p.startSec && sec < p.endSec);
  const beatDur = 60 / bpm;

  // Compute current active step index among playable characters (ignoring '|' bar dividers)
  let activeStepIdx = -1;
  if (activePattern) {
    const playableCount = activePattern.pattern.replace(/\|/g, "").length;
    const stepDur = (beatDur * 4) / activePattern.stepsPerBar;
    const elapsedSteps = Math.floor(Math.max(0, sec - beatOffsetSec) / stepDur);
    activeStepIdx = playableCount > 0 ? elapsedSteps % playableCount : -1;
  }

  // Visible chord window (up to 6 chords around current time)
  const activeChordIdx = chords.findIndex((c) => sec >= c.startSec && sec < c.endSec);
  const visibleChords =
    chords.length <= 6
      ? chords
      : chords.slice(Math.max(0, activeChordIdx - 1), Math.max(0, activeChordIdx - 1) + 6);

  return (
    <>
      {/* Video 2 signature: Instrument + x/o/-/+ step-text groove strip */}
      {activePattern && (
        <div
          style={{
            position: "absolute",
            top: 24,
            left: activePattern.position === "top-left" ? 64 : undefined,
            right: activePattern.position === "top-right" ? 64 : undefined,
            ...legibilityStyles(activePattern.legibilityMode),
          }}
        >
          <div style={{ fontSize: 32, fontWeight: 800, marginBottom: 4 }}>{activePattern.instrument}</div>
          <div style={{ fontFamily: FONT_MONO, fontSize: 42, fontWeight: 800, letterSpacing: 2 }}>
            {(() => {
              let stepCursor = -1;
              const accent = safeAccent(activePattern.accentColor || "#FF2A9D", renderMode);
              return activePattern.pattern.split("").map((ch, i) => {
                const isDivider = ch === "|";
                if (!isDivider) stepCursor += 1;
                const isLit = !isDivider && stepCursor === activeStepIdx;
                return (
                  <span
                    key={i}
                    style={{
                      color: isLit ? accent : isDivider ? "rgba(255,255,255,0.45)" : undefined,
                      transform: isLit ? "scale(1.14)" : undefined,
                      display: "inline-block",
                    }}
                  >
                    {ch}
                  </span>
                );
              });
            })()}
          </div>
        </div>
      )}

      {/* Video 2 signature: Inline beat-highlighted chord progression strip near bottom edge of MV strip */}
      {visibleChords.length > 0 && activeChordIdx >= 0 && (
        <div
          style={{
            position: "absolute",
            bottom: 18,
            left: "50%",
            transform: "translateX(-50%)",
            display: "flex",
            gap: 28,
            alignItems: "baseline",
            ...legibilityStyles("stroke"),
          }}
        >
          {visibleChords.map((c, idx) => {
            const isNow = sec >= c.startSec && sec < c.endSec;
            const accent = safeAccent("#FF2A9D", renderMode);
            return (
              <div key={`${c.symbol}-${idx}`} style={{ textAlign: "center" }}>
                <span
                  style={{
                    fontSize: isNow ? 42 : 34,
                    fontWeight: 800,
                    color: isNow ? accent : undefined,
                  }}
                >
                  {c.symbol}
                </span>
                {c.degree && (
                  <div style={{ fontSize: 16, fontWeight: 600, opacity: isNow ? 1 : 0.65 }}>{c.degree}</div>
                )}
              </div>
            );
          })}
        </div>
      )}
    </>
  );
};
