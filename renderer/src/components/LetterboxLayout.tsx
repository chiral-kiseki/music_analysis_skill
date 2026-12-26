import React from "react";
import { AbsoluteFill } from "remotion";
import type { LetterboxMode, RenderMode } from "../types/project";

/**
 * Cinema 16:9 letterbox layout modeled after BV1dsqEBBE8Z:
 * - Top band (0..238px, ~22%): bold arrangement commentary & optional theory card
 * - Middle cinema window (238..778px, 540px height): left clear for user's MV / footage
 * - Bottom band (778..1080px, ~28%): lyric subtitles + optional slim progress footer
 */
export const TOP_BAR_HEIGHT = 238;
export const MIDDLE_HEIGHT = 540;
export const BOTTOM_BAR_HEIGHT = 302;

export const FONT_SANS =
  '"Microsoft YaHei", "PingFang SC", "Noto Sans SC", "Hiragino Sans GB", -apple-system, BlinkMacSystemFont, sans-serif';
export const FONT_MONO = '"JetBrains Mono", "Cascadia Mono", Consolas, monospace';

interface LetterboxLayoutProps {
  renderMode: RenderMode;
  letterboxMode: LetterboxMode;
  topSlot?: React.ReactNode;
  middleSlot?: React.ReactNode;
  bottomSlot?: React.ReactNode;
}

export const LetterboxLayout: React.FC<LetterboxLayoutProps> = ({
  renderMode,
  letterboxMode,
  topSlot,
  middleSlot,
  bottomSlot,
}) => {
  const chromaBg =
    renderMode === "greenscreen"
      ? "#00FF00"
      : renderMode === "bluescreen"
        ? "#0000FF"
        : renderMode === "preview"
          ? "#080B14"
          : "transparent";

  const barBg =
    letterboxMode === "solid-bars" && renderMode !== "greenscreen" && renderMode !== "bluescreen"
      ? "#000000"
      : renderMode === "preview"
        ? "#000000"
        : "transparent";

  return (
    <AbsoluteFill
      style={{
        backgroundColor: chromaBg,
        fontFamily: FONT_SANS,
        color: "#FFFFFF",
        overflow: "hidden",
      }}
    >
      {/* Top Cinema Safe Band */}
      <div
        style={{
          position: "absolute",
          top: 0,
          left: 0,
          width: "100%",
          height: TOP_BAR_HEIGHT,
          backgroundColor: barBg,
          display: "flex",
          alignItems: "flex-end",
          justifyContent: "center",
          boxSizing: "border-box",
          padding: "18px 64px 16px",
        }}
      >
        {topSlot}
      </div>

      {/* Central ~2.35:1 MV / Footage Window */}
      <div
        style={{
          position: "absolute",
          top: TOP_BAR_HEIGHT,
          left: 0,
          width: "100%",
          height: MIDDLE_HEIGHT,
          background:
            renderMode === "preview"
              ? "radial-gradient(circle at 75% 40%, rgba(56,189,248,0.12), rgba(8,11,20,0.96) 70%)"
              : "transparent",
          boxSizing: "border-box",
          overflow: "hidden",
        }}
      >
        {renderMode === "preview" && (
          <div
            style={{
              position: "absolute",
              inset: 0,
              borderTop: "1px dashed rgba(255,255,255,0.14)",
              borderBottom: "1px dashed rgba(255,255,255,0.14)",
              display: "flex",
              alignItems: "center",
              justifyContent: "center",
              pointerEvents: "none",
            }}
          >
            <span
              style={{
                fontSize: 18,
                letterSpacing: 4,
                color: "rgba(255,255,255,0.12)",
                fontWeight: 600,
              }}
            >
              MV / FOOTAGE SAFE WINDOW (TRANSPARENT IN PRORES ALPHA)
            </span>
          </div>
        )}
        {middleSlot}
      </div>

      {/* Bottom Cinema Safe Band */}
      <div
        style={{
          position: "absolute",
          top: TOP_BAR_HEIGHT + MIDDLE_HEIGHT,
          left: 0,
          width: "100%",
          height: BOTTOM_BAR_HEIGHT,
          backgroundColor: barBg,
          display: "flex",
          flexDirection: "column",
          justifyContent: "space-between",
          boxSizing: "border-box",
          padding: "28px 64px 18px",
        }}
      >
        {bottomSlot}
      </div>
    </AbsoluteFill>
  );
};
