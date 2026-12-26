import React from "react";
import { interpolate, useCurrentFrame, useVideoConfig } from "remotion";
import type { LyricLine, RenderMode, SongMeta, SongSection } from "../types/project";
import { safeAccent } from "./TopCommentary";

interface BottomLyricsProps {
  lyrics: LyricLine[];
  sections: SongSection[];
  meta: SongMeta;
  showLyrics: boolean;
  showFooterBar: boolean;
  renderMode: RenderMode;
}

function formatClock(sec: number): string {
  const s = Math.max(0, Math.floor(sec));
  const mm = Math.floor(s / 60);
  const ss = s % 60;
  return `${String(mm).padStart(2, "0")}:${String(ss).padStart(2, "0")}`;
}

export const BottomLyrics: React.FC<BottomLyricsProps> = ({
  lyrics,
  sections,
  meta,
  showLyrics,
  showFooterBar,
  renderMode,
}) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();
  const sec = frame / fps;

  const activeLine = lyrics.find((l) => sec >= l.startSec && sec < l.endSec);
  const activeSection = sections.find((s) => sec >= s.startSec && sec < s.endSec);

  const beatDur = 60 / meta.bpm;
  const barDur = beatDur * meta.timeSignature[0];
  const currentBar = Math.max(1, Math.floor(Math.max(0, sec - meta.beatOffsetSec) / barDur) + 1);

  let lyricOpacity = 0;
  if (activeLine) {
    const fade = Math.min(0.18, (activeLine.endSec - activeLine.startSec) / 4);
    lyricOpacity = interpolate(
      sec,
      [activeLine.startSec, activeLine.startSec + fade, activeLine.endSec - fade, activeLine.endSec],
      [0, 1, 1, 0],
      { extrapolateLeft: "clamp", extrapolateRight: "clamp" },
    );
  }

  const progressPct = Math.min(100, Math.max(0, (sec / meta.durationSec) * 100));

  return (
    <div
      style={{
        width: "100%",
        height: "100%",
        display: "flex",
        flexDirection: "column",
        justifyContent: "space-between",
      }}
    >
      {/* Upper area: clean Video 2 style lyric subtitle */}
      <div
        style={{
          minHeight: 112,
          display: "flex",
          flexDirection: "column",
          alignItems: "center",
          justifyContent: "flex-start",
          textAlign: "center",
        }}
      >
        {showLyrics && activeLine && (
          <div style={{ opacity: lyricOpacity }}>
            <div
              style={{
                fontSize: 38,
                fontWeight: 500,
                color: "#FFFFFF",
                letterSpacing: 1,
                textShadow: "0 2px 10px rgba(0,0,0,0.85)",
              }}
            >
              {activeLine.text}
            </div>
            {activeLine.translation && (
              <div style={{ marginTop: 6, fontSize: 22, color: "rgba(255,255,255,0.72)" }}>
                {activeLine.translation}
              </div>
            )}
          </div>
        )}
      </div>

      {/* Bottom slim pinned timeline & metadata bar (Video 1 inspired) */}
      {showFooterBar && (
        <div style={{ width: "100%", display: "flex", flexDirection: "column", gap: 10 }}>
          {/* Segmented section progress strip */}
          <div
            style={{
              position: "relative",
              width: "100%",
              height: 6,
              borderRadius: 999,
              backgroundColor: "rgba(255,255,255,0.14)",
              overflow: "hidden",
              display: "flex",
              gap: 3,
            }}
          >
            {sections.map((s) => {
              const widthPct = ((s.endSec - s.startSec) / meta.durationSec) * 100;
              const isActive = activeSection?.id === s.id;
              const col = safeAccent(s.accentColor, renderMode);
              return (
                <div
                  key={s.id}
                  style={{
                    width: `${widthPct}%`,
                    height: "100%",
                    backgroundColor: isActive ? col : `${col}55`,
                  }}
                />
              );
            })}
            <div
              style={{
                position: "absolute",
                left: `${progressPct}%`,
                top: -3,
                width: 12,
                height: 12,
                borderRadius: "50%",
                backgroundColor: "#FFFFFF",
                transform: "translateX(-50%)",
                boxShadow: "0 0 10px #FFFFFF",
              }}
            />
          </div>

          <div
            style={{
              display: "flex",
              justifyContent: "space-between",
              alignItems: "center",
              fontSize: 16,
              color: "rgba(255,255,255,0.72)",
              fontVariantNumeric: "tabular-nums",
            }}
          >
            <div>
              <strong style={{ color: "#FFFFFF" }}>{meta.title}</strong>
              {meta.artist ? ` · ${meta.artist}` : ""}
              {activeSection ? `  |  ${activeSection.name}` : ""}
            </div>
            <div>
              {meta.keySignature} · ♩={meta.bpm} · {meta.timeSignature[0]}/{meta.timeSignature[1]} · 第 {currentBar} 小节
            </div>
            <div>
              {formatClock(sec)} / {formatClock(meta.durationSec)}
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
