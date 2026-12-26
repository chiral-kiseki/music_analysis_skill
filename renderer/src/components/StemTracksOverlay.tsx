import React from "react";
import { useCurrentFrame, useVideoConfig } from "remotion";
import type { AudioCue, BarStemEnergy, RenderMode, StemName } from "../types/project";
import { FONT_MONO } from "./LetterboxLayout";
import { safeAccent } from "./TopCommentary";

interface StemTracksOverlayProps {
  stemActivity: BarStemEnergy[];
  audioCues: AudioCue[];
  renderMode: RenderMode;
}

const STEM_META: { id: StemName; label: string; color: string }[] = [
  { id: "vocals", label: "人声 Vocals", color: "#FF2A9D" },
  { id: "piano", label: "钢琴 Piano", color: "#38BDF8" },
  { id: "guitar", label: "吉他 Guitar", color: "#F59E0B" },
  { id: "bass", label: "贝斯 Bass", color: "#A78BFA" },
  { id: "drums", label: "鼓组 Drums", color: "#FB7185" },
  { id: "other", label: "其他 Other", color: "#94A3B8" },
];

export const StemTracksOverlay: React.FC<StemTracksOverlayProps> = ({
  stemActivity,
  audioCues,
  renderMode,
}) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();
  const sec = frame / fps;

  if (stemActivity.length === 0) return null;

  const activeBarIdx = Math.max(
    0,
    stemActivity.findIndex((b) => sec >= b.startSec && sec < b.endSec),
  );
  const currentBar = stemActivity[activeBarIdx] ?? stemActivity[0];
  const activeCue = audioCues.find((c) => sec >= c.startSec && sec < c.endSec);

  const isStemAudible = (stem: StemName): "solo" | "muted" | "normal" => {
    if (!activeCue) return "normal";
    if (activeCue.solo.length > 0) {
      return activeCue.solo.includes(stem) ? "solo" : "muted";
    }
    if (activeCue.mute.includes(stem)) return "muted";
    return "normal";
  };

  const activeCount = STEM_META.filter((s) => {
    const state = isStemAudible(s.id);
    if (state === "muted") return false;
    return (currentBar.energies[s.id] ?? 0) >= 0.15;
  }).length;

  // Show a rolling window of up to 16 bars so cells stay crisp on long songs
  const maxBars = 16;
  const winStart = Math.max(0, Math.min(stemActivity.length - maxBars, activeBarIdx - 5));
  const visibleBars = stemActivity.slice(winStart, winStart + maxBars);

  return (
    <div
      style={{
        position: "absolute",
        left: 64,
        right: 64,
        bottom: 26,
        backgroundColor: "rgba(8, 11, 20, 0.84)",
        border: "1px solid rgba(255,255,255,0.16)",
        borderRadius: 14,
        padding: "16px 24px",
        display: "flex",
        gap: 24,
        alignItems: "center",
      }}
    >
      {/* Left 6-track matrix */}
      <div style={{ flex: 1 }}>
        <div
          style={{
            display: "flex",
            justifyContent: "space-between",
            marginBottom: 10,
            fontSize: 15,
            fontWeight: 700,
          }}
        >
          <span>谁在响？分轨活跃度矩阵（每格 = 1 小节，越亮越响）</span>
          {activeCue && (
            <span style={{ color: "#F59E0B" }}>当前模式：{activeCue.label || "Solo 对比"}</span>
          )}
        </div>

        <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
          {STEM_META.map((stem) => {
            const state = isStemAudible(stem.id);
            const col = safeAccent(stem.color, renderMode);
            return (
              <div
                key={stem.id}
                style={{
                  display: "grid",
                  gridTemplateColumns: `175px repeat(${visibleBars.length}, 1fr)`,
                  gap: 5,
                  alignItems: "center",
                  opacity: state === "muted" ? 0.3 : 1,
                }}
              >
                <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                  <span
                    style={{
                      fontFamily: FONT_MONO,
                      fontSize: 11,
                      fontWeight: 800,
                      padding: "1px 6px",
                      borderRadius: 4,
                      backgroundColor:
                        state === "solo" ? "#F59E0B" : state === "muted" ? "#334155" : "rgba(255,255,255,0.12)",
                      color: state === "solo" ? "#000000" : "#FFFFFF",
                    }}
                  >
                    {state === "solo" ? "S" : state === "muted" ? "M" : "ON"}
                  </span>
                  <span style={{ fontSize: 14, fontWeight: 700, color: col }}>{stem.label}</span>
                </div>

                {visibleBars.map((b) => {
                  const energy = b.energies[stem.id] ?? 0;
                  const isNow = b.bar === currentBar.bar;
                  return (
                    <div
                      key={b.bar}
                      style={{
                        height: 22,
                        borderRadius: 4,
                        backgroundColor:
                          energy > 0.08
                            ? col
                            : "rgba(255,255,255,0.06)",
                        opacity: energy > 0.08 ? 0.25 + energy * 0.75 : 1,
                        border: isNow ? "2px solid #FFFFFF" : "1px solid rgba(255,255,255,0.05)",
                      }}
                    />
                  );
                })}
              </div>
            );
          })}
        </div>
      </div>

      {/* Right giant active-stem counter (Video 1 signature) */}
      <div
        style={{
          width: 170,
          textAlign: "center",
          borderLeft: "1px solid rgba(255,255,255,0.14)",
          paddingLeft: 20,
        }}
      >
        <div style={{ fontSize: 14, color: "rgba(255,255,255,0.65)", marginBottom: 4 }}>现在在响</div>
        <div
          style={{
            fontSize: 64,
            fontWeight: 900,
            lineHeight: 1,
            color: "#F59E0B",
            fontVariantNumeric: "tabular-nums",
          }}
        >
          {activeCount}
        </div>
        <div style={{ fontSize: 15, color: "rgba(255,255,255,0.75)", marginTop: 4 }}>件乐器 / 声部</div>
      </div>
    </div>
  );
};
