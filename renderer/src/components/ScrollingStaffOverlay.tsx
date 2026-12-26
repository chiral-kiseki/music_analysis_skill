import React from "react";
import { useCurrentFrame, useVideoConfig } from "remotion";
import type { ChordItem, RenderMode, SongMeta, StaffNoteEvent } from "../types/project";
import { safeAccent } from "./TopCommentary";

interface ScrollingStaffOverlayProps {
  notes: StaffNoteEvent[];
  chords: ChordItem[];
  meta: SongMeta;
  accentColor: string;
  renderMode: RenderMode;
  trackLabel?: string;
}

// Diatonic step offset relative to C4 (middle C = step 0; E4 bottom treble line = step 2; F5 top line = step 10)
const PITCH_CLASS_TO_DIATONIC: Record<number, { step: number; accidental: "" | "#" }> = {
  0: { step: 0, accidental: "" }, // C
  1: { step: 0, accidental: "#" }, // C#
  2: { step: 1, accidental: "" }, // D
  3: { step: 1, accidental: "#" }, // D#
  4: { step: 2, accidental: "" }, // E
  5: { step: 3, accidental: "" }, // F
  6: { step: 3, accidental: "#" }, // F#
  7: { step: 4, accidental: "" }, // G
  8: { step: 4, accidental: "#" }, // G#
  9: { step: 5, accidental: "" }, // A
  10: { step: 5, accidental: "#" }, // A#
  11: { step: 6, accidental: "" }, // B
};

const KEY_SIGNATURES: Record<string, { type: "#" | "b"; steps: number[] }> = {
  "C major": { type: "#", steps: [] },
  "G major": { type: "#", steps: [10] },
  "D major": { type: "#", steps: [10, 7] },
  "A major": { type: "#", steps: [10, 7, 11] },
  "E major": { type: "#", steps: [10, 7, 11, 8] },
  "B major": { type: "#", steps: [10, 7, 11, 8, 5] },
  "F major": { type: "b", steps: [6] },
  "Bb major": { type: "b", steps: [6, 9] },
  "Eb major": { type: "b", steps: [6, 9, 5] },
  "Ab major": { type: "b", steps: [6, 9, 5, 8] },
};

function midiToDiatonic(midi: number): { step: number; accidental: "" | "#" } {
  const octave = Math.floor(midi / 12) - 1;
  const pc = ((midi % 12) + 12) % 12;
  const base = PITCH_CLASS_TO_DIATONIC[pc];
  return { step: (octave - 4) * 7 + base.step, accidental: base.accidental };
}

export const ScrollingStaffOverlay: React.FC<ScrollingStaffOverlayProps> = ({
  notes,
  chords,
  meta,
  accentColor,
  renderMode,
  trackLabel = "人声 / 主旋律 · Melody",
}) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();
  const sec = frame / fps;

  const width = 1792;
  const height = 260;
  const playheadX = width * 0.34;
  const pxPerBeat = 150;
  const beatDur = 60 / meta.bpm;
  const pxPerSec = pxPerBeat / beatDur;

  const lineGap = 18;
  const bottomLineY = 178; // E4 = diatonic step 2
  const stepToY = (diatonicStep: number) => bottomLineY - (diatonicStep - 2) * (lineGap / 2);

  const accent = safeAccent(accentColor, renderMode);
  const keySig = KEY_SIGNATURES[meta.keySignature] ?? { type: "#", steps: [] };
  const keySharpMod = new Set(keySig.type === "#" ? keySig.steps.map((s) => ((s % 7) + 7) % 7) : []);

  // Barlines visible in viewport
  const beatsPerBar = meta.timeSignature[0];
  const barDur = beatDur * beatsPerBar;
  const minVisibleSec = sec - playheadX / pxPerSec - 1;
  const maxVisibleSec = sec + (width - playheadX) / pxPerSec + 1;
  const firstBar = Math.max(1, Math.floor((minVisibleSec - meta.beatOffsetSec) / barDur) + 1);
  const lastBar = Math.max(firstBar, Math.ceil((maxVisibleSec - meta.beatOffsetSec) / barDur) + 1);

  return (
    <div
      style={{
        position: "absolute",
        left: 64,
        right: 64,
        bottom: 26,
        height,
        backgroundColor: "rgba(8, 11, 20, 0.80)",
        border: "1px solid rgba(255,255,255,0.16)",
        borderRadius: 14,
        overflow: "hidden",
      }}
    >
      {/* Track header badge */}
      <div
        style={{
          position: "absolute",
          left: 18,
          top: 10,
          fontSize: 15,
          fontWeight: 700,
          color: "rgba(255,255,255,0.85)",
          letterSpacing: 0.8,
        }}
      >
        {trackLabel} · {meta.keySignature}
      </div>

      <svg width={width} height={height} viewBox={`0 0 ${width} ${height}`}>
        <defs>
          <filter id="noteGlow" x="-40%" y="-40%" width="180%" height="180%">
            <feGaussianBlur stdDeviation="4" result="blur" />
            <feMerge>
              <feMergeNode in="blur" />
              <feMergeNode in="SourceGraphic" />
            </feMerge>
          </filter>
          <clipPath id="scrollClip">
            <rect x={176} y={0} width={width - 186} height={height} />
          </clipPath>
        </defs>

        {/* 5 horizontal staff lines (E4, G4, B4, D5, F5) */}
        {[0, 1, 2, 3, 4].map((lineIdx) => {
          const y = bottomLineY - lineIdx * lineGap;
          return (
            <line
              key={lineIdx}
              x1={24}
              y1={y}
              x2={width - 24}
              y2={y}
              stroke="rgba(255,255,255,0.28)"
              strokeWidth={1.5}
            />
          );
        })}

        {/* Fixed Clef + Key Signature + Time Signature */}
        <text x={28} y={bottomLineY - 2} fill="#FFFFFF" fontSize={78} fontFamily="serif">
          𝄞
        </text>
        {keySig.steps.map((s, idx) => (
          <text
            key={idx}
            x={80 + idx * 14}
            y={stepToY(s) + 7}
            fill="rgba(255,255,255,0.88)"
            fontSize={21}
            fontWeight={700}
          >
            {keySig.type === "#" ? "♯" : "♭"}
          </text>
        ))}
        <text x={148} y={bottomLineY - lineGap * 2.15} fill="#FFFFFF" fontSize={26} fontWeight={800}>
          {meta.timeSignature[0]}
        </text>
        <text x={148} y={bottomLineY - lineGap * 0.25} fill="#FFFFFF" fontSize={26} fontWeight={800}>
          {meta.timeSignature[1]}
        </text>

        {/* Scrolling Musical Layer */}
        <g clipPath="url(#scrollClip)">
          {/* Scrolling Barlines & Bar Numbers */}
          {Array.from({ length: lastBar - firstBar + 1 }, (_, i) => firstBar + i).map((barNum) => {
            const barSec = meta.beatOffsetSec + (barNum - 1) * barDur;
            const x = playheadX + (barSec - sec) * pxPerSec;
            return (
              <g key={barNum}>
                <line
                  x1={x}
                  y1={bottomLineY - 4 * lineGap}
                  x2={x}
                  y2={bottomLineY}
                  stroke="rgba(255,255,255,0.22)"
                  strokeWidth={1.5}
                />
                <text x={x + 6} y={bottomLineY - 4 * lineGap - 10} fill="rgba(255,255,255,0.45)" fontSize={13}>
                  {barNum}
                </text>
              </g>
            );
          })}

          {/* Floating Chord Symbols */}
          {chords.map((c, idx) => {
            if (c.endSec < minVisibleSec || c.startSec > maxVisibleSec) return null;
            const x = playheadX + (c.startSec - sec) * pxPerSec;
            const isNow = sec >= c.startSec && sec < c.endSec;
            return (
              <text
                key={`${c.symbol}-${idx}`}
                x={x}
                y={64}
                fill={isNow ? accent : "rgba(255,255,255,0.82)"}
                fontSize={24}
                fontWeight={800}
              >
                {c.symbol}
              </text>
            );
          })}

          {/* Scrolling Notes */}
          {notes.map((n, idx) => {
            if (n.endSec < minVisibleSec || n.startSec > maxVisibleSec) return null;
            const x = playheadX + (n.startSec - sec) * pxPerSec;
            const durWidth = Math.max(12, (n.endSec - n.startSec) * pxPerSec - 6);
            const { step, accidental } = midiToDiatonic(n.midi);
            const y = stepToY(step);
            const isActive = sec >= n.startSec && sec <= n.endSec;
            const isPast = sec > n.endSec;
            const noteColor = isActive
              ? accent
              : n.highlight
                ? "#F59E0B"
                : isPast
                  ? "rgba(255,255,255,0.42)"
                  : "#F8FAFC";

            const stemUp = step < 6; // Below middle line B4 -> stem up
            const showAccidental = accidental === "#" && !keySharpMod.has(((step % 7) + 7) % 7);

            // Ledger lines (below E4: step <= 0; above F5: step >= 12)
            const ledgerSteps: number[] = [];
            for (let ls = 0; ls >= step; ls -= 2) ledgerSteps.push(ls);
            for (let ls = 12; ls <= step; ls += 2) ledgerSteps.push(ls);

            return (
              <g key={idx} filter={isActive ? "url(#noteGlow)" : undefined}>
                {/* Sustain duration ribbon */}
                <rect
                  x={x}
                  y={y - 4}
                  width={durWidth}
                  height={8}
                  rx={4}
                  fill={isActive ? `${accent}88` : "rgba(255,255,255,0.16)"}
                />
                {/* Ledger lines */}
                {ledgerSteps.map((ls) => (
                  <line
                    key={ls}
                    x1={x - 16}
                    y1={stepToY(ls)}
                    x2={x + 16}
                    y2={stepToY(ls)}
                    stroke="rgba(255,255,255,0.55)"
                    strokeWidth={1.6}
                  />
                ))}
                {/* Accidental */}
                {showAccidental && (
                  <text x={x - 22} y={y + 6} fill={noteColor} fontSize={20} fontWeight={700}>
                    ♯
                  </text>
                )}
                {/* Notehead */}
                <ellipse
                  cx={x}
                  cy={y}
                  rx={isActive ? 10.5 : 9}
                  ry={isActive ? 7.5 : 6.5}
                  transform={`rotate(-18 ${x} ${y})`}
                  fill={noteColor}
                />
                {/* Stem */}
                <line
                  x1={stemUp ? x + 8 : x - 8}
                  y1={y}
                  x2={stemUp ? x + 8 : x - 8}
                  y2={stemUp ? y - 44 : y + 44}
                  stroke={noteColor}
                  strokeWidth={2.2}
                />
                {/* Pitch label on active note */}
                {isActive && (
                  <text x={x} y={y + (stemUp ? 26 : -18)} textAnchor="middle" fill={accent} fontSize={15} fontWeight={800}>
                    {n.pitchName}
                  </text>
                )}
              </g>
            );
          })}
        </g>

        {/* Glowing Fixed Laser Playhead (rect instead of 0-width line so SVG filter never clips it) */}
        <rect
          x={playheadX - 4}
          y={36}
          width={8}
          height={height - 54}
          rx={4}
          fill={accent}
          opacity={0.32}
          filter="url(#noteGlow)"
        />
        <rect
          x={playheadX - 1.5}
          y={36}
          width={3}
          height={height - 54}
          rx={1.5}
          fill={accent}
        />
        <circle cx={playheadX} cy={36} r={5.5} fill={accent} />
      </svg>
    </div>
  );
};
