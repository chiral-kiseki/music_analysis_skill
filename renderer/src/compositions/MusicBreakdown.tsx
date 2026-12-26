import React from "react";
import { useCurrentFrame, useVideoConfig } from "remotion";
import { BottomLyrics } from "../components/BottomLyrics";
import { DrumGridOverlay } from "../components/DrumGridOverlay";
import { LetterboxLayout } from "../components/LetterboxLayout";
import { RhythmPatternOverlay } from "../components/RhythmPatternOverlay";
import { ScrollingStaffOverlay } from "../components/ScrollingStaffOverlay";
import { StemAudioMixer } from "../components/StemAudioMixer";
import { StemTracksOverlay } from "../components/StemTracksOverlay";
import { TopCommentary } from "../components/TopCommentary";
import type { BreakdownRenderProps } from "../types/project";

export const MusicBreakdown: React.FC<BreakdownRenderProps> = ({
  project,
  renderMode,
  letterboxMode,
  enableAudio,
  showFooterBar,
  showSectionCard,
  showLyrics,
  showCommentary,
}) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();
  const sec = frame / fps;

  const activeSection = project.sections.find((s) => sec >= s.startSec && sec < s.endSec);
  const activeWidget = activeSection?.activeWidget ?? "none";
  const accent = activeSection?.accentColor ?? "#FF2A9D";

  return (
    <>
      <StemAudioMixer audio={project.audio} enabled={enableAudio} />
      <LetterboxLayout
        renderMode={renderMode}
        letterboxMode={letterboxMode}
        topSlot={
          showCommentary ? (
            <TopCommentary
              commentary={project.commentary}
              activeSection={activeSection}
              showSectionCard={showSectionCard}
              renderMode={renderMode}
            />
          ) : null
        }
        middleSlot={
          <>
            {/* Always allow Video 2 style rhythm strip; only show bottom-center chord strip when no bottom widget occupies that space */}
            <RhythmPatternOverlay
              patterns={project.rhythmPatterns}
              chords={activeWidget === "none" || activeWidget === "chords" || activeWidget === "rhythm" ? project.chords : []}
              bpm={project.meta.bpm}
              beatOffsetSec={project.meta.beatOffsetSec}
              renderMode={renderMode}
            />

            {/* Contextual Video 1 deep visualization widgets */}
            {activeWidget === "staff" && (
              <ScrollingStaffOverlay
                notes={project.staffEvents}
                chords={project.chords}
                meta={project.meta}
                accentColor={accent}
                renderMode={renderMode}
              />
            )}

            {activeWidget === "drums" && (
              <DrumGridOverlay
                hits={project.drumHits}
                meta={project.meta}
                accentColor={accent}
                renderMode={renderMode}
              />
            )}

            {activeWidget === "stems" && (
              <StemTracksOverlay
                stemActivity={project.stemActivity}
                audioCues={project.audio.audioCues}
                renderMode={renderMode}
              />
            )}
          </>
        }
        bottomSlot={
          <BottomLyrics
            lyrics={project.lyrics}
            sections={project.sections}
            meta={project.meta}
            showLyrics={showLyrics}
            showFooterBar={showFooterBar}
            renderMode={renderMode}
          />
        }
      />
    </>
  );
};
