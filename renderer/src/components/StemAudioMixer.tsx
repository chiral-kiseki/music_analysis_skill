import React from "react";
import { Audio, interpolate, staticFile, useVideoConfig } from "remotion";
import type { AudioAssets, AudioCue, StemName } from "../types/project";

interface StemAudioMixerProps {
  audio: AudioAssets;
  enabled: boolean;
}

function computeStemVolume(stem: StemName, sec: number, cues: AudioCue[]): number {
  let gain = 1.0;
  for (const cue of cues) {
    const fade = Math.max(0.02, cue.fadeSec);
    if (sec < cue.startSec - fade || sec > cue.endSec + fade) continue;

    let target = 1.0;
    if (cue.solo.length > 0) {
      target = cue.solo.includes(stem) ? 1.0 : cue.backgroundGain;
    } else if (cue.mute.includes(stem)) {
      target = cue.backgroundGain;
    }

    if (target < 1.0) {
      const weight = interpolate(
        sec,
        [cue.startSec - fade, cue.startSec, cue.endSec, cue.endSec + fade],
        [0, 1, 1, 0],
        { extrapolateLeft: "clamp", extrapolateRight: "clamp" },
      );
      gain = Math.min(gain, 1.0 - (1.0 - target) * weight);
    }
  }
  return gain;
}

function toPublicStemPath(relPath: string): string {
  // When --public-dir points directly to songs/<slug>/stems, strip leading "stems/"
  return relPath.replace(/^stems[\\/]/, "");
}

export const StemAudioMixer: React.FC<StemAudioMixerProps> = ({ audio, enabled }) => {
  const { fps } = useVideoConfig();
  if (!enabled) return null;

  const stemEntries = Object.entries(audio.stems).filter(([, relPath]) => Boolean(relPath)) as [
    StemName,
    string,
  ][];

  // If individual stems exist and audioCues are used, mount multi-track stems for real-time Solo/Mute!
  if (stemEntries.length > 0 && audio.audioCues.length > 0) {
    return (
      <>
        {stemEntries.map(([stemName, relPath]) => (
          <Audio
            key={stemName}
            src={staticFile(toPublicStemPath(relPath))}
            volume={(frame) => computeStemVolume(stemName, frame / fps, audio.audioCues)}
          />
        ))}
      </>
    );
  }

  if (audio.fullMix) {
    return <Audio src={staticFile(toPublicStemPath(audio.fullMix))} />;
  }

  return null;
};
