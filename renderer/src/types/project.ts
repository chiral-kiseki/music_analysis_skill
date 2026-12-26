export type StemName = "vocals" | "drums" | "bass" | "guitar" | "piano" | "other";
export type DrumLane = "hihat" | "tom" | "snare" | "kick";
export type LegibilityMode = "stroke" | "glass" | "raw-dark" | "raw-light";
export type WidgetKind = "none" | "rhythm" | "chords" | "staff" | "drums" | "stems";
export type RenderMode = "alpha" | "greenscreen" | "bluescreen" | "preview";
export type LetterboxMode = "solid-bars" | "transparent-bars";

export interface SongMeta {
  slug: string;
  title: string;
  artist: string;
  subtitle: string;
  durationSec: number;
  fps: number;
  width: number;
  height: number;
  bpm: number;
  timeSignature: [number, number];
  keySignature: string;
  beatOffsetSec: number;
}

export interface AudioCue {
  id: string;
  startSec: number;
  endSec: number;
  label: string;
  solo: StemName[];
  mute: StemName[];
  backgroundGain: number;
  fadeSec: number;
}

export interface AudioExcerpt {
  id: string;
  sourceStartSec: number;
  sourceEndSec: number;
  playbackRate: number;
  solo: StemName[];
  mute: StemName[];
  backgroundGain: number;
  label: string;
  outputFile?: string | null;
}

export interface AudioAssets {
  fullMix?: string | null;
  stems: Partial<Record<StemName, string>>;
  audioCues: AudioCue[];
  excerpts: AudioExcerpt[];
}

export interface SongSection {
  id: string;
  index: number;
  name: string;
  tag: string;
  startSec: number;
  endSec: number;
  startBar: number;
  endBar: number;
  accentColor: string;
  activeWidget: WidgetKind;
  noteCardTitle: string;
  noteCardBody: string;
}

export interface CommentaryItem {
  startSec: number;
  endSec: number;
  text: string;
  subtext?: string;
  accentColor?: string;
}

export interface LyricLine {
  startSec: number;
  endSec: number;
  text: string;
  translation?: string;
}

export interface ChordItem {
  startSec: number;
  endSec: number;
  symbol: string;
  degree?: string;
}

export interface RhythmPatternBlock {
  id: string;
  startSec: number;
  endSec: number;
  instrument: string;
  pattern: string;
  stepsPerBar: number;
  accentColor: string;
  legibilityMode: LegibilityMode;
  position: "top-left" | "bottom-center" | "top-right";
}

export interface StaffNoteEvent {
  startSec: number;
  endSec: number;
  midi: number;
  pitchName: string;
  durationBeats: number;
  track: "melody" | "piano_rh" | "piano_lh" | "bass" | "guitar";
  bar: number;
  beat: number;
  velocity: number;
  highlight?: boolean;
}

export interface DrumHitEvent {
  timeSec: number;
  bar: number;
  step16: number;
  lane: DrumLane;
  intensity: number;
}

export interface BarStemEnergy {
  bar: number;
  startSec: number;
  endSec: number;
  energies: Record<StemName, number>;
}

export interface SongProject {
  schemaVersion: string;
  meta: SongMeta;
  audio: AudioAssets;
  sections: SongSection[];
  commentary: CommentaryItem[];
  lyrics: LyricLine[];
  chords: ChordItem[];
  rhythmPatterns: RhythmPatternBlock[];
  staffEvents: StaffNoteEvent[];
  drumHits: DrumHitEvent[];
  stemActivity: BarStemEnergy[];
}

export interface BreakdownRenderProps {
  project: SongProject;
  renderMode: RenderMode;
  letterboxMode: LetterboxMode;
  enableAudio: boolean;
  showFooterBar: boolean;
  showSectionCard: boolean;
  showLyrics: boolean;
  showCommentary: boolean;
  [key: string]: unknown;
}
