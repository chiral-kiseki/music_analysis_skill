"""Strict Pydantic v2 schema shared with renderer/src/types/project.ts."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

StemName = Literal["vocals", "drums", "bass", "guitar", "piano", "other"]
DrumLane = Literal["hihat", "tom", "snare", "kick"]
LegibilityMode = Literal["stroke", "glass", "raw-dark", "raw-light"]
WidgetKind = Literal["none", "rhythm", "chords", "staff", "drums", "stems"]


class SongMeta(BaseModel):
    slug: str
    title: str
    artist: str = ""
    subtitle: str = ""
    durationSec: float = Field(gt=0)
    fps: int = 60
    width: int = 1920
    height: int = 1080
    bpm: float = Field(default=120.0, gt=0)
    timeSignature: tuple[int, int] = (4, 4)
    keySignature: str = "C major"
    beatOffsetSec: float = 0.0


class AudioCue(BaseModel):
    """Dynamic stem Solo/Mute cue along the main timeline."""

    id: str
    startSec: float
    endSec: float
    label: str = ""
    solo: list[StemName] = Field(default_factory=list)
    mute: list[StemName] = Field(default_factory=list)
    backgroundGain: float = Field(default=0.12, ge=0.0, le=1.0)
    fadeSec: float = Field(default=0.25, ge=0.0)


class AudioExcerpt(BaseModel):
    """Isolated/slow-motion excerpt definition for clip extraction or breakout."""

    id: str
    sourceStartSec: float
    sourceEndSec: float
    playbackRate: float = Field(default=1.0, gt=0.25, le=2.0)
    solo: list[StemName] = Field(default_factory=list)
    mute: list[StemName] = Field(default_factory=list)
    backgroundGain: float = Field(default=0.0, ge=0.0, le=1.0)
    label: str = ""
    outputFile: str | None = None


class AudioAssets(BaseModel):
    fullMix: str | None = None
    stems: dict[StemName, str] = Field(default_factory=dict)
    audioCues: list[AudioCue] = Field(default_factory=list)
    excerpts: list[AudioExcerpt] = Field(default_factory=list)


class SongSection(BaseModel):
    id: str
    index: int
    name: str
    tag: str = ""
    startSec: float
    endSec: float
    startBar: int = 1
    endBar: int = 1
    accentColor: str = "#FF2A9D"
    activeWidget: WidgetKind = "none"
    noteCardTitle: str = ""
    noteCardBody: str = ""


class CommentaryItem(BaseModel):
    startSec: float
    endSec: float
    text: str
    subtext: str = ""
    accentColor: str = "#FFFFFF"


class LyricLine(BaseModel):
    startSec: float
    endSec: float
    text: str
    translation: str = ""


class ChordItem(BaseModel):
    startSec: float
    endSec: float
    symbol: str
    degree: str = ""


class RhythmPatternBlock(BaseModel):
    """Video 2 (BV1dsqEBBE8Z) style step-text groove strip: e.g. xoo---x-|xoo+----"""

    id: str
    startSec: float
    endSec: float
    instrument: str
    pattern: str
    stepsPerBar: int = 16
    accentColor: str = "#FF2A9D"
    legibilityMode: LegibilityMode = "stroke"
    position: Literal["top-left", "bottom-center", "top-right"] = "top-left"


class StaffNoteEvent(BaseModel):
    """Single musical note event for scrolling 5-line staff visualization."""

    startSec: float
    endSec: float
    midi: int = Field(ge=21, le=108)
    pitchName: str  # e.g. "E4", "C#5"
    durationBeats: float = Field(default=0.5, gt=0)
    track: Literal["melody", "piano_rh", "piano_lh", "bass", "guitar"] = "melody"
    bar: int = 1
    beat: float = 1.0
    velocity: float = Field(default=0.8, ge=0.0, le=1.0)
    highlight: bool = False


class DrumHitEvent(BaseModel):
    timeSec: float
    bar: int
    step16: int = Field(ge=0, le=15)
    lane: DrumLane
    intensity: float = Field(default=0.8, ge=0.0, le=1.0)


class BarStemEnergy(BaseModel):
    bar: int
    startSec: float
    endSec: float
    energies: dict[StemName, float]  # normalized 0.0 - 1.0


class SongProject(BaseModel):
    schemaVersion: str = "1.0.0"
    meta: SongMeta
    audio: AudioAssets = Field(default_factory=AudioAssets)
    sections: list[SongSection] = Field(default_factory=list)
    commentary: list[CommentaryItem] = Field(default_factory=list)
    lyrics: list[LyricLine] = Field(default_factory=list)
    chords: list[ChordItem] = Field(default_factory=list)
    rhythmPatterns: list[RhythmPatternBlock] = Field(default_factory=list)
    staffEvents: list[StaffNoteEvent] = Field(default_factory=list)
    drumHits: list[DrumHitEvent] = Field(default_factory=list)
    stemActivity: list[BarStemEnergy] = Field(default_factory=list)
