"""Self-contained 16:9 HTML5 synchronized Style-A + Borderless Full-Width Multi-Track Timeline preview generator.

Visual design:
- 100% borderless modules across the entire 1920x1080 canvas (zero card outlines/borders)
- Full-width horizontal multi-track timeline driven by REAL transcribed MIDI (`songs/<slug>/midi/score.json`,
  respecting any manual overrides in `songs/<slug>/midi/overrides/*.mid`!):
  * Compact opaque left zone (~0..13%) -> smooth gradient (~13..44%) -> highly transparent mid-right (~44..100%)
  * Vocals: clean monophonic MIDI pitch bars
  * Guitar: clean polyphonic pure-score MIDI pitch bars (overtone-pruned, <=3 voices)
  * Bass: clean monophonic MIDI pitch bars with crisp attack ticks
  * Drums: neural ADTOF-pytorch 4-sublane percussion dashes (Hi-Hat/Crash / Tom / Snare / Kick)
- Preserved beat-sweeping rhythm metronome (`x-ox--x-`) + borderless live stem bar + Loudness & Soundbox deck + synced Chinese lyrics
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import librosa
import numpy as np

from .audio_io import load_audio
from .metrics import compute_stereo_metrics, rms_dbfs
from .schema import StemName
from .transcribe import load_current_score

TRACK_ORDER: tuple[StemName, ...] = ("vocals", "guitar", "bass", "drums", "piano", "other")


def _load_or_build_score(song_dir: Path) -> dict[str, Any]:
    """Compatibility wrapper for the shared score loader."""
    return load_current_score(song_dir)


def _validate_cues_data(cues_data: Any, duration_sec: float | None = None) -> None:
    """Reject malformed cue documents without requiring optional presentation labels."""
    if not isinstance(cues_data, dict):
        raise ValueError("Cue document must be a JSON object.")
    meta = cues_data.get("meta")
    if not isinstance(meta, dict):
        raise ValueError("Cue document requires a meta object.")
    try:
        bpm = float(meta["bpm"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Cue document requires a positive numeric meta.bpm.") from exc
    if not np.isfinite(bpm) or bpm <= 0:
        raise ValueError("Cue document requires a positive numeric meta.bpm.")
    if "beatOffsetSec" in meta:
        try:
            beat_offset = float(meta["beatOffsetSec"])
        except (TypeError, ValueError) as exc:
            raise ValueError("Cue document meta.beatOffsetSec must be numeric.") from exc
        if not np.isfinite(beat_offset):
            raise ValueError("Cue document meta.beatOffsetSec must be finite.")

    sections = cues_data.get("sections")
    if not isinstance(sections, list) or not sections:
        raise ValueError("Cue document requires at least one section.")
    if not isinstance(cues_data.get("cues"), list):
        raise ValueError("Cue document requires a cues array.")
    for field in ("lyrics", "chordGroups", "rhythmPatterns"):
        if field in cues_data and not isinstance(cues_data[field], list):
            raise ValueError(f"Cue document field '{field}' must be an array.")

    if duration_sec is None:
        return
    if not np.isfinite(duration_sec) or duration_sec <= 0:
        raise ValueError("Preview audio duration must be positive and finite.")

    # Cue timestamps are commonly rounded to tenths; permit that small edge error.
    tolerance = 0.1
    if "beatOffsetSec" in meta and not -tolerance <= float(meta["beatOffsetSec"]) <= duration_sec + tolerance:
        raise ValueError("Cue document meta.beatOffsetSec falls outside the audio duration.")

    def validate_timed_entries(field: str, entries: list[Any]) -> None:
        previous_start = -float("inf")
        previous_end = -float("inf")
        for index, entry in enumerate(entries):
            if not isinstance(entry, dict):
                raise ValueError(f"Cue document {field}[{index}] must be an object.")
            try:
                start = float(entry["startSec"])
                end = float(entry["endSec"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"Cue document {field}[{index}] requires startSec and endSec.") from exc
            if not np.isfinite(start) or not np.isfinite(end) or end <= start:
                raise ValueError(f"Cue document {field}[{index}] has invalid time ordering.")
            if start < -tolerance or end > duration_sec + tolerance:
                raise ValueError(f"Cue document {field}[{index}] falls outside the audio duration.")
            if start < previous_start - tolerance or start < previous_end - tolerance:
                raise ValueError(f"Cue document {field} entries must be ordered and non-overlapping.")
            previous_start = start
            previous_end = end

    for field in ("sections", "cues", "lyrics", "chordGroups", "rhythmPatterns"):
        validate_timed_entries(field, cues_data.get(field, []))

    for group_index, group in enumerate(cues_data.get("chordGroups", [])):
        items = group.get("items")
        if not isinstance(items, list):
            raise ValueError(f"Cue document chordGroups[{group_index}].items must be an array.")
        validate_timed_entries(f"chordGroups[{group_index}].items", items)
    for index, pattern in enumerate(cues_data.get("rhythmPatterns", [])):
        if not isinstance(pattern.get("pattern"), str) or not pattern["pattern"]:
            raise ValueError(f"Cue document rhythmPatterns[{index}] requires a non-empty pattern.")


def extract_preview_payload(song_dir: Path, hz: int = 10) -> dict[str, Any]:
    """Extract 10Hz acoustic envelopes from stems/ + load true MIDI score tracks from midi/score.json."""
    stems_dir = song_dir / "stems"
    mix_path = stems_dir / "mix_48k.wav"
    if not mix_path.is_file():
        raise FileNotFoundError(f"Expected {mix_path}. Run `separate` first.")

    score_data = _load_or_build_score(song_dir)
    score_tracks = score_data.get("tracks", {})

    sr = 22050
    mix_st, _ = load_audio(mix_path, target_sr=sr, stereo=True)
    mix_mono = 0.5 * (mix_st[0] + mix_st[1])
    duration_sec = round(len(mix_mono) / sr, 3)

    step = int(round(sr / hz))
    win = int(round(sr * 0.25))
    n_frames = max(1, int(np.ceil(len(mix_mono) / step)))

    stem_monos: dict[str, np.ndarray] = {}
    active_stems: list[str] = []
    for s in TRACK_ORDER:
        p = stems_dir / f"{s}.wav"
        if p.is_file():
            arr, _ = load_audio(p, target_sr=sr, stereo=False)
            m = arr[0]
            if rms_dbfs(m) > -55.0:
                stem_monos[s] = m
                active_stems.append(s)

    mix_db: list[float] = []
    side_mid_db: list[float] = []
    stereo_corr: list[float] = []
    centroid_hz: list[float] = []
    stems_db: dict[str, list[float]] = {s: [] for s in active_stems}

    hop = 512
    cent_frames = librosa.feature.spectral_centroid(y=mix_mono, sr=sr, hop_length=hop)[0]
    cent_times = librosa.frames_to_time(np.arange(len(cent_frames)), sr=sr, hop_length=hop)

    for k in range(n_frames):
        c_idx = k * step
        i0 = max(0, c_idx - win // 2)
        i1 = min(len(mix_mono), c_idx + win // 2)
        if i1 - i0 < 64:
            mix_db.append(-75.0)
            side_mid_db.append(-30.0)
            stereo_corr.append(1.0)
            centroid_hz.append(0.0)
            for s in active_stems:
                stems_db[s].append(-75.0)
            continue

        mix_db.append(round(rms_dbfs(mix_mono[i0:i1]), 1))
        sm, corr = compute_stereo_metrics(mix_st[:, i0:i1])
        side_mid_db.append(round(max(-35.0, min(0.0, sm)), 1))
        stereo_corr.append(round(corr, 2))

        t_sec = c_idx / sr
        ci = min(max(0, int(np.searchsorted(cent_times, t_sec))), len(cent_frames) - 1)
        centroid_hz.append(round(float(cent_frames[ci]), 0))

        for s in active_stems:
            stems_db[s].append(round(rms_dbfs(stem_monos[s][i0:i1]), 1))

    overview_bins = 240
    overview_db: list[float] = []
    bin_sz = len(mix_db) / overview_bins
    for b in range(overview_bins):
        b0 = min(len(mix_db) - 1, int(b * bin_sz))
        b1 = max(b0 + 1, min(len(mix_db), int(np.ceil((b + 1) * bin_sz))))
        overview_db.append(round(float(np.max(mix_db[b0:b1])), 1))

    tracks_data: list[dict[str, Any]] = []

    pitched_meta = [
        ("vocals", "主唱人声", "#ff5fa2", False),
        ("guitar", "电吉他", "#f5b041", True),
        ("piano", "钢琴 / 键盘", "#fb7185", True),
        ("bass", "电贝斯", "#c084fc", False),
    ]
    for tid, label, color, is_poly in pitched_meta:
        if tid not in score_tracks:
            continue
        tinfo = score_tracks[tid]
        notes = tinfo.get("notes", [])
        tracks_data.append({
            "id": tid,
            "label": label,
            "kind": "pitch",
            "poly": is_poly,
            "source": tinfo.get("source", "auto"),
            "color": color,
            "minMidi": tinfo.get("minMidi", 40),
            "maxMidi": tinfo.get("maxMidi", 76),
            "notes": notes,
        })

    if "drums" in score_tracks:
        dinfo = score_tracks["drums"]
        tracks_data.append({
            "id": "drums",
            "label": "架子鼓",
            "kind": "drums",
            "source": dinfo.get("source", "auto"),
            "color": "#e2e8f0",
            "laneColors": ["#7dd3fc", "#c4b5fd", "#f8fafc", "#fbbf24"],
            "subLabels": ["镲", "嗵", "军", "底"],
            "hits": dinfo.get("hits", []),
        })

    return {
        "hz": hz,
        "durationSec": duration_sec,
        "activeStems": active_stems,
        "tracks": tracks_data,
        "mixDb": mix_db,
        "overviewDb": overview_db,
        "sideMidDb": side_mid_db,
        "stereoCorr": stereo_corr,
        "centroidHz": centroid_hz,
        "stemsDb": stems_db,
    }


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>__TITLE__ — 16:9 无边框音画同步测试页</title>
<style>
  :root {
    --ui-accent: #38bdf8;
    --sec-accent: #ff2a9d;
    --cyan: #38bdf8;
    --amber: #f59e0b;
    --violet: #c084fc;
    --coral: #fb7185;
    --font-sans: "Microsoft YaHei", "PingFang SC", "Noto Sans SC", "Hiragino Sans GB", -apple-system, sans-serif;
    --font-mono: "JetBrains Mono", "Cascadia Mono", Consolas, monospace;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body {
    width: 100%; height: 100%; overflow: hidden;
    background: #0b0e14; font-family: var(--font-sans); color: #fff; user-select: none;
  }

  #viewport {
    position: fixed; inset: 0;
    display: flex; align-items: center; justify-content: center;
    background: #05070b;
  }

  #stage {
    position: relative; width: 1920px; height: 1080px; flex: 0 0 1920px;
    transform-origin: center center; overflow: hidden; background: #000000;
  }

  /* Background modes (100% borderless everywhere!) */
  #stage.bg-black { background: #000000; }
  #stage.bg-black .top-band, #stage.bg-black .bottom-band, #stage.bg-black .mid-window { background: #000000; }

  #stage.bg-green { background: #00ff00; }
  #stage.bg-green .top-band, #stage.bg-green .bottom-band, #stage.bg-green .mid-window { background: transparent; }

  #stage.bg-letterbox-green { background: #00ff00; }
  #stage.bg-letterbox-green .top-band, #stage.bg-letterbox-green .bottom-band { background: #000000; }
  #stage.bg-letterbox-green .mid-window { background: #00ff00; }

  #stage.bg-preview { background: #080b14; }
  #stage.bg-preview .top-band, #stage.bg-preview .bottom-band { background: #000000; }
  #stage.bg-preview .mid-window {
    background: radial-gradient(circle at 68% 46%, rgba(56,189,248,0.14), rgba(8,11,20,0.96) 74%);
  }

  .halo {
    text-shadow:
      -2px -2px 0 rgba(0,0,0,0.92),
       2px -2px 0 rgba(0,0,0,0.92),
      -2px  2px 0 rgba(0,0,0,0.92),
       2px  2px 0 rgba(0,0,0,0.92),
       0    3px 14px rgba(0,0,0,0.85);
  }

  /* === 1. TOP SAFE BAND (0..232px) — Completely Borderless === */
  .top-band {
    position: absolute; top: 0; left: 0; width: 1920px; height: 232px;
    padding: 18px 60px 12px;
  }
  .top-row-meta { display: flex; justify-content: space-between; align-items: flex-start; }
  .sec-badge { display: flex; align-items: center; gap: 16px; }
  .sec-num { font-size: 46px; font-weight: 900; line-height: 1; font-variant-numeric: tabular-nums; color: var(--ui-accent); }
  .sec-info { display: flex; flex-direction: column; gap: 4px; }
  .sec-pill {
    font-size: 13px; font-weight: 800; letter-spacing: 1.2px;
    color: var(--ui-accent); width: fit-content;
  }
  .sec-name { font-size: 20px; font-weight: 700; color: rgba(255,255,255,0.92); }

  /* Borderless right explanation block */
  .proof-card {
    max-width: 520px; background: transparent;
    padding: 4px 0 4px 16px;
    text-align: right;
  }
  .proof-label { font-size: 17px; font-weight: 800; color: var(--ui-accent); margin-bottom: 5px; }
  .proof-body { font-size: 21px; color: rgba(255,255,255,0.94); line-height: 1.42; font-weight: 500; text-wrap: pretty; }

  .hero-wrap { position: absolute; left: 60px; right: 60px; bottom: 28px; text-align: center; }
  #heroText { font-size: 52px; font-weight: 900; letter-spacing: 1px; line-height: 1.18; color: #ffffff; }

  /* === 2. MIDDLE 2.35:1 CINEMA WINDOW (232..780px, height 548px) === */
  .mid-window {
    position: absolute; top: 232px; left: 0; width: 1920px; height: 548px;
  }

  /* Middle Top Row: Sleek Borderless Studio Beat Sequencer (Left) + Live Stem Bar (Right) */
  .mid-top-row {
    position: absolute; top: 8px; left: 60px; right: 60px; height: 82px;
    display: flex; justify-content: space-between; align-items: center;
    z-index: 4;
  }
  .rhythm-box { display: flex; flex-direction: column; gap: 9px; }
  .rhythm-head { display: flex; align-items: center; gap: 12px; }
  .rhythm-inst { font-size: 20px; font-weight: 900; color: #ffffff; letter-spacing: 0.4px; }
  .rhythm-sep { color: rgba(255,255,255,0.38); font-weight: 700; font-size: 14px; }
  .rhythm-tag { font-size: 14px; font-weight: 800; color: var(--cyan); letter-spacing: 0.4px; }

  /* 4-Beat Studio Pulse Capsules */
  .beat-pills {
    display: flex; align-items: center; gap: 7px; margin-left: 8px;
    filter: drop-shadow(0 2px 6px rgba(0,0,0,0.92));
  }
  .beat-pill {
    display: flex; align-items: center; gap: 5px;
    opacity: 0.42; transition: opacity 0.06s ease, transform 0.06s ease;
  }
  .beat-pill-num {
    font-family: var(--font-mono); font-size: 11px; font-weight: 800; color: rgba(255,255,255,0.75);
  }
  .beat-pill-bar {
    width: 22px; height: 5px; border-radius: 999px;
    background: rgba(255,255,255,0.36); transition: background 0.06s ease, width 0.06s ease;
  }
  .beat-pill.now { opacity: 1; transform: translateY(-1px); }
  .beat-pill.now .beat-pill-num { color: #ffffff; }
  .beat-pill.now .beat-pill-bar {
    width: 28px; background: var(--ui-accent);
    box-shadow: 0 0 12px var(--ui-accent), 0 0 4px #ffffff;
  }

  /* Visual 16-Step Studio Groove Sequencer (replaces raw ASCII text) */
  #rhythmPattern {
    display: flex; align-items: center; gap: 9px; height: 28px;
    filter: drop-shadow(0 2px 6px rgba(0,0,0,0.92));
  }
  .rp-step {
    position: relative; width: 12px; height: 24px;
    display: flex; align-items: center; justify-content: center;
    transition: transform 0.05s ease;
  }
  .rp-step.beat-gap { margin-left: 7px; }
  .rp-step .rp-glyph {
    border-radius: 999px; transition: all 0.05s ease;
  }
  /* x = strong hit / kick / downbeat */
  .rp-step.hit-x .rp-glyph {
    width: 8px; height: 20px; background: rgba(255,255,255,0.88);
  }
  /* o = snare / backbeat / open accent */
  .rp-step.hit-o .rp-glyph {
    width: 8px; height: 14px; background: #38bdf8;
  }
  /* + = bright cymbal / syncopated spark */
  .rp-step.hit-p .rp-glyph {
    width: 8px; height: 22px; background: #fde047;
  }
  /* - = rest / subdivision pulse dot */
  .rp-step.hit-r .rp-glyph {
    width: 5px; height: 5px; background: rgba(255,255,255,0.34);
  }
  /* Active sweeping playhead highlight */
  .rp-step.lit { transform: scale(1.24); }
  .rp-step.lit.hit-x .rp-glyph {
    background: var(--ui-accent); height: 24px; width: 10px;
    box-shadow: 0 0 14px var(--ui-accent), 0 0 4px #ffffff;
  }
  .rp-step.lit.hit-o .rp-glyph {
    background: #ffffff; height: 20px; width: 10px;
    box-shadow: 0 0 14px #38bdf8, 0 0 5px #ffffff;
  }
  .rp-step.lit.hit-p .rp-glyph {
    background: #ffffff; height: 25px; width: 10px;
    box-shadow: 0 0 16px #fde047, 0 0 5px #ffffff;
  }
  .rp-step.lit.hit-r .rp-glyph {
    width: 7px; height: 7px; background: var(--ui-accent);
    box-shadow: 0 0 10px var(--ui-accent);
  }
  .rp-div {
    width: 2px; height: 18px; border-radius: 999px; margin: 0 5px;
    background: rgba(255,255,255,0.28);
  }

  /* Borderless compact horizontal "谁在响?" live stem bar */
  .stems-pillbar {
    display: flex; align-items: center; gap: 18px;
    background: transparent; padding: 6px 0;
  }
  .stems-pill-title { font-size: 14px; font-weight: 800; color: var(--amber); white-space: nowrap; }
  .stem-chip {
    display: flex; align-items: center; gap: 7px; padding: 2px 0;
    background: transparent; transition: opacity 0.08s linear;
  }
  .stem-chip.muted { opacity: 0.42; }
  .stem-chip-dot { width: 8px; height: 8px; border-radius: 50%; }
  .stem-chip-name { font-size: 15px; font-weight: 800; white-space: nowrap; }
  .stem-chip-bar { width: 52px; height: 7px; border-radius: 999px; background: rgba(255,255,255,0.18); overflow: hidden; }
  .stem-chip-fill { height: 100%; width: 0%; border-radius: 999px; transition: width 0.05s linear; }
  .stem-chip-tag { font-size: 12px; font-weight: 800; color: rgba(255,255,255,0.88); min-width: 26px; text-align: right; }
  .stem-chip.muted .stem-chip-tag { color: #fb7185; }

  /* === LEFT-HALF BORDERLESS MULTI-TRACK TIMELINE (0..960px ONLY; RIGHT HALF 100% CLEAR) ===
     Compact Left Opaque (0..10% of screen) -> Smooth Fade -> Completely Gone at Screen Center (50% = 960px)! */
  .timeline-band {
    position: absolute;
    top: 96px; left: 0; width: 960px; height: 372px;
    background: linear-gradient(
      90deg,
      rgba(9, 13, 22, 0.96) 0%,
      rgba(9, 13, 22, 0.94) 19%,
      rgba(9, 13, 22, 0.58) 33%,
      rgba(9, 13, 22, 0.18) 64%,
      rgba(9, 13, 22, 0.00) 96%,
      rgba(9, 13, 22, 0.00) 100%
    );
    overflow: hidden;
  }

  /* Canvas opacity gradient: crisp around labels & left-shifted playhead (0..32%), fading to 0% right at center (960px) */
  #timelineCanvas {
    width: 960px; height: 372px; display: block;
    -webkit-mask-image: linear-gradient(
      90deg,
      rgba(0,0,0,1.0) 0%,
      rgba(0,0,0,1.0) 32%,
      rgba(0,0,0,0.68) 54%,
      rgba(0,0,0,0.28) 78%,
      rgba(0,0,0,0.00) 100%
    );
    mask-image: linear-gradient(
      90deg,
      rgba(0,0,0,1.0) 0%,
      rgba(0,0,0,1.0) 32%,
      rgba(0,0,0,0.68) 54%,
      rgba(0,0,0,0.28) 78%,
      rgba(0,0,0,0.00) 100%
    );
  }

  /* Lower-Center of Middle Window: Beat-Highlighted Chord Strip */
  .chord-strip {
    position: absolute; bottom: 8px; left: 50%; transform: translateX(-50%);
    display: flex; gap: 38px; align-items: flex-end;
    padding: 2px 20px; white-space: nowrap; z-index: 4;
  }
  .chord-item { text-align: center; min-width: 100px; transition: transform 0.1s ease; white-space: nowrap; }
  .chord-strip:not(:empty)::before { content: "和声参考"; align-self:center; font-size:16px; color:#cbd5e1; text-shadow:0 1px 5px black, 1px 1px 2px black; }
  .chord-sym { font-size: 32px; font-weight: 900; color: rgba(255,255,255,0.84); line-height: 1.05; }
  .chord-deg { font-size: 14px; font-weight: 700; color: rgba(255,255,255,0.70); margin-top: 2px; }
  .chord-item.now .chord-sym { font-size: 42px; color: var(--sec-accent); }
  .chord-item.now .chord-deg { color: #ffffff; }

  /* === 3. BOTTOM SAFE BAND (780..1080px, height 300px) — Completely Borderless === */
  .bottom-band {
    position: absolute; top: 780px; left: 0; width: 1920px; height: 300px;
    padding: 12px 60px 14px;
    display: flex; flex-direction: column; justify-content: space-between;
  }
  .telemetry-deck { display: grid; grid-template-columns: 1.65fr 1fr; gap: 36px; height: 132px; }
  .panel {
    background: transparent;
    padding: 6px 0;
    display: flex; flex-direction: column; justify-content: space-between;
  }
  .panel-head { display: flex; justify-content: space-between; align-items: center; font-size: 14px; font-weight: 800; color: rgba(255,255,255,0.88); }
  .mono-readout { font-family: var(--font-mono); font-size: 14px; font-weight: 800; font-variant-numeric: tabular-nums; }

  .loudness-body { display: flex; gap: 16px; align-items: center; height: 86px; }
  #loudnessCanvas { flex: 1; min-width: 0; height: 80px; display: block; background: transparent; }
  .vu-meter { width: 118px; display: flex; flex-direction: column; align-items: flex-end; gap: 5px; }
  #liveDbVal { font-family: var(--font-mono); font-size: 27px; font-weight: 900; line-height: 1; color: var(--amber); font-variant-numeric: tabular-nums; }
  .vu-bar-bg { width: 100%; height: 9px; border-radius: 999px; background: rgba(255,255,255,0.16); overflow: hidden; }
  #vuBarFill { height: 100%; width: 50%; border-radius: 999px; background: linear-gradient(90deg, #38bdf8, #f59e0b, #ff2a9d); }
  #deltaBadge { font-size: 12px; font-weight: 800; color: rgba(255,255,255,0.82); }

  .soundbox-rows { display: flex; flex-direction: column; gap: 10px; justify-content: center; flex: 1; }
  .sb-row-top { display: flex; justify-content: space-between; font-size: 13px; margin-bottom: 4px; color: rgba(255,255,255,0.88); font-weight: 700; }
  .width-rail {
    position: relative; width: 100%; height: 20px; border-radius: 999px;
    background: rgba(255,255,255,0.14); overflow: hidden;
  }
  .width-center-tick { position: absolute; left: 50%; top: 0; bottom: 0; width: 2px; background: rgba(255,255,255,0.35); transform: translateX(-50%); }
  #widthCapsule {
    position: absolute; top: 3px; bottom: 3px; left: 50%; width: 14%; transform: translateX(-50%);
    border-radius: 999px; background: linear-gradient(90deg, #38bdf8, #ff2a9d, #38bdf8);
    box-shadow: 0 0 12px rgba(56,189,248,0.6); transition: width 0.06s linear;
  }
  .width-labels {
    position: absolute; inset: 0; display: flex; justify-content: space-between; align-items: center;
    padding: 0 10px; font-size: 11px; font-weight: 700; color: rgba(255,255,255,0.68); pointer-events: none;
  }

  .height-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; align-items: center; }
  .mini-bar-bg { width: 100%; height: 9px; border-radius: 999px; background: rgba(255,255,255,0.16); overflow: hidden; }
  #brightFill { height: 100%; width: 50%; border-radius: 999px; background: linear-gradient(90deg, #6366f1, #38bdf8, #fde047); }
  #vocalFill { height: 100%; width: 30%; border-radius: 999px; background: linear-gradient(90deg, #c084fc, #ff2a9d); }

  .sub-line { text-align: center; min-height: 54px; display: flex; flex-direction: column; align-items: center; justify-content: center; gap: 2px; }
  #subText { font-size: 36px; font-weight: 700; color: #ffffff; letter-spacing: 1px; line-height: 1.2; }
  #subNote { font-size: 15px; font-weight: 500; color: rgba(255,255,255,0.74); letter-spacing: 0.5px; }

  .footer-wrap { display: flex; flex-direction: column; gap: 7px; }
  .seg-bar { position: relative; width: 100%; height: 6px; border-radius: 999px; background: rgba(255,255,255,0.16); display: flex; gap: 3px; cursor: pointer; }
  .seg-chunk { height: 100%; border-radius: 3px; transition: opacity 0.15s; }
  #playDot { position: absolute; top: -4px; left: 0%; width: 14px; height: 14px; border-radius: 50%; background: #ffffff; transform: translateX(-50%); box-shadow: 0 0 12px #ffffff; pointer-events: none; }
  .footer-meta { display: flex; justify-content: space-between; align-items: center; font-size: 16px; color: rgba(255,255,255,0.85); font-variant-numeric: tabular-nums; }

  /* Floating Control Bar (Press H to hide; outside video content) */
  #controls {
    position: fixed; inset: 0 0 auto;
    z-index: 999; background: #101521;
    padding: 9px 14px; display: flex; flex-wrap: wrap; justify-content:center; align-items:center; gap:8px;
    font-size: 13px;
  }
  #controls.hidden { display: none; }
  .btn {
    background: rgba(255,255,255,0.12); color: #fff; border: none;
    border-radius: 7px; padding: 6px 12px; cursor: pointer; font-size: 13px; font-weight: 700; font-family: var(--font-sans);
  }
  .btn:hover { background: rgba(255,255,255,0.22); }
  .btn.primary { background: #38bdf8; color: #04101d; }
  select.ctrl-select {
    background: #131a2c; color: #fff; border: none;
    border-radius: 7px; padding: 6px 8px; font-size: 13px; font-weight: 700;
  }
  #scrub { flex:1 1 110px; min-width:90px; max-width:360px; accent-color:#38bdf8; cursor:pointer; }
  #secJump { max-width:min(280px,100%); text-overflow:ellipsis }
  #audioStatus { color:#7dd3fc; font-weight:600; max-width:148px; overflow:hidden; text-overflow:ellipsis; white-space:nowrap }
  #compare { display:flex; gap:4px; align-items:center; color:#aabbd0 }
  #compare .btn { color:#c9ecff; background:#213446; padding:6px 10px; }
  #compare .btn:hover { background:#325572; }
  #controls .btn { white-space:nowrap; }
  @media(max-width: 1440px){#controls{gap:6px;padding:8px} #controls .btn{padding:6px 9px}}
  @media(max-width: 1080px){#controls{gap:5px} #scrub{order:2;flex:1 1 90%;max-width:none} #controls .btn,select.ctrl-select{font-size:12px}}
</style>
</head>
<body>

<div id="controls">
  <button class="btn primary" id="btnPlay" title="空格键播放或暂停">▶ 播放 (Space)</button>
  <button class="btn" id="btnRestart" title="返回开头">↺ 0:00</button>
  <label class="btn" style="cursor:pointer;">
    选择音频
    <input type="file" id="audioFile" accept="audio/*" style="display:none;" />
  </label>
  <span id="audioStatus">无音频（纯计时模式）</span>
  <input type="range" id="scrub" aria-label="播放位置" min="0" max="1000" step="0.01" value="0" />
  <div id="compare"></div>
  <select class="ctrl-select" id="secJump" title="跳转到指定段落"></select>
  <select class="ctrl-select" id="bgMode" title="背景模式">
    <option value="black" title="#000000">纯黑底</option>
    <option value="green" title="#00FF00">全屏绿幕</option>
    <option value="letterbox-green">黑边绿幕</option>
    <option value="preview">宽屏预览</option>
  </select>
  <select class="ctrl-select" id="speedSel" title="倍速">
    <option value="1">1.0×</option>
    <option value="0.75">0.75×</option>
    <option value="1.25">1.25×</option>
  </select>
  <button class="btn" id="btnHide">隐藏控件 (H)</button>
  <button class="btn" id="btnFs">全屏 (F)</button>
</div>

<audio id="audioEl" preload="auto"></audio>

<div id="viewport">
  <div id="stage" class="bg-black">
    <!-- 1. TOP SAFE BAND -->
    <div class="top-band">
      <div class="top-row-meta">
        <div class="sec-badge">
          <div class="sec-num halo" id="secNum">01</div>
          <div class="sec-info">
            <div class="sec-pill halo" id="secTag">开场</div>
            <div class="sec-name halo" id="secName">Intro</div>
          </div>
        </div>
        <div class="proof-card" id="proofCard">
          <div class="proof-label halo" id="proofLabel">为什么这么好听？</div>
          <div class="proof-body halo" id="proofBody">准备就绪</div>
        </div>
      </div>
      <div class="hero-wrap">
        <div id="heroText" class="halo">准备播放</div>
      </div>
    </div>

    <!-- 2. MIDDLE 2.35:1 CINEMA WINDOW -->
    <div class="mid-window">
      <div class="mid-top-row">
        <div class="rhythm-box">
          <div class="rhythm-head">
            <span class="rhythm-inst halo" id="rhythmInst">节奏型</span>
            <span class="rhythm-sep halo">·</span>
            <span class="rhythm-tag halo" id="rhythmTag">节拍步进</span>
            <div class="beat-pills" id="beatDots">
              <div class="beat-pill"><span class="beat-pill-num">1</span><span class="beat-pill-bar"></span></div>
              <div class="beat-pill"><span class="beat-pill-num">2</span><span class="beat-pill-bar"></span></div>
              <div class="beat-pill"><span class="beat-pill-num">3</span><span class="beat-pill-bar"></span></div>
              <div class="beat-pill"><span class="beat-pill-num">4</span><span class="beat-pill-bar"></span></div>
            </div>
          </div>
          <div id="rhythmPattern"></div>
        </div>

        <div class="stems-pillbar" id="stemsPillbar">
          <span class="stems-pill-title halo" id="stemsCount">在响 0/4</span>
        </div>
      </div>

      <!-- Borderless Left-Half Multi-Track MIDI Timeline (Vanishes cleanly at screen center 960px) -->
      <div class="timeline-band">
        <canvas id="timelineCanvas" width="960" height="372"></canvas>
      </div>

      <div class="chord-strip" id="chordStrip"></div>
    </div>

    <!-- 3. BOTTOM SAFE BAND -->
    <div class="bottom-band">
      <div class="telemetry-deck">
        <div class="panel">
          <div class="panel-head halo">
            <span>全曲音量起伏</span>
            <span class="mono-readout" id="tensionReadout" style="color:var(--cyan);"></span>
          </div>
          <div class="loudness-body">
            <canvas id="loudnessCanvas" width="960" height="80"></canvas>
            <div class="vu-meter halo">
              <div id="liveDbVal">-12.0</div>
              <div style="font-size:11px; color:rgba(255,255,255,0.68); font-family:var(--font-mono);">实时音量 dB</div>
              <div class="vu-bar-bg"><div id="vuBarFill"></div></div>
              <div id="deltaBadge">平稳推进</div>
            </div>
          </div>
        </div>

        <div class="panel">
          <div class="panel-head halo">
            <span>声音有多宽、多亮？</span>
            <span class="mono-readout" id="widthStateTag" style="color:var(--ui-accent);">铺满双耳</span>
          </div>
          <div class="soundbox-rows">
            <div>
              <div class="sb-row-top halo">
                <span>声音包裹宽度</span>
                <span class="mono-readout" id="widthVal">左右铺开</span>
              </div>
              <div class="width-rail">
                <div class="width-center-tick"></div>
                <div id="widthCapsule"></div>
                <div class="width-labels"><span>← 左耳</span><span>居中收窄</span><span>右耳 →</span></div>
              </div>
            </div>
            <div class="height-grid">
              <div>
                <div class="sb-row-top halo">
                  <span>音色明暗</span>
                  <span class="mono-readout" id="brightVal">明亮透彻</span>
                </div>
                <div class="mini-bar-bg"><div id="brightFill"></div></div>
              </div>
              <div>
                <div class="sb-row-top halo">
                  <span>段落人声音区</span>
                  <span class="mono-readout" id="vocalVal">—</span>
                </div>
                <div class="mini-bar-bg"><div id="vocalFill"></div></div>
              </div>
            </div>
          </div>
        </div>
      </div>

      <div class="sub-line">
        <div id="subText" class="halo">按 Space 播放，或点击左上角「加载本地音频」同步测试</div>
        <div id="subNote" class="halo"></div>
      </div>

      <div class="footer-wrap">
        <div class="seg-bar" id="segBar"><div id="playDot"></div></div>
        <div class="footer-meta halo">
          <div id="footerLeft"></div>
          <div id="footerMid"></div>
          <div id="footerRight">00:00.0 / 00:00.0</div>
        </div>
      </div>
    </div>
  </div>
</div>

<script>
const DATA = __PAYLOAD_JSON__;

const STEM_LABELS = {
  vocals: { label: "人声", color: "#ff5fa2" },
  guitar: { label: "吉他", color: "#f5b041" },
  bass:   { label: "贝斯", color: "#c084fc" },
  drums:  { label: "鼓组", color: "#38bdf8" },
  piano:  { label: "钢琴", color: "#fb7185" },
  other:  { label: "其他", color: "#94a3b8" },
};

const stage = document.getElementById("stage");
const controls = document.getElementById("controls");
const audioEl = document.getElementById("audioEl");
const btnPlay = document.getElementById("btnPlay");
const btnRestart = document.getElementById("btnRestart");
const btnHide = document.getElementById("btnHide");
const btnFs = document.getElementById("btnFs");
const audioFile = document.getElementById("audioFile");
const audioStatus = document.getElementById("audioStatus");
const scrub = document.getElementById("scrub");
const secJump = document.getElementById("secJump");
const bgModeSel = document.getElementById("bgMode");
const speedSel = document.getElementById("speedSel");

const secNumEl = document.getElementById("secNum");
const secTagEl = document.getElementById("secTag");
const secNameEl = document.getElementById("secName");
const proofLabelEl = document.getElementById("proofLabel");
const proofBodyEl = document.getElementById("proofBody");
const heroTextEl = document.getElementById("heroText");
const rhythmInstEl = document.getElementById("rhythmInst");
const rhythmTagEl = document.getElementById("rhythmTag");
const rhythmPatternEl = document.getElementById("rhythmPattern");
const beatDotsDom = document.querySelectorAll("#beatDots .beat-pill");
const stemsPillbar = document.getElementById("stemsPillbar");
const stemsCountEl = document.getElementById("stemsCount");
const tlCanvas = document.getElementById("timelineCanvas");
const tlCtx = tlCanvas.getContext("2d");
const chordStripEl = document.getElementById("chordStrip");
const loudCanvas = document.getElementById("loudnessCanvas");
const loudCtx = loudCanvas.getContext("2d");
const liveDbVal = document.getElementById("liveDbVal");
const vuBarFill = document.getElementById("vuBarFill");
const deltaBadge = document.getElementById("deltaBadge");
const tensionReadout = document.getElementById("tensionReadout");
const widthStateTag = document.getElementById("widthStateTag");
const widthVal = document.getElementById("widthVal");
const widthCapsule = document.getElementById("widthCapsule");
const brightVal = document.getElementById("brightVal");
const brightFill = document.getElementById("brightFill");
const vocalVal = document.getElementById("vocalVal");
const vocalFill = document.getElementById("vocalFill");
const subTextEl = document.getElementById("subText");
const subNoteEl = document.getElementById("subNote");
const segBar = document.getElementById("segBar");
const playDot = document.getElementById("playDot");
const footerLeft = document.getElementById("footerLeft");
const footerMid = document.getElementById("footerMid");
const footerRight = document.getElementById("footerRight");

const DUR = DATA.envelopes.durationSec;
const HZ = DATA.envelopes.hz;
const BPM = DATA.meta.bpm;
const BEAT_OFFSET = DATA.meta.beatOffsetSec || 0;
const TRACKS = DATA.envelopes.tracks || [];

let hasAudio = false;
let isPlaying = false;
let currentTime = 0;
let lastPerf = 0;
let playbackRate = 1.0;
let lastHeroKey = "";
let lastChordGroupKey = "";

function fitStage() {
  const top = controls.offsetHeight;
  document.getElementById("viewport").style.top = top + "px";
  const s = Math.min(window.innerWidth / 1920, Math.max(1, window.innerHeight - top) / 1080);
  stage.style.transform = `scale(${s})`;
}
window.addEventListener("resize", fitStage);
new ResizeObserver(fitStage).observe(controls);
fitStage();

const stemDom = {};
const displayOrder = ["vocals", "guitar", "bass", "drums", "piano", "other"].filter((s) =>
  DATA.envelopes.activeStems.includes(s)
);
for (const s of displayOrder) {
  const info = STEM_LABELS[s] || { label: s, color: "#38bdf8" };
  const chip = document.createElement("div");
  chip.className = "stem-chip halo";
  chip.innerHTML = `
    <span class="stem-chip-dot" style="background:${info.color}"></span>
    <span class="stem-chip-name">${info.label}</span>
    <div class="stem-chip-bar"><div class="stem-chip-fill" style="background:${info.color}"></div></div>
    <span class="stem-chip-tag">响</span>
  `;
  stemsPillbar.appendChild(chip);
  stemDom[s] = {
    chip,
    fill: chip.querySelector(".stem-chip-fill"),
    tag: chip.querySelector(".stem-chip-tag"),
  };
}

const segEls = [];
DATA.sections.forEach((sec) => {
  const opt = document.createElement("option");
  opt.value = sec.startSec;
  opt.textContent = `${String(sec.index).padStart(2, "0")} ${sec.name} (${fmtClock(sec.startSec)})`;
  secJump.appendChild(opt);

  const chunk = document.createElement("div");
  chunk.className = "seg-chunk";
  chunk.style.width = `${((sec.endSec - sec.startSec) / DUR) * 100}%`;
  chunk.style.background = sec.accentColor || "#38bdf8";
  chunk.style.opacity = "0.42";
  segBar.insertBefore(chunk, playDot);
  segEls.push(chunk);
});

segBar.addEventListener("click", (e) => {
  const rect = segBar.getBoundingClientRect();
  const frac = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
  seekTo(frac * DUR);
});

function fmtClock(sec) {
  const s = Math.max(0, sec);
  const mm = Math.floor(s / 60);
  const ss = Math.floor(s % 60);
  const d = Math.floor((s % 1) * 10);
  return `${String(mm).padStart(2, "0")}:${String(ss).padStart(2, "0")}.${d}`;
}

function sampleEnv(arr, sec) {
  const fIdx = sec * HZ;
  const i0 = Math.max(0, Math.min(arr.length - 1, Math.floor(fIdx)));
  const i1 = Math.max(0, Math.min(arr.length - 1, i0 + 1));
  const frac = fIdx - i0;
  return arr[i0] * (1 - frac) + arr[i1] * frac;
}

function safeAccentColor(hex) {
  const mode = bgModeSel.value;
  if (mode === "green" || mode === "letterbox-green") {
    const low = (hex || "").toLowerCase();
    if (low.includes("22c55e") || low.includes("10b981") || low.includes("00ff00")) return "#38bdf8";
  }
  return hex || "#ff2a9d";
}

// === LEFT-HALF BORDERLESS MULTI-TRACK MIDI TIMELINE (0..960px; RIGHT HALF 100% CLEAR) ===
function drawTimeline(sec) {
  const W = tlCanvas.width;   // 960 (left 50% of 1920px stage)
  const H = tlCanvas.height;  // 372
  tlCtx.clearRect(0, 0, W, H);

  const labelW = 160;
  const headerH = 32;
  const plotW = W - labelW;

  // Compact left history gap = 130px (~1/3 of prior 396px), placing playhead cleanly at x=290px (15.1% of 1920px)
  const playheadX = labelW + 130;
  const beatDur = 60 / BPM;
  const barDur = beatDur * 4;
  const pxPerBar = 360;
  const pxPerSec = pxPerBar / barDur;
  const minSec = sec - (playheadX - labelW) / pxPerSec - 0.5;
  const maxSec = sec + (W - playheadX) / pxPerSec + 0.5;

  // 1. Measure Ruler ("小节") & Subtle Vertical Barlines
  tlCtx.fillStyle = "rgba(255,255,255,0.58)";
  tlCtx.font = "700 13px 'Microsoft YaHei', 'PingFang SC', sans-serif";
  tlCtx.textAlign = "right";
  tlCtx.textBaseline = "middle";
  tlCtx.fillText("小节", labelW - 22, headerH / 2 + 2);

  const firstBar = Math.max(1, Math.floor((minSec - BEAT_OFFSET) / barDur) + 1);
  const lastBar = Math.max(firstBar, Math.ceil((maxSec - BEAT_OFFSET) / barDur) + 1);

  for (let b = firstBar; b <= lastBar; b++) {
    const bt = BEAT_OFFSET + (b - 1) * barDur;
    const x = playheadX + (bt - sec) * pxPerSec;
    if (x < labelW || x > W) continue;

    tlCtx.strokeStyle = "rgba(255,255,255,0.11)";
    tlCtx.lineWidth = 1;
    tlCtx.beginPath();
    tlCtx.moveTo(x, headerH);
    tlCtx.lineTo(x, H - 6);
    tlCtx.stroke();

    tlCtx.fillStyle = x <= playheadX ? "rgba(255,255,255,0.84)" : "rgba(255,255,255,0.48)";
    tlCtx.font = "700 13px 'JetBrains Mono', Consolas, monospace";
    tlCtx.textAlign = "left";
    tlCtx.fillText(String(b), x + 5, headerH / 2 + 2);
  }

  // 2. Track Rows
  const weights = TRACKS.map((tr) => (tr.kind === "drums" ? 1.15 : tr.poly ? 1.2 : 0.95));
  const totalW = weights.reduce((a, b) => a + b, 0) || 1;
  const availH = H - headerH - 8;

  let curY = headerH + 4;
  for (let tIdx = 0; tIdx < TRACKS.length; tIdx++) {
    const tr = TRACKS[tIdx];
    const bandH = (weights[tIdx] / totalW) * availH;
    const bandTop = curY;
    const bandMid = bandTop + bandH / 2;
    const bandBot = bandTop + bandH;
    curY += bandH;

    if (tIdx > 0) {
      tlCtx.strokeStyle = "rgba(255,255,255,0.07)";
      tlCtx.lineWidth = 1;
      tlCtx.beginPath();
      tlCtx.moveTo(labelW, bandTop);
      tlCtx.lineTo(W, bandTop);
      tlCtx.stroke();
    }

    const sDb = DATA.envelopes.stemsDb[tr.id] ? sampleEnv(DATA.envelopes.stemsDb[tr.id], sec) : -75;
    const isTrackSilent = sDb <= -48;

    // Left Track Label (for drums, reserve right edge of labelW for 镲/嗵/军/底 so the 130px lane stays 100% clear)
    const labelRightX = tr.kind === "drums" ? (labelW - 32) : (labelW - 22);
    tlCtx.save();
    tlCtx.fillStyle = isTrackSilent ? "rgba(255,255,255,0.34)" : tr.color;
    tlCtx.font = "800 17px 'Microsoft YaHei', 'PingFang SC', sans-serif";
    tlCtx.textAlign = "right";
    tlCtx.textBaseline = "middle";
    tlCtx.fillText(tr.label, labelRightX, bandMid);
    if (isTrackSilent) {
      tlCtx.fillStyle = "rgba(251,113,133,0.80)";
      tlCtx.font = "700 11px 'Microsoft YaHei', sans-serif";
      tlCtx.fillText("静音", labelRightX, bandMid + 17);
    }
    tlCtx.restore();

    if (tr.kind === "drums") {
      const subLabels = tr.subLabels || ["镲", "嗵", "军", "底"];
      const padV = 11;
      const subStep = (bandH - padV * 2) / 3;
      for (let li = 0; li < 4; li++) {
        const y = bandTop + padV + li * subStep;
        tlCtx.fillStyle = "rgba(255,255,255,0.46)";
        tlCtx.font = "700 11px 'Microsoft YaHei', sans-serif";
        tlCtx.textAlign = "right";
        tlCtx.textBaseline = "middle";
        tlCtx.fillText(subLabels[li], labelW - 10, y);
      }
    }

    tlCtx.save();
    tlCtx.beginPath();
    tlCtx.rect(labelW, bandTop, plotW, bandH);
    tlCtx.clip();

    // === MONOPHONIC OR POLYPHONIC PITCH PIANO-ROLL HORIZONTAL BARS (Vocals, Guitar, Bass, Piano) ===
    if (tr.kind === "pitch") {
      tlCtx.strokeStyle = "rgba(255,255,255,0.05)";
      tlCtx.lineWidth = 1;
      for (const f of [0.25, 0.5, 0.75]) {
        tlCtx.beginPath();
        tlCtx.moveTo(labelW, bandTop + bandH * f);
        tlCtx.lineTo(W, bandTop + bandH * f);
        tlCtx.stroke();
      }

      const notes = tr.notes || [];
      const minM = tr.minMidi ?? 40;
      const maxM = Math.max(minM + 6, tr.maxMidi ?? 76);
      const padV = 10;

      let lo = 0, hi = notes.length - 1, sIdx = notes.length;
      while (lo <= hi) {
        const mid = (lo + hi) >> 1;
        if (notes[mid][1] >= minSec) { sIdx = mid; hi = mid - 1; }
        else lo = mid + 1;
      }

      for (let k = sIdx; k < notes.length; k++) {
        const [n0, n1, midi, inten = 0.8] = notes[k];
        if (n0 > maxSec) break;
        const x0 = playheadX + (n0 - sec) * pxPerSec;
        const x1 = playheadX + (n1 - sec) * pxPerSec;
        const barW = Math.max(6, x1 - x0);
        const normP = Math.max(0, Math.min(1, (midi - minM) / (maxM - minM)));
        const y = bandBot - padV - normP * (bandH - padV * 2);

        const isActive = sec >= n0 && sec <= n1;
        const isPast = n1 < sec;
        const thickness = tr.poly ? (3.0 + inten * 1.8) : 4.4;

        if (isActive) {
          tlCtx.save();
          tlCtx.fillStyle = tr.color;
          tlCtx.shadowColor = tr.color;
          tlCtx.shadowBlur = 10;
          tlCtx.fillRect(x0, y - thickness * 0.6, Math.max(2, playheadX - x0), thickness * 1.2);
          tlCtx.restore();

          tlCtx.fillStyle = tr.color;
          tlCtx.globalAlpha = 0.52;
          tlCtx.fillRect(playheadX, y - thickness * 0.5, Math.max(0, x1 - playheadX), thickness);
          tlCtx.globalAlpha = 1;

          tlCtx.save();
          tlCtx.fillStyle = "#ffffff";
          tlCtx.shadowColor = "#ffffff";
          tlCtx.shadowBlur = 10;
          tlCtx.beginPath();
          tlCtx.arc(playheadX, y, tr.poly ? 3.6 : 4.2, 0, Math.PI * 2);
          tlCtx.fill();
          tlCtx.restore();
        } else {
          tlCtx.fillStyle = tr.color;
          tlCtx.globalAlpha = isPast ? (0.50 + inten * 0.44) : (0.34 + inten * 0.30);
          tlCtx.fillRect(x0, y - thickness / 2, barW, thickness);
          tlCtx.fillRect(x0, y - thickness - 2, 1.5, thickness * 2 + 4);
          tlCtx.globalAlpha = 1;
        }
      }
    }

    // === 4-SUBLANE HORIZONTAL DRUM DASHES ===
    else if (tr.kind === "drums") {
      const subCount = 4;
      const laneColors = tr.laneColors || ["#7dd3fc", "#c4b5fd", "#f8fafc", "#fbbf24"];
      const padV = 11;
      const subStep = (bandH - padV * 2) / (subCount - 1);

      for (let li = 0; li < subCount; li++) {
        const y = bandTop + padV + li * subStep;
        tlCtx.strokeStyle = "rgba(255,255,255,0.09)";
        tlCtx.lineWidth = 1;
        tlCtx.beginPath();
        tlCtx.moveTo(labelW, y);
        tlCtx.lineTo(W, y);
        tlCtx.stroke();
      }

      const hits = tr.hits || [];
      let lo = 0, hi = hits.length - 1, sIdx = hits.length;
      while (lo <= hi) {
        const mid = (lo + hi) >> 1;
        if (hits[mid][0] >= minSec) { sIdx = mid; hi = mid - 1; }
        else lo = mid + 1;
      }

      for (let k = sIdx; k < hits.length; k++) {
        const [ht, laneIdx, inten, midiPitch = 0] = hits[k];
        if (ht > maxSec) break;
        const x = playheadX + (ht - sec) * pxPerSec;
        const y = bandTop + padV + laneIdx * subStep;
        const isCrash = laneIdx === 0 && midiPitch === 49;
        const dashW = (isCrash ? 18 : 10) + inten * 8;
        const isHitNow = Math.abs(ht - sec) < 0.045;
        const isPast = ht < sec;
        const baseColor = isCrash ? "#fef08a" : laneColors[laneIdx];

        tlCtx.save();
        if (isHitNow) {
          tlCtx.fillStyle = "#ffffff";
          tlCtx.shadowColor = baseColor;
          tlCtx.shadowBlur = 12;
          tlCtx.fillRect(x - dashW / 2, y - 3.2, dashW + 4, 6.4);
        } else {
          tlCtx.fillStyle = baseColor;
          tlCtx.globalAlpha = isPast ? (0.58 + inten * 0.38) : (0.36 + inten * 0.28);
          tlCtx.fillRect(x - dashW / 2, y - (isCrash ? 2.8 : 2.2), dashW, isCrash ? 5.6 : 4.4);
        }
        tlCtx.restore();
      }
    }

    tlCtx.restore();
  }

  // 3. Sleek Beat-Pulsing Vertical Playhead Line (shifted left to x=290px)
  const beatFrac = ((sec - BEAT_OFFSET) / beatDur) % 1;
  const pulse = Math.max(0, 1 - Math.abs(beatFrac < 0 ? beatFrac + 1 : beatFrac) * 4.5);
  tlCtx.save();
  const lineGrad = tlCtx.createLinearGradient(0, headerH - 4, 0, H - 4);
  lineGrad.addColorStop(0, "rgba(255,255,255,0.98)");
  lineGrad.addColorStop(0.85, "rgba(255,255,255,0.88)");
  lineGrad.addColorStop(1, "rgba(255,255,255,0.22)");
  tlCtx.strokeStyle = lineGrad;
  tlCtx.shadowColor = "#38bdf8";
  tlCtx.shadowBlur = 10 + pulse * 12;
  tlCtx.lineWidth = 2 + pulse * 0.8;
  tlCtx.beginPath();
  tlCtx.moveTo(playheadX, headerH - 4);
  tlCtx.lineTo(playheadX, H - 4);
  tlCtx.stroke();

  tlCtx.fillStyle = "#ffffff";
  tlCtx.beginPath();
  tlCtx.arc(playheadX, headerH - 4, 3.8 + pulse * 1.4, 0, Math.PI * 2);
  tlCtx.fill();
  tlCtx.restore();
}

function drawLoudnessCanvas(sec) {
  const w = loudCanvas.width;
  const h = loudCanvas.height;
  loudCtx.clearRect(0, 0, w, h);

  const ov = DATA.envelopes.overviewDb;
  const n = ov.length;
  const barW = w / n;
  const progX = (sec / DUR) * w;

  for (let i = 0; i < n; i++) {
    const db = ov[i];
    const norm = Math.max(0.04, Math.min(1, (db + 42) / 36));
    const bh = norm * (h - 8);
    const x = i * barW;
    loudCtx.fillStyle = x <= progX ? (db > -11.2 ? "#f59e0b" : "#38bdf8") : "rgba(255,255,255,0.28)";
    loudCtx.fillRect(x, h - bh - 2, Math.max(1.8, barW - 1.2), bh);
  }

  loudCtx.fillStyle = "#ffffff";
  loudCtx.fillRect(Math.max(0, progX - 1.5), 0, 3, h);
}

function renderFrame(sec) {
  sec = Math.max(0, Math.min(DUR, sec));
  const beatDur = 60 / BPM;
  const relBeat = Math.max(0, (sec - BEAT_OFFSET) / beatDur);
  const barNum = Math.floor(relBeat / 4) + 1;
  const beatInBar = sec < BEAT_OFFSET ? -1 : Math.floor(relBeat) % 4;

  beatDotsDom.forEach((el, idx) => el.classList.toggle("now", idx === beatInBar));

  const secIdx = Math.max(0, DATA.sections.findLastIndex(s => s.startSec <= sec));
  const activeSec = DATA.sections[secIdx];
  const cue = DATA.cues.find((c) => sec >= c.startSec && sec < c.endSec);
  const secAccent = safeAccentColor(activeSec?.accentColor || "#ff2a9d");
  // Only the bottom segmented progress bar and active chord symbol change color per section
  document.documentElement.style.setProperty("--sec-accent", secAccent);

  if (activeSec) {
    secNumEl.textContent = String(activeSec.index).padStart(2, "0");
    secTagEl.textContent = activeSec.tag || "段落";
    secNameEl.textContent = activeSec.name;
    proofLabelEl.textContent = cue?.focus ? "听 " + cue.focus : activeSec.proofLabel || "为什么这么好听？";
    proofBodyEl.textContent = cue?.detail || activeSec.proofBody || "";
  }

  const heroText = cue ? cue.text : (activeSec?.caption || activeSec?.name || "");
  if (heroText !== lastHeroKey) {
    lastHeroKey = heroText;
    heroTextEl.textContent = heroText;
  }

  const lyric = (DATA.lyrics || []).find((l) => sec >= l.startSec && sec < l.endSec);
  if (lyric) {
    subTextEl.textContent = lyric.zh || lyric.en || lyric.text || "";
    subTextEl.style.opacity = "1";
    subNoteEl.textContent = lyric.jp || (lyric.zh ? lyric.en : "") || "";
  } else {
    subTextEl.textContent = activeSec?.instrumentalHint || "";
    subTextEl.style.opacity = activeSec?.instrumentalHint ? "0.6" : "0";
    subNoteEl.textContent = "";
  }

  const rp = DATA.rhythmPatterns.find((p) => sec >= p.startSec && sec < p.endSec) || DATA.rhythmPatterns[0];
  if (rp) {
    rhythmInstEl.textContent = rp.instrument;
    rhythmTagEl.textContent = rp.badge || "节奏型";
    const playable = rp.pattern.replace(/\|/g, "").length;
    const stepDur = (beatDur * 4) / (rp.stepsPerBar || 16);
    const activeStep = playable > 0 && sec >= BEAT_OFFSET ? Math.floor((sec - BEAT_OFFSET) / stepDur) % playable : -1;
    let cursor = -1;
    let html = "";
    for (const ch of rp.pattern) {
      if (ch === "|") {
        html += `<span class="rp-div"></span>`;
      } else {
        cursor += 1;
        const low = ch.toLowerCase();
        const kindCls = low === "x" ? "hit-x" : low === "o" ? "hit-o" : low === "+" ? "hit-p" : "hit-r";
        const gapCls = (cursor > 0 && cursor % 4 === 0 && cursor !== 8) ? "beat-gap" : "";
        const litCls = cursor === activeStep ? "lit" : "";
        html += `<span class="rp-step ${kindCls} ${gapCls} ${litCls}"><span class="rp-glyph"></span></span>`;
      }
    }
    rhythmPatternEl.innerHTML = html;
  }

  drawTimeline(sec);

  const cg = DATA.chordGroups.find((g) => sec >= g.startSec && sec < g.endSec);
  if (cg) {
    if (cg.id !== lastChordGroupKey) {
      lastChordGroupKey = cg.id;
      chordStripEl.innerHTML = cg.items
        .map((it, idx) => `<div class="chord-item" data-idx="${idx}"><div class="chord-sym halo">${it.symbol}</div><div class="chord-deg halo">${it.degree || ""}</div></div>`)
        .join("");
    }
    const itemsDom = chordStripEl.querySelectorAll(".chord-item");
    cg.items.forEach((it, idx) => {
      if (itemsDom[idx]) itemsDom[idx].classList.toggle("now", sec >= it.startSec && sec < it.endSec);
    });
  } else if (lastChordGroupKey !== "") {
    lastChordGroupKey = "";
    chordStripEl.innerHTML = "";
  }

  let activeCount = 0;
  for (const s of displayOrder) {
    const sDb = sampleEnv(DATA.envelopes.stemsDb[s], sec);
    const isOn = sDb > -48.0;
    if (isOn) activeCount += 1;
    const pct = isOn ? Math.max(10, Math.min(100, ((sDb + 50) / 40) * 100)) : 0;
    stemDom[s].fill.style.width = `${pct.toFixed(1)}%`;
    stemDom[s].tag.textContent = isOn ? "响" : "静音";
    stemDom[s].chip.classList.toggle("muted", !isOn);
  }
  stemsCountEl.textContent = `在响 ${activeCount}/${displayOrder.length} 轨`;

  const curDb = sampleEnv(DATA.envelopes.mixDb, sec);
  const curSideMid = sampleEnv(DATA.envelopes.sideMidDb, sec);
  const curCent = sampleEnv(DATA.envelopes.centroidHz, sec);

  drawLoudnessCanvas(sec);
  liveDbVal.textContent = curDb > -68 ? curDb.toFixed(1) : "-∞";
  vuBarFill.style.width = `${Math.max(2, Math.min(100, ((curDb + 44) / 36) * 100)).toFixed(1)}%`;
  deltaBadge.textContent = curDb <= -60 ? "静音" : curDb > -10.8 ? "响亮" : curDb < -22 ? "轻柔" : "适中";

  const tz = activeSec?.tensionZ ?? 0;
  tensionReadout.textContent = "段落强度 · " + (tz >= 0.45 ? "较强" : tz <= -0.7 ? "很轻" : tz < -0.1 ? "较轻" : "适中");

  const wNorm = Math.max(0.08, Math.min(0.96, (curSideMid + 24) / 16));
  widthCapsule.style.width = `${(wNorm * 100).toFixed(1)}%`;
  if (curDb <= -60) {
    widthCapsule.style.width = "0"; widthStateTag.textContent = ""; widthVal.textContent = "—";
  } else if (curSideMid <= -16.5) {
    widthStateTag.textContent = "居中"; widthVal.textContent = "较窄";
  } else if (curSideMid >= -11.0) {
    widthStateTag.textContent = "两侧展开"; widthVal.textContent = "较宽";
  } else {
    widthStateTag.textContent = "适中"; widthVal.textContent = "中等";
  }

  brightFill.style.width = `${Math.max(4, Math.min(100, ((curCent - 600) / 2000) * 100)).toFixed(1)}%`;
  brightVal.textContent = curDb <= -60 ? "—" : curCent < 1350 ? "偏暗" : curCent > 2050 ? "明亮" : "适中";
  if (curDb <= -60) brightFill.style.width = "0";

  vocalVal.textContent = activeSec?.vocalLabel || "纯乐器演奏";
  vocalFill.style.width = `${activeSec?.vocalHeightPct ?? 0}%`;

  const pct = (sec / DUR) * 100;
  playDot.style.left = `${pct.toFixed(2)}%`;
  segEls.forEach((el, idx) => { el.style.opacity = idx === secIdx ? "1" : "0.38"; });
  scrub.value = String((sec / DUR) * 1000);
  secJump.value = String(activeSec?.startSec ?? 0);

  footerLeft.innerHTML = `<strong style="color:#fff;">${DATA.meta.title}</strong> · ${DATA.meta.artist}${activeSec ? `  |  ${activeSec.name}` : ""}`;
  footerMid.textContent = `${DATA.meta.keySignature} · ${BPM} BPM · 4/4 拍 · ` + (sec < BEAT_OFFSET ? "弱起" : `第 ${barNum} 小节`);
  footerRight.textContent = `${fmtClock(sec)} / ${fmtClock(DUR)}`;
}

function seekTo(sec) {
  currentTime = Math.max(0, Math.min(DUR, sec));
  if (hasAudio && audioEl.readyState >= 1) audioEl.currentTime = currentTime;
  renderFrame(currentTime);
}

function finished() {
  isPlaying = false;
  audioEl.pause();
  currentTime = DUR;
  btnPlay.textContent = "▶ 重播 (Space)";
  renderFrame(DUR);
}

function startAudio() {
  audioEl.currentTime = currentTime;
  audioEl.playbackRate = playbackRate;
  audioEl.play().catch(error => {
    if (error.name === "AbortError" || !hasAudio) return;
    isPlaying = false;
    audioStatus.textContent = "播放失败，请重新选择音频";
    btnPlay.textContent = "▶ 播放 (Space)";
  });
}

function togglePlay() {
  if (isPlaying) {
    isPlaying = false;
    if (hasAudio) audioEl.pause();
    btnPlay.textContent = "▶ 播放 (Space)";
  } else {
    if (currentTime >= DUR) seekTo(0);
    isPlaying = true;
    lastPerf = performance.now();
    if (hasAudio && audioEl.readyState >= 1) startAudio();
    btnPlay.textContent = "⏸ 暂停 (Space)";
  }
}

function loop(now) {
  if (isPlaying) {
    if (hasAudio && !audioEl.paused) currentTime = audioEl.currentTime;
    else if (!hasAudio) currentTime += ((now - lastPerf) / 1000) * playbackRate;
    if (currentTime >= DUR) finished();
    else renderFrame(currentTime);
  }
  lastPerf = now;
  requestAnimationFrame(loop);
}

btnPlay.addEventListener("click", togglePlay);
btnRestart.addEventListener("click", () => seekTo(0));
btnHide.addEventListener("click", () => controls.classList.toggle("hidden"));
stage.addEventListener("dblclick", () => controls.classList.toggle("hidden"));
btnFs.addEventListener("click", () => {
  if (!document.fullscreenElement) document.documentElement.requestFullscreen?.();
  else document.exitFullscreen?.();
});
scrub.addEventListener("input", () => seekTo((Number(scrub.value) / 1000) * DUR));
secJump.addEventListener("change", () => seekTo(Number(secJump.value)));
bgModeSel.addEventListener("change", () => {
  stage.className = `bg-${bgModeSel.value}`;
  renderFrame(currentTime);
});
speedSel.addEventListener("change", () => {
  playbackRate = Number(speedSel.value);
  if (hasAudio) audioEl.playbackRate = playbackRate;
});
let chosenAudio = "";
function loadAudio(src, label) {
  audioEl.pause();
  chosenAudio = label;
  hasAudio = true;
  audioStatus.textContent = "读取音频…";
  audioEl.src = src;
}
audioEl.addEventListener("loadedmetadata", () => {
  const ok = Math.abs(audioEl.duration - DUR) < 0.5;
  audioStatus.textContent = ok ? "已载入 · " + chosenAudio : "音频时长不符";
  audioStatus.title = chosenAudio + " · " + fmtClock(audioEl.duration);
  audioEl.currentTime = currentTime;
  if (isPlaying) startAudio();
});
audioEl.addEventListener("error", () => {
  hasAudio = false;
  isPlaying = false;
  btnPlay.textContent = "▶ 播放 (Space)";
  audioStatus.textContent = "未载入 · 请选音频";
});
audioEl.addEventListener("ended", finished);
audioFile.addEventListener("change", (e) => {
  const file = e.target.files?.[0];
  if (!file) return;
  if (audioEl.src.startsWith("blob:")) URL.revokeObjectURL(audioEl.src);
  loadAudio(URL.createObjectURL(file), file.name);
});

const compare = document.getElementById("compare");
for (const point of DATA.meta.listenPoints || []) {
  const button = document.createElement("button");
  button.className = "btn";
  button.textContent = point.label;
  button.title = "回听 " + fmtClock(point.timeSec);
  button.onclick = () => {
    seekTo(point.timeSec);
    if (!isPlaying) togglePlay();
  };
  compare.appendChild(button);
}

window.addEventListener("keydown", (e) => {
  if (e.code === "Space") { e.preventDefault(); togglePlay(); }
  else if (e.key === "h" || e.key === "H") controls.classList.toggle("hidden");
  else if (e.key === "f" || e.key === "F") btnFs.click();
  else if (e.code === "ArrowRight") seekTo(currentTime + 5);
  else if (e.code === "ArrowLeft") seekTo(currentTime - 5);
});

const params = new URLSearchParams(window.location.search);
if (params.get("bg")) {
  bgModeSel.value = params.get("bg");
  stage.className = `bg-${bgModeSel.value}`;
}
if (params.get("hud") === "0") controls.classList.add("hidden");
if (params.get("t")) currentTime = Math.max(0, Math.min(DUR, Number(params.get("t")) || 0));
if (DATA.meta.audioSrc) {
  const url = new URL(DATA.meta.audioSrc, location.href);
  if (url.protocol === location.protocol && url.host === location.host) loadAudio(url.href, "原曲");
}

fitStage();
renderFrame(currentTime);
requestAnimationFrame(loop);
</script>
</body>
</html>
"""


def build_html_preview(song_dir: Path, cues_path: Path, out_html: Path) -> Path:
    """Combine real polyphonic/monophonic pitch bars, drum sublanes, 10Hz envelopes & cues into preview.html."""
    cues_data = json.loads(cues_path.read_text(encoding="utf-8"))
    _validate_cues_data(cues_data)
    envelopes = extract_preview_payload(song_dir, hz=10)
    _validate_cues_data(cues_data, float(envelopes.get("durationSec", 0.0)))

    payload = {
        "meta": cues_data["meta"],
        "sections": cues_data["sections"],
        "cues": cues_data["cues"],
        "lyrics": cues_data.get("lyrics", []),
        "rhythmPatterns": cues_data.get("rhythmPatterns", []),
        "chordGroups": cues_data.get("chordGroups", []),
        "envelopes": envelopes,
    }

    title = f"{cues_data['meta'].get('artist', '')} - {cues_data['meta'].get('title', song_dir.name)}".strip(" -")
    html = HTML_TEMPLATE.replace("__TITLE__", title).replace(
        "__PAYLOAD_JSON__",
        json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
    )
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(html, encoding="utf-8")
    return out_html
