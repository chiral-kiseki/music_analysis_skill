"""Self-contained 16:9 HTML5 synchronized Style-A + Rhythm-Game Highway + Telemetry preview generator.

Produces a single offline-ready `preview.html` (1920x1080 scaled to any viewport) driven by
real audio events and 10 Hz envelopes extracted directly from the separated WAV stems:
- Dual playback: built-in local audio file sync (URL.createObjectURL, zero CORS) OR standalone timer
- 4 instant background modes: Pure Black (#000000), Full Green Screen (#00FF00),
  Letterbox Black Bars + Green Center, and Cinema Preview Guides
- Always-visible in-video components (never collapsed, audience-friendly phrasing):
  1. Top Safe Band: Section badge + accessible Style-A headline + plain-language explanation card
  2. Middle 2.35:1 Window:
     - Upper-Left: Beat-sweeping rhythm strip / metronome (preserved!)
     - Mid/Lower-Left: 4-Lane Rhythm-Game Falling-Note Highway (音游下落滑块音轨: 人声/吉他/贝斯/鼓)
     - Upper-Right: Live Stem Activity Meters ("谁在响?")
     - Lower-Center: Inline Beat-Highlighted Chord Progression Strip
  3. Bottom Safe Band: Full-song + real-time Loudness Envelope ("全曲音量起伏"),
     Soundbox Width/Brightness/Vocal gauges in plain music-lover terms, subtitle line & progress bar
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

ALL_STEMS: tuple[StemName, ...] = ("vocals", "drums", "bass", "guitar", "piano", "other")
HIGHWAY_ORDER: tuple[StemName, ...] = ("vocals", "guitar", "bass", "drums", "piano", "other")


def _extract_percussive_notes(mono: np.ndarray, sr: int, min_gap_sec: float = 0.09) -> list[list[float]]:
    """Extract crisp tap-note blocks [startSec, endSec, intensity] for drums."""
    hop = 256
    env = librosa.onset.onset_strength(y=mono, sr=sr, hop_length=hop)
    peak_env = float(np.percentile(env, 99.5)) if len(env) else 1.0
    if peak_env <= 1e-6:
        return []
    norm = np.clip(env / peak_env, 0.0, 1.0)
    frames = librosa.onset.onset_detect(
        onset_envelope=norm,
        sr=sr,
        hop_length=hop,
        delta=0.14,
        wait=max(2, int(round(min_gap_sec * sr / hop))),
        units="frames",
    )
    notes: list[list[float]] = []
    for f in frames:
        t = float(librosa.frames_to_time(f, sr=sr, hop_length=hop))
        val = float(norm[min(f, len(norm) - 1)])
        if val < 0.16:
            continue
        notes.append([round(t, 3), round(t + 0.09, 3), round(val, 2)])
    return notes


def _extract_sustained_sliders(
    mono: np.ndarray,
    sr: int,
    db_thresh: float = -39.0,
    split_onsets: bool = True,
    min_dur: float = 0.10,
    merge_gap: float = 0.10,
) -> list[list[float]]:
    """Extract rhythm-game hold sliders [startSec, endSec, intensity] from tonal stems (vocals/guitar/bass)."""
    hop = 512
    rms = librosa.feature.rms(y=mono, frame_length=1024, hop_length=hop)[0]
    times = librosa.frames_to_time(np.arange(len(rms)), sr=sr, hop_length=hop)
    dbs = 20.0 * np.log10(rms + 1e-12)
    peak_db = float(np.percentile(dbs, 98)) if len(dbs) else -10.0
    active = dbs > db_thresh

    # 1. Build contiguous active regions
    raw_spans: list[tuple[float, float]] = []
    in_seg = False
    s0 = 0.0
    for idx, flag in enumerate(active):
        t = float(times[idx])
        if flag and not in_seg:
            in_seg = True
            s0 = t
        elif (not flag) and in_seg:
            raw_spans.append((s0, t))
            in_seg = False
    if in_seg and len(times):
        raw_spans.append((s0, float(times[-1])))

    # Merge tiny micro-gaps
    merged: list[tuple[float, float]] = []
    for a, b in raw_spans:
        if merged and (a - merged[-1][1]) <= merge_gap:
            merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))

    # 2. Optionally split long sustained spans at strong rhythmic attacks so sliders feel musical
    onset_times: np.ndarray = np.array([])
    if split_onsets:
        oenv = librosa.onset.onset_strength(y=mono, sr=sr, hop_length=hop)
        omax = float(np.percentile(oenv, 99)) if len(oenv) else 1.0
        if omax > 1e-6:
            onorm = oenv / omax
            oframes = librosa.onset.onset_detect(
                onset_envelope=onorm,
                sr=sr,
                hop_length=hop,
                delta=0.22,
                wait=max(3, int(round(0.16 * sr / hop))),
                units="frames",
            )
            onset_times = librosa.frames_to_time(oframes, sr=sr, hop_length=hop)

    sliders: list[list[float]] = []
    for a, b in merged:
        if b - a < min_dur:
            continue
        cuts = [a]
        if split_onsets and len(onset_times):
            inner = onset_times[(onset_times > a + 0.14) & (onset_times < b - 0.10)]
            for ot in inner:
                if float(ot) - cuts[-1] >= 0.16:
                    cuts.append(float(ot))
        cuts.append(b)

        for k in range(len(cuts) - 1):
            c0, c1 = cuts[k], cuts[k + 1]
            # Leave a tiny visual breath between consecutive sliders
            vis_end = max(c0 + 0.08, c1 - 0.04) if k < len(cuts) - 2 else c1
            i0 = int(np.searchsorted(times, c0))
            i1 = max(i0 + 1, int(np.searchsorted(times, c1)))
            seg_db = float(np.mean(dbs[i0:min(len(dbs), i1)]))
            inten = float(np.clip((seg_db - db_thresh) / max(6.0, peak_db - db_thresh), 0.28, 1.0))
            sliders.append([round(c0, 3), round(vis_end, 3), round(inten, 2)])

    return sliders


def extract_10hz_envelopes_and_notes(song_dir: Path, hz: int = 10) -> dict[str, Any]:
    """Extract compact 10 Hz envelopes + real stem note sliders for the rhythm-game highway."""
    stems_dir = song_dir / "stems"
    mix_path = stems_dir / "mix_48k.wav"
    if not mix_path.is_file():
        raise FileNotFoundError(f"Expected {mix_path}. Run `separate` first.")

    sr = 22050
    mix_st, _ = load_audio(mix_path, target_sr=sr, stereo=True)
    mix_mono = 0.5 * (mix_st[0] + mix_st[1])
    duration_sec = round(len(mix_mono) / sr, 3)

    step = int(round(sr / hz))
    win = int(round(sr * 0.25))
    n_frames = max(1, int(np.ceil(len(mix_mono) / step)))

    stem_monos: dict[str, np.ndarray] = {}
    active_stems: list[str] = []
    for s in HIGHWAY_ORDER:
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
    bin_sz = max(1, len(mix_db) / overview_bins)
    for b in range(overview_bins):
        b0 = int(b * bin_sz)
        b1 = max(b0 + 1, min(len(mix_db), int((b + 1) * bin_sz)))
        overview_db.append(round(float(np.max(mix_db[b0:b1])), 1))

    # Extract real rhythm-game highway sliders for up to 4 main active lanes
    highway_lanes = active_stems[:4]
    highway_notes: dict[str, list[list[float]]] = {}
    for lane in highway_lanes:
        m = stem_monos[lane]
        if lane == "drums":
            highway_notes[lane] = _extract_percussive_notes(m, sr, min_gap_sec=0.09)
        elif lane == "vocals":
            highway_notes[lane] = _extract_sustained_sliders(m, sr, db_thresh=-36.0, split_onsets=False, min_dur=0.14, merge_gap=0.14)
        elif lane == "bass":
            highway_notes[lane] = _extract_sustained_sliders(m, sr, db_thresh=-40.0, split_onsets=True, min_dur=0.11, merge_gap=0.08)
        else:
            highway_notes[lane] = _extract_sustained_sliders(m, sr, db_thresh=-39.0, split_onsets=True, min_dur=0.10, merge_gap=0.08)

    return {
        "hz": hz,
        "durationSec": duration_sec,
        "activeStems": active_stems,
        "highwayLanes": highway_lanes,
        "highwayNotes": highway_notes,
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
<title>__TITLE__ — 16:9 音画同步测试页</title>
<style>
  :root {
    --accent: #ff2a9d;
    --cyan: #38bdf8;
    --amber: #f59e0b;
    --violet: #a78bfa;
    --coral: #fb7185;
    --font-sans: "Microsoft YaHei", "PingFang SC", "Noto Sans SC", "Hiragino Sans GB", -apple-system, sans-serif;
    --font-mono: "JetBrains Mono", "Cascadia Mono", Consolas, monospace;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body {
    width: 100%; height: 100%; overflow: hidden;
    background: #0b0e14;
    font-family: var(--font-sans);
    color: #fff;
    user-select: none;
  }

  #viewport {
    position: fixed; inset: 0;
    display: flex; align-items: center; justify-content: center;
    background: #05070b;
  }

  /* Exact 1920x1080 virtual broadcast stage */
  #stage {
    position: relative;
    width: 1920px; height: 1080px;
    transform-origin: center center;
    overflow: hidden;
    background: #000000;
  }

  /* Background modes */
  #stage.bg-black { background: #000000; }
  #stage.bg-black .top-band, #stage.bg-black .bottom-band, #stage.bg-black .mid-window { background: #000000; }

  #stage.bg-green { background: #00ff00; }
  #stage.bg-green .top-band, #stage.bg-green .bottom-band, #stage.bg-green .mid-window { background: transparent; }

  #stage.bg-letterbox-green { background: #00ff00; }
  #stage.bg-letterbox-green .top-band, #stage.bg-letterbox-green .bottom-band { background: #000000; }
  #stage.bg-letterbox-green .mid-window { background: #00ff00; }

  /* Opaque dark cards on green screen modes to prevent ANY green tint bleed */
  #stage.bg-green .proof-card, #stage.bg-green .stems-box, #stage.bg-green .panel, #stage.bg-green .highway-wrap,
  #stage.bg-letterbox-green .proof-card, #stage.bg-letterbox-green .stems-box, #stage.bg-letterbox-green .panel, #stage.bg-letterbox-green .highway-wrap {
    background: #0b101c;
  }

  #stage.bg-preview { background: #080b14; }
  #stage.bg-preview .top-band, #stage.bg-preview .bottom-band { background: #000000; }
  #stage.bg-preview .mid-window {
    background: radial-gradient(circle at 65% 44%, rgba(56,189,248,0.12), rgba(8,11,20,0.96) 72%);
    border-top: 1px dashed rgba(255,255,255,0.15);
    border-bottom: 1px dashed rgba(255,255,255,0.15);
  }

  .halo {
    text-shadow:
      -2px -2px 0 rgba(0,0,0,0.94),
       2px -2px 0 rgba(0,0,0,0.94),
      -2px  2px 0 rgba(0,0,0,0.94),
       2px  2px 0 rgba(0,0,0,0.94),
       0    4px 16px rgba(0,0,0,0.88);
  }

  /* === 1. TOP SAFE BAND (0..236px) === */
  .top-band {
    position: absolute; top: 0; left: 0; width: 1920px; height: 236px;
    padding: 20px 60px 14px;
  }
  .top-row-meta {
    display: flex; justify-content: space-between; align-items: flex-start;
  }
  .sec-badge { display: flex; align-items: center; gap: 16px; }
  .sec-num {
    font-size: 46px; font-weight: 900; line-height: 1;
    font-variant-numeric: tabular-nums; color: var(--accent);
  }
  .sec-info { display: flex; flex-direction: column; gap: 5px; }
  .sec-pill {
    font-size: 13px; font-weight: 800; letter-spacing: 1px;
    padding: 3px 12px; border-radius: 999px;
    border: 1px solid rgba(255,255,255,0.28);
    background: rgba(12,16,28,0.86); width: fit-content;
  }
  .sec-name { font-size: 20px; font-weight: 700; color: rgba(255,255,255,0.92); }

  .proof-card {
    max-width: 500px;
    background: rgba(10, 14, 24, 0.90);
    border: 1px solid rgba(255,255,255,0.16);
    border-top: 3px solid var(--accent);
    border-radius: 10px;
    padding: 10px 16px;
  }
  .proof-label { font-size: 14px; font-weight: 800; color: var(--accent); margin-bottom: 4px; }
  .proof-body { font-size: 16px; color: rgba(255,255,255,0.93); line-height: 1.42; font-weight: 500; }

  .hero-wrap {
    position: absolute; left: 60px; right: 60px; bottom: 14px;
    text-align: center;
  }
  #heroText {
    font-size: 52px; font-weight: 900; letter-spacing: 1px; line-height: 1.2;
    color: #ffffff;
  }

  /* === 2. MIDDLE 2.35:1 CINEMA WINDOW (236..780px, height 544px) === */
  .mid-window {
    position: absolute; top: 236px; left: 0; width: 1920px; height: 544px;
  }
  .mv-watermark {
    position: absolute; inset: 0; display: none;
    align-items: center; justify-content: center; pointer-events: none;
    font-size: 20px; letter-spacing: 5px; font-weight: 700; color: rgba(255,255,255,0.12);
  }
  #stage.bg-preview .mv-watermark { display: flex; }

  /* Upper-Left: Preserved Beat-Sweeping Rhythm / Metronome Strip */
  .rhythm-box {
    position: absolute; top: 16px; left: 60px; width: 470px;
  }
  .rhythm-head { display: flex; align-items: center; gap: 12px; margin-bottom: 2px; }
  .rhythm-inst { font-size: 26px; font-weight: 900; color: #ffffff; }
  .rhythm-tag {
    font-size: 14px; font-weight: 700; padding: 2px 10px; border-radius: 6px;
    background: #0b101c; border: 1px solid rgba(255,255,255,0.22);
    color: var(--cyan);
  }
  #rhythmPattern {
    font-family: var(--font-mono);
    font-size: 32px; font-weight: 900; letter-spacing: 2px; line-height: 1.15;
    white-space: pre;
  }
  .rp-char { display: inline-block; transition: transform 0.05s linear; }
  .rp-char.lit { color: var(--accent); transform: scale(1.18); }
  .rp-char.div { color: rgba(255,255,255,0.45); }

  /* Mid/Lower-Left: 4-Lane Rhythm-Game Falling-Note Highway (音游滑块音轨) */
  .highway-wrap {
    position: absolute; top: 106px; left: 60px; width: 416px; height: 420px;
    background: rgba(8, 11, 20, 0.88);
    border: 1px solid rgba(255,255,255,0.2);
    border-radius: 14px;
    padding: 10px 12px 10px;
    display: flex; flex-direction: column; gap: 6px;
  }
  .highway-head {
    display: flex; justify-content: space-between; align-items: center;
    font-size: 13px; font-weight: 800; color: rgba(255,255,255,0.88);
  }
  .beat-dots {
    display: flex; gap: 6px; align-items: center;
  }
  .beat-dot {
    width: 10px; height: 10px; border-radius: 50%;
    background: rgba(255,255,255,0.18);
    transition: transform 0.05s ease, background 0.05s ease;
  }
  .beat-dot.now {
    background: var(--accent); transform: scale(1.35);
    box-shadow: 0 0 10px var(--accent);
  }
  #highwayCanvas {
    width: 390px; height: 374px; display: block; border-radius: 8px;
    background: rgba(4, 6, 12, 0.94);
  }

  /* Upper-Right: Always-visible Live Stem Activity Panel ("谁在响?") */
  .stems-box {
    position: absolute; top: 18px; right: 60px; width: 416px;
    background: rgba(8, 11, 20, 0.88);
    border: 1px solid rgba(255,255,255,0.18);
    border-radius: 12px;
    padding: 12px 16px;
  }
  .stems-header {
    display: flex; justify-content: space-between; align-items: center;
    margin-bottom: 8px; font-size: 14px; font-weight: 800; color: rgba(255,255,255,0.9);
  }
  .stems-count { font-family: var(--font-mono); color: var(--amber); font-size: 15px; }
  .stem-row {
    display: grid; grid-template-columns: 112px 1fr 58px; gap: 8px;
    align-items: center; margin-bottom: 7px;
  }
  .stem-row:last-child { margin-bottom: 0; }
  .stem-name { font-size: 14px; font-weight: 700; display: flex; align-items: center; gap: 6px; white-space: nowrap; }
  .stem-dot { width: 8px; height: 8px; border-radius: 50%; flex-shrink: 0; }
  .stem-track {
    height: 12px; border-radius: 999px; background: rgba(255,255,255,0.1); overflow: hidden;
  }
  .stem-fill { height: 100%; width: 0%; border-radius: 999px; transition: width 0.05s linear; }
  .stem-state {
    font-family: var(--font-mono); font-size: 12px; font-weight: 800; text-align: right;
    padding: 1px 6px; border-radius: 4px;
  }
  .stem-state.on { color: #ffffff; background: rgba(255,255,255,0.12); }
  .stem-state.mute { color: #fb7185; background: rgba(251,113,133,0.18); border: 1px solid rgba(251,113,133,0.45); }
  .stems-foot {
    margin-top: 8px; padding-top: 6px; border-top: 1px solid rgba(255,255,255,0.1);
    font-size: 12px; color: rgba(255,255,255,0.62); display: flex; justify-content: space-between;
  }

  /* Lower-Center of Middle Window: Beat-Highlighted Chord Strip */
  .chord-strip {
    position: absolute; bottom: 18px; left: 56%; transform: translateX(-50%);
    display: flex; gap: 36px; align-items: flex-end;
    padding: 4px 20px; white-space: nowrap;
  }
  .chord-item { text-align: center; transition: transform 0.1s ease; white-space: nowrap; }
  .chord-sym { font-size: 36px; font-weight: 900; color: rgba(255,255,255,0.82); line-height: 1.05; }
  .chord-deg { font-family: var(--font-sans); font-size: 15px; font-weight: 700; color: rgba(255,255,255,0.66); margin-top: 3px; }
  .chord-item.now .chord-sym { font-size: 46px; color: var(--accent); }
  .chord-item.now .chord-deg { color: #ffffff; }

  /* === 3. BOTTOM SAFE BAND (780..1080px, height 300px) === */
  .bottom-band {
    position: absolute; top: 780px; left: 0; width: 1920px; height: 300px;
    padding: 14px 60px 16px;
    display: flex; flex-direction: column; justify-content: space-between;
  }
  .telemetry-deck {
    display: grid; grid-template-columns: 1.65fr 1fr; gap: 22px; height: 136px;
  }
  .panel {
    background: rgba(10, 14, 24, 0.88);
    border: 1px solid rgba(255,255,255,0.16);
    border-radius: 12px;
    padding: 10px 16px;
    display: flex; flex-direction: column; justify-content: space-between;
  }
  .panel-head {
    display: flex; justify-content: space-between; align-items: center;
    font-size: 14px; font-weight: 800; color: rgba(255,255,255,0.88);
  }
  .mono-readout { font-family: var(--font-mono); font-size: 14px; font-weight: 800; font-variant-numeric: tabular-nums; }

  .loudness-body { display: flex; gap: 14px; align-items: center; height: 88px; }
  #loudnessCanvas { flex: 1; height: 82px; display: block; border-radius: 6px; background: rgba(255,255,255,0.03); }
  .vu-meter { width: 118px; display: flex; flex-direction: column; align-items: flex-end; gap: 6px; }
  #liveDbVal { font-family: var(--font-mono); font-size: 28px; font-weight: 900; line-height: 1; color: var(--amber); font-variant-numeric: tabular-nums; }
  .vu-bar-bg { width: 100%; height: 10px; border-radius: 999px; background: rgba(255,255,255,0.12); overflow: hidden; }
  #vuBarFill { height: 100%; width: 50%; border-radius: 999px; background: linear-gradient(90deg, #38bdf8, #f59e0b, #ff2a9d); }
  #deltaBadge { font-size: 12px; font-weight: 800; color: rgba(255,255,255,0.78); }

  .soundbox-rows { display: flex; flex-direction: column; gap: 12px; justify-content: center; flex: 1; }
  .sb-row-top { display: flex; justify-content: space-between; font-size: 13px; margin-bottom: 5px; color: rgba(255,255,255,0.84); font-weight: 700; }
  .width-rail {
    position: relative; width: 100%; height: 22px; border-radius: 999px;
    background: rgba(255,255,255,0.08); border: 1px solid rgba(255,255,255,0.12); overflow: hidden;
  }
  .width-center-tick { position: absolute; left: 50%; top: 0; bottom: 0; width: 2px; background: rgba(255,255,255,0.35); transform: translateX(-50%); }
  #widthCapsule {
    position: absolute; top: 3px; bottom: 3px; left: 50%; width: 14%; transform: translateX(-50%);
    border-radius: 999px; background: linear-gradient(90deg, #38bdf8, #ff2a9d, #38bdf8);
    box-shadow: 0 0 14px rgba(56,189,248,0.65); transition: width 0.06s linear;
  }
  .width-labels {
    position: absolute; inset: 0; display: flex; justify-content: space-between; align-items: center;
    padding: 0 10px; font-size: 11px; font-weight: 700; color: rgba(255,255,255,0.6); pointer-events: none;
  }

  .height-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; align-items: center; }
  .mini-bar-bg { width: 100%; height: 10px; border-radius: 999px; background: rgba(255,255,255,0.1); overflow: hidden; }
  #brightFill { height: 100%; width: 50%; border-radius: 999px; background: linear-gradient(90deg, #6366f1, #38bdf8, #fde047); }
  #vocalFill { height: 100%; width: 30%; border-radius: 999px; background: linear-gradient(90deg, #a78bfa, #ff2a9d); }

  .sub-line { text-align: center; min-height: 54px; display: flex; flex-direction: column; align-items: center; justify-content: center; gap: 2px; }
  #subText { font-size: 36px; font-weight: 700; color: #ffffff; letter-spacing: 1px; line-height: 1.2; }
  #subNote { font-size: 16px; font-weight: 500; color: rgba(255,255,255,0.68); letter-spacing: 0.5px; }

  .footer-wrap { display: flex; flex-direction: column; gap: 8px; }
  .seg-bar {
    position: relative; width: 100%; height: 7px; border-radius: 999px;
    background: rgba(255,255,255,0.14); display: flex; gap: 3px; cursor: pointer;
  }
  .seg-chunk { height: 100%; border-radius: 3px; transition: opacity 0.15s; }
  #playDot {
    position: absolute; top: -4px; left: 0%; width: 15px; height: 15px;
    border-radius: 50%; background: #ffffff; transform: translateX(-50%);
    box-shadow: 0 0 12px #ffffff; pointer-events: none;
  }
  .footer-meta {
    display: flex; justify-content: space-between; align-items: center;
    font-size: 16px; color: rgba(255,255,255,0.8); font-variant-numeric: tabular-nums;
  }

  /* === FLOATING CONTROL DOCK (Press H to completely hide) === */
  #controls {
    position: fixed; top: 12px; left: 50%; transform: translateX(-50%);
    z-index: 999; background: rgba(12, 16, 28, 0.94); backdrop-filter: blur(10px);
    border: 1px solid rgba(255,255,255,0.2); border-radius: 12px;
    padding: 8px 14px; display: flex; flex-wrap: wrap; align-items: center; gap: 10px;
    max-width: 96vw; box-shadow: 0 10px 30px rgba(0,0,0,0.6); font-size: 13px;
  }
  #controls.hidden { display: none; }
  .btn {
    background: rgba(255,255,255,0.1); color: #fff; border: 1px solid rgba(255,255,255,0.2);
    border-radius: 7px; padding: 5px 11px; cursor: pointer; font-size: 13px; font-weight: 700;
    font-family: var(--font-sans);
  }
  .btn:hover { background: rgba(255,255,255,0.2); }
  .btn.primary { background: #38bdf8; border-color: #38bdf8; color: #04101d; }
  select.ctrl-select {
    background: #131a2c; color: #fff; border: 1px solid rgba(255,255,255,0.24);
    border-radius: 7px; padding: 5px 8px; font-size: 13px; font-weight: 700;
  }
  #scrub { width: 210px; accent-color: #ff2a9d; cursor: pointer; }
  .ctrl-hint { color: rgba(255,255,255,0.58); font-size: 12px; }
  #audioStatus { color: #38bdf8; font-weight: 700; max-width: 185px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
</style>
</head>
<body>

<div id="controls">
  <button class="btn primary" id="btnPlay">▶ 播放 (Space)</button>
  <button class="btn" id="btnRestart">⏮ 0:00</button>
  <label class="btn" style="cursor:pointer;">
    🎵 加载本地音频
    <input type="file" id="audioFile" accept="audio/*" style="display:none;" />
  </label>
  <span id="audioStatus">无音频（纯计时模式）</span>
  <input type="range" id="scrub" min="0" max="1000" value="0" />
  <select class="ctrl-select" id="secJump" title="跳转到指定段落"></select>
  <select class="ctrl-select" id="bgMode" title="背景模式">
    <option value="black">纯黑底 (#000000)</option>
    <option value="green">全屏绿幕 (#00FF00)</option>
    <option value="letterbox-green">黑边 + 中间绿幕</option>
    <option value="preview">宽屏预览暗框</option>
  </select>
  <select class="ctrl-select" id="speedSel" title="倍速">
    <option value="1">1.0×</option>
    <option value="0.75">0.75×</option>
    <option value="1.25">1.25×</option>
  </select>
  <button class="btn" id="btnHide">隐藏控件 (H)</button>
  <button class="btn" id="btnFs">全屏 (F)</button>
  <span class="ctrl-hint">Space 启停 · ←/→ ±5s · H 藏栏</span>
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
            <div class="sec-pill" id="secTag">开场</div>
            <div class="sec-name halo" id="secName">Intro</div>
          </div>
        </div>
        <div class="proof-card" id="proofCard">
          <div class="proof-label" id="proofLabel">为什么这么好听？</div>
          <div class="proof-body" id="proofBody">准备就绪</div>
        </div>
      </div>
      <div class="hero-wrap">
        <div id="heroText" class="halo">准备播放</div>
      </div>
    </div>

    <!-- 2. MIDDLE 2.35:1 CINEMA WINDOW -->
    <div class="mid-window">
      <div class="mv-watermark">2.35:1 MV / 自选背景素材安全区</div>

      <!-- Upper-Left: Preserved Beat-Sweeping Rhythm / Metronome Strip -->
      <div class="rhythm-box" id="rhythmBox">
        <div class="rhythm-head">
          <span class="rhythm-inst halo" id="rhythmInst">节奏型</span>
          <span class="rhythm-tag" id="rhythmTag">节拍步进</span>
        </div>
        <div id="rhythmPattern" class="halo"></div>
      </div>

      <!-- Mid/Lower-Left: 4-Lane Rhythm-Game Falling-Note Highway -->
      <div class="highway-wrap">
        <div class="highway-head">
          <span>实时分轨音游滑块 · 听见每件乐器</span>
          <div class="beat-dots" id="beatDots">
            <span class="beat-dot"></span><span class="beat-dot"></span><span class="beat-dot"></span><span class="beat-dot"></span>
          </div>
        </div>
        <canvas id="highwayCanvas" width="390" height="374"></canvas>
      </div>

      <!-- Upper-Right: Always-Visible Live Stem Activity Panel -->
      <div class="stems-box">
        <div class="stems-header">
          <span>谁在响？四件套实时音量</span>
          <span class="stems-count" id="stemsCount">在响 0 件</span>
        </div>
        <div id="stemsList"></div>
        <div class="stems-foot">
          <span id="silentLineupNote">纯乐队编制</span>
          <span id="offbeatNote">律动特点：—</span>
        </div>
      </div>

      <!-- Lower-Center: Inline Beat-Highlighted Chord Strip -->
      <div class="chord-strip" id="chordStrip"></div>
    </div>

    <!-- 3. BOTTOM SAFE BAND -->
    <div class="bottom-band">
      <div class="telemetry-deck">
        <div class="panel">
          <div class="panel-head">
            <span>全曲音量起伏 · 哪里轻轻铺垫，哪里彻底炸开</span>
            <span class="mono-readout" id="tensionReadout" style="color:var(--cyan);">情绪热度：蓄力中</span>
          </div>
          <div class="loudness-body">
            <canvas id="loudnessCanvas" width="960" height="82"></canvas>
            <div class="vu-meter">
              <div id="liveDbVal">-12.0</div>
              <div style="font-size:11px; color:rgba(255,255,255,0.6); font-family:var(--font-mono);">实时音量 dB</div>
              <div class="vu-bar-bg"><div id="vuBarFill"></div></div>
              <div id="deltaBadge">平稳推进</div>
            </div>
          </div>
        </div>

        <div class="panel">
          <div class="panel-head">
            <span>听感空间感 · 声音有多宽、多亮？</span>
            <span class="mono-readout" id="widthStateTag" style="color:var(--accent);">铺满双耳</span>
          </div>
          <div class="soundbox-rows">
            <div>
              <div class="sb-row-top">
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
                <div class="sb-row-top">
                  <span>音色明暗</span>
                  <span class="mono-readout" id="brightVal">明亮透彻</span>
                </div>
                <div class="mini-bar-bg"><div id="brightFill"></div></div>
              </div>
              <div>
                <div class="sb-row-top">
                  <span>主唱音高</span>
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
  vocals: { label: "主唱 人声", short: "人声", color: "#ff2a9d", glow: "rgba(255,42,157,0.55)" },
  guitar: { label: "电吉他",   short: "吉他", color: "#f59e0b", glow: "rgba(245,158,11,0.55)" },
  bass:   { label: "电贝斯",   short: "贝斯", color: "#a78bfa", glow: "rgba(167,139,250,0.55)" },
  drums:  { label: "架子鼓",   short: "鼓组", color: "#38bdf8", glow: "rgba(56,189,248,0.55)" },
  piano:  { label: "钢琴",     short: "钢琴", color: "#fb7185", glow: "rgba(251,113,133,0.55)" },
  other:  { label: "其他声部", short: "其他", color: "#94a3b8", glow: "rgba(148,163,184,0.5)" },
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
const proofCardEl = document.getElementById("proofCard");
const heroTextEl = document.getElementById("heroText");
const rhythmInstEl = document.getElementById("rhythmInst");
const rhythmTagEl = document.getElementById("rhythmTag");
const rhythmPatternEl = document.getElementById("rhythmPattern");
const beatDotsDom = document.querySelectorAll("#beatDots .beat-dot");
const highwayCanvas = document.getElementById("highwayCanvas");
const hwCtx = highwayCanvas.getContext("2d");
const stemsListEl = document.getElementById("stemsList");
const stemsCountEl = document.getElementById("stemsCount");
const silentLineupNote = document.getElementById("silentLineupNote");
const offbeatNote = document.getElementById("offbeatNote");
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
const HW_LANES = DATA.envelopes.highwayLanes || ["vocals", "guitar", "bass", "drums"];
const HW_NOTES = DATA.envelopes.highwayNotes || {};

let hasAudio = false;
let isPlaying = false;
let currentTime = 0;
let lastPerf = 0;
let playbackRate = 1.0;
let lastHeroKey = "";
let lastChordGroupKey = "";

function fitStage() {
  const s = Math.min(window.innerWidth / 1920, window.innerHeight / 1080);
  stage.style.transform = `scale(${s})`;
}
window.addEventListener("resize", fitStage);
fitStage();

// Build Stems DOM once
const stemDom = {};
const displayOrder = ["vocals", "guitar", "bass", "drums", "piano", "other"].filter((s) =>
  DATA.envelopes.activeStems.includes(s)
);
for (const s of displayOrder) {
  const info = STEM_LABELS[s] || { label: s, short: s, color: "#38bdf8" };
  const row = document.createElement("div");
  row.className = "stem-row";
  row.innerHTML = `
    <div class="stem-name"><span class="stem-dot" style="background:${info.color}"></span>${info.label}</div>
    <div class="stem-track"><div class="stem-fill" style="background:${info.color}"></div></div>
    <div class="stem-state on">响着</div>
  `;
  stemsListEl.appendChild(row);
  stemDom[s] = {
    fill: row.querySelector(".stem-fill"),
    state: row.querySelector(".stem-state"),
    row,
  };
}
silentLineupNote.textContent = DATA.meta.silentStems?.length
  ? `全曲零${DATA.meta.silentStems.join("/")}`
  : "全编制活跃";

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

function roundRect(ctx, x, y, w, h, r) {
  const rad = Math.min(r, w / 2, h / 2);
  ctx.beginPath();
  ctx.moveTo(x + rad, y);
  ctx.arcTo(x + w, y, x + w, y + h, rad);
  ctx.arcTo(x + w, y + h, x, y + h, rad);
  ctx.arcTo(x, y + h, x, y, rad);
  ctx.arcTo(x, y, x + w, y, rad);
  ctx.closePath();
}

// === RHYTHM-GAME 4-LANE FALLING-NOTE HIGHWAY ===
function drawHighway(sec, accent) {
  const w = highwayCanvas.width;
  const h = highwayCanvas.height;
  hwCtx.clearRect(0, 0, w, h);

  const laneCount = Math.max(1, HW_LANES.length);
  const padX = 10;
  const laneGap = 8;
  const laneW = (w - padX * 2 - laneGap * (laneCount - 1)) / laneCount;
  const judgeY = h - 54;
  const lookAheadSec = 1.95; // Notes appear 1.95s ahead and fall smoothly onto judgeY
  const pxPerSec = (judgeY - 10) / lookAheadSec;

  const beatDur = 60 / BPM;

  // 1. Draw lane backgrounds
  for (let i = 0; i < laneCount; i++) {
    const lx = padX + i * (laneW + laneGap);
    const lane = HW_LANES[i];
    const sDb = DATA.envelopes.stemsDb[lane] ? sampleEnv(DATA.envelopes.stemsDb[lane], sec) : -75;
    const isSilent = sDb <= -48;
    hwCtx.fillStyle = isSilent ? "rgba(255,255,255,0.02)" : "rgba(255,255,255,0.055)";
    roundRect(hwCtx, lx, 6, laneW, judgeY - 6, 8);
    hwCtx.fill();
  }

  // 2. Draw scrolling horizontal beat & bar grid lines
  const minBeat = Math.floor((sec - 0.3 - BEAT_OFFSET) / beatDur);
  const maxBeat = Math.ceil((sec + lookAheadSec - BEAT_OFFSET) / beatDur);
  for (let b = minBeat; b <= maxBeat; b++) {
    const bt = BEAT_OFFSET + b * beatDur;
    const y = judgeY - (bt - sec) * pxPerSec;
    if (y < 6 || y > judgeY + 12) continue;
    const isBar = ((b % 4) + 4) % 4 === 0;
    hwCtx.strokeStyle = isBar ? "rgba(255,255,255,0.24)" : "rgba(255,255,255,0.07)";
    hwCtx.lineWidth = isBar ? 1.5 : 1;
    hwCtx.beginPath();
    hwCtx.moveTo(padX, y);
    hwCtx.lineTo(w - padX, y);
    hwCtx.stroke();
  }

  // 3. Draw falling note blocks & hold sliders per lane
  const laneHitState = new Array(laneCount).fill(0);
  for (let i = 0; i < laneCount; i++) {
    const lane = HW_LANES[i];
    const info = STEM_LABELS[lane] || { short: lane, color: "#38bdf8", glow: "rgba(56,189,248,0.5)" };
    const lx = padX + i * (laneW + laneGap);
    const notes = HW_NOTES[lane] || [];

    // Binary search first potentially visible note
    let lo = 0, hi = notes.length - 1, startIdx = notes.length;
    while (lo <= hi) {
      const mid = (lo + hi) >> 1;
      if (notes[mid][1] >= sec - 0.12) {
        startIdx = mid;
        hi = mid - 1;
      } else {
        lo = mid + 1;
      }
    }

    for (let k = startIdx; k < notes.length; k++) {
      const [nStart, nEnd, inten] = notes[k];
      if (nStart > sec + lookAheadSec + 0.1) break;

      const yBottom = judgeY - (nStart - sec) * pxPerSec;
      const yTop = judgeY - (nEnd - sec) * pxPerSec;
      const isHitting = sec >= nStart - 0.045 && sec <= nEnd + 0.045;
      if (isHitting) {
        laneHitState[i] = Math.max(laneHitState[i], inten);
      }

      const clampedTop = Math.max(6, yTop);
      const clampedBot = Math.min(judgeY + 4, yBottom);
      if (clampedBot <= clampedTop) continue;

      const dur = nEnd - nStart;
      const blockX = lx + 6;
      const blockW = laneW - 12;

      if (dur > 0.15) {
        // Hold Slider Body (音游长条滑块)
        hwCtx.save();
        hwCtx.fillStyle = info.color;
        hwCtx.globalAlpha = isHitting ? 0.58 : 0.34 + inten * 0.22;
        roundRect(hwCtx, blockX + 6, clampedTop, blockW - 12, clampedBot - clampedTop, 7);
        hwCtx.fill();

        // Bright Slider Center Rail
        hwCtx.fillStyle = "#ffffff";
        hwCtx.globalAlpha = isHitting ? 0.72 : 0.26;
        roundRect(hwCtx, blockX + blockW / 2 - 2, clampedTop + 4, 4, Math.max(2, clampedBot - clampedTop - 8), 2);
        hwCtx.fill();
        hwCtx.restore();
      }

      // Slider / Tap Head Cap (音游击打头块)
      if (yBottom >= 6 && yBottom <= judgeY + 10) {
        const capH = dur > 0.15 ? 14 : 16;
        const capY = Math.min(judgeY - capH / 2 + 2, yBottom - capH);
        hwCtx.save();
        if (isHitting) {
          hwCtx.shadowColor = info.color;
          hwCtx.shadowBlur = 14;
        }
        hwCtx.fillStyle = isHitting ? "#ffffff" : info.color;
        roundRect(hwCtx, blockX, Math.max(6, capY), blockW, capH, 5);
        hwCtx.fill();

        // Crisp inner highlight bar
        hwCtx.fillStyle = "rgba(255,255,255,0.65)";
        roundRect(hwCtx, blockX + 4, Math.max(8, capY + 3), blockW - 8, 3, 2);
        hwCtx.fill();
        hwCtx.restore();
      }
    }
  }

  // 4. Draw Glowing Judgement Line (判定线)
  hwCtx.save();
  hwCtx.strokeStyle = "#ffffff";
  hwCtx.shadowColor = accent;
  hwCtx.shadowBlur = 10;
  hwCtx.lineWidth = 2.5;
  hwCtx.beginPath();
  hwCtx.moveTo(padX - 2, judgeY);
  hwCtx.lineTo(w - padX + 2, judgeY);
  hwCtx.stroke();
  hwCtx.restore();

  // 5. Draw 4 Receptor Pads & Lane Labels below Judgement Line
  for (let i = 0; i < laneCount; i++) {
    const lane = HW_LANES[i];
    const info = STEM_LABELS[lane] || { short: lane, color: "#38bdf8" };
    const lx = padX + i * (laneW + laneGap);
    const hit = laneHitState[i];
    const sDb = DATA.envelopes.stemsDb[lane] ? sampleEnv(DATA.envelopes.stemsDb[lane], sec) : -75;
    const isSilent = sDb <= -48;

    // Receptor box
    hwCtx.save();
    if (hit > 0) {
      hwCtx.shadowColor = info.color;
      hwCtx.shadowBlur = 16;
      hwCtx.fillStyle = info.color;
      hwCtx.globalAlpha = 0.85;
    } else {
      hwCtx.fillStyle = isSilent ? "rgba(255,255,255,0.04)" : "rgba(255,255,255,0.11)";
      hwCtx.globalAlpha = 1;
    }
    roundRect(hwCtx, lx + 2, judgeY + 8, laneW - 4, 38, 8);
    hwCtx.fill();
    hwCtx.strokeStyle = hit > 0 ? "#ffffff" : (isSilent ? "rgba(255,255,255,0.12)" : info.color);
    hwCtx.lineWidth = hit > 0 ? 2 : 1.2;
    hwCtx.stroke();

    // Hit burst ring right on judgement line
    if (hit > 0) {
      hwCtx.strokeStyle = "#ffffff";
      hwCtx.globalAlpha = 0.9;
      hwCtx.lineWidth = 2.5;
      roundRect(hwCtx, lx + 4, judgeY - 7, laneW - 8, 14, 7);
      hwCtx.stroke();
    }

    // Label text
    hwCtx.globalAlpha = 1;
    hwCtx.fillStyle = hit > 0 ? "#040812" : (isSilent ? "rgba(255,255,255,0.38)" : "#ffffff");
    hwCtx.font = "800 15px 'Microsoft YaHei', 'PingFang SC', sans-serif";
    hwCtx.textAlign = "center";
    hwCtx.textBaseline = "middle";
    hwCtx.fillText(isSilent ? `${info.short} 空` : info.short, lx + laneW / 2, judgeY + 27);
    hwCtx.restore();
  }
}

function drawLoudnessCanvas(sec, accent) {
  const w = loudCanvas.width;
  const h = loudCanvas.height;
  loudCtx.clearRect(0, 0, w, h);

  const ov = DATA.envelopes.overviewDb;
  const n = ov.length;
  const barW = w / n;
  const progX = (sec / DUR) * w;

  loudCtx.strokeStyle = "rgba(255,255,255,0.09)";
  loudCtx.lineWidth = 1;
  for (const refDb of [-10, -25]) {
    const norm = Math.max(0, Math.min(1, (refDb + 42) / 36));
    const y = h - norm * (h - 10) - 4;
    loudCtx.beginPath();
    loudCtx.moveTo(0, y);
    loudCtx.lineTo(w, y);
    loudCtx.stroke();
  }

  for (let i = 0; i < n; i++) {
    const db = ov[i];
    const norm = Math.max(0.04, Math.min(1, (db + 42) / 36));
    const bh = norm * (h - 10);
    const x = i * barW;
    const isPast = x <= progX;
    loudCtx.fillStyle = isPast
      ? (db > -11.2 ? accent : "#38bdf8")
      : "rgba(255,255,255,0.22)";
    loudCtx.fillRect(x, h - bh - 3, Math.max(1.8, barW - 1.2), bh);
  }

  loudCtx.fillStyle = "#ffffff";
  loudCtx.fillRect(Math.max(0, progX - 1.5), 0, 3, h);
}

function renderFrame(sec) {
  sec = Math.max(0, Math.min(DUR, sec));
  const beatDur = 60 / BPM;
  const barDur = beatDur * 4;
  const relBeat = Math.max(0, (sec - BEAT_OFFSET) / beatDur);
  const barNum = Math.floor(relBeat / 4) + 1;
  const beatInBar = Math.floor(relBeat) % 4;

  // Beat Metronome Dots (4-beat pulse above highway)
  beatDotsDom.forEach((el, idx) => el.classList.toggle("now", idx === beatInBar));

  let secIdx = DATA.sections.findIndex((s) => sec >= s.startSec && sec < s.endSec);
  if (secIdx < 0) secIdx = DATA.sections.length - 1;
  const activeSec = DATA.sections[secIdx];
  const accent = safeAccentColor(activeSec?.accentColor || "#ff2a9d");
  document.documentElement.style.setProperty("--accent", accent);

  if (activeSec) {
    secNumEl.textContent = String(activeSec.index).padStart(2, "0");
    secTagEl.textContent = activeSec.tag || "段落";
    secTagEl.style.color = accent;
    secTagEl.style.borderColor = accent + "88";
    secNameEl.textContent = activeSec.name;
    proofCardEl.style.borderTopColor = accent;
    proofLabelEl.textContent = activeSec.proofLabel || "为什么这么好听？";
    proofLabelEl.style.color = accent;
    proofBodyEl.textContent = activeSec.proofBody || "";
    offbeatNote.textContent = activeSec.offbeatLabel || "";
  }

  const cue = DATA.cues.find((c) => sec >= c.startSec && sec < c.endSec);
  const heroText = cue ? cue.text : (activeSec ? activeSec.name : "");
  if (heroText !== lastHeroKey) {
    lastHeroKey = heroText;
    heroTextEl.textContent = heroText;
  }

  // Dedicated synced Chinese lyrics line (falls back cleanly to instrumental caption when no vocal)
  const lyric = (DATA.lyrics || []).find((l) => sec >= l.startSec && sec < l.endSec);
  if (lyric) {
    subTextEl.textContent = lyric.zh || lyric.text || "";
    subTextEl.style.opacity = "1";
    subNoteEl.textContent = lyric.jp || "";
  } else {
    subTextEl.textContent = activeSec?.instrumentalHint || "";
    subTextEl.style.opacity = activeSec?.instrumentalHint ? "0.62" : "0";
    subNoteEl.textContent = "";
  }

  // Preserved Rhythm / Metronome Strip
  const rp = DATA.rhythmPatterns.find((p) => sec >= p.startSec && sec < p.endSec) || DATA.rhythmPatterns[0];
  if (rp) {
    rhythmInstEl.textContent = rp.instrument;
    rhythmTagEl.textContent = rp.badge || "节奏型";
    const playable = rp.pattern.replace(/\|/g, "").length;
    const stepDur = (beatDur * 4) / (rp.stepsPerBar || 16);
    const activeStep = playable > 0 ? Math.floor(Math.max(0, sec - BEAT_OFFSET) / stepDur) % playable : -1;
    let cursor = -1;
    let html = "";
    for (const ch of rp.pattern) {
      if (ch === "|") html += `<span class="rp-char div">|</span>`;
      else {
        cursor += 1;
        html += `<span class="rp-char ${cursor === activeStep ? "lit" : ""}">${ch}</span>`;
      }
    }
    rhythmPatternEl.innerHTML = html;
  }

  // Draw Rhythm-Game Highway
  drawHighway(sec, accent);

  // Inline Chord Progression Strip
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

  // Live 10Hz Envelopes
  const curDb = sampleEnv(DATA.envelopes.mixDb, sec);
  const curSideMid = sampleEnv(DATA.envelopes.sideMidDb, sec);
  const curCent = sampleEnv(DATA.envelopes.centroidHz, sec);

  let activeCount = 0;
  for (const s of displayOrder) {
    const sDb = sampleEnv(DATA.envelopes.stemsDb[s], sec);
    const isOn = sDb > -48.0;
    if (isOn) activeCount += 1;
    const pct = isOn ? Math.max(8, Math.min(100, ((sDb + 50) / 40) * 100)) : 0;
    stemDom[s].fill.style.width = `${pct.toFixed(1)}%`;
    stemDom[s].state.textContent = isOn ? "响着" : "静音";
    stemDom[s].state.className = `stem-state ${isOn ? "on" : "mute"}`;
    stemDom[s].row.style.opacity = isOn ? "1" : "0.48";
  }
  stemsCountEl.textContent = `正在响 ${activeCount} / ${displayOrder.length} 件`;

  // Loudness Canvas & Accessible Mood Tag
  drawLoudnessCanvas(sec, accent);
  liveDbVal.textContent = curDb > -68 ? curDb.toFixed(1) : "-∞";
  vuBarFill.style.width = `${Math.max(2, Math.min(100, ((curDb + 44) / 36) * 100)).toFixed(1)}%`;
  if (curDb > -10.8) {
    deltaBadge.textContent = "火力全开";
    deltaBadge.style.color = accent;
  } else if (curDb < -22.0) {
    deltaBadge.textContent = "极轻放空";
    deltaBadge.style.color = "#38bdf8";
  } else {
    deltaBadge.textContent = "克制铺垫";
    deltaBadge.style.color = "rgba(255,255,255,0.8)";
  }

  const tz = activeSec?.tensionZ ?? 0;
  if (tz >= 0.45) {
    tensionReadout.textContent = "情绪热度：高潮爆发";
    tensionReadout.style.color = accent;
  } else if (tz <= -0.7) {
    tensionReadout.textContent = "情绪热度：彻底放空";
    tensionReadout.style.color = "#38bdf8";
  } else if (tz < -0.1) {
    tensionReadout.textContent = "情绪热度：压抑克制";
    tensionReadout.style.color = "#94a3b8";
  } else {
    tensionReadout.textContent = "情绪热度：加速推高";
    tensionReadout.style.color = "#f59e0b";
  }

  // Accessible Soundbox Width & Brightness
  const wNorm = Math.max(0.08, Math.min(0.96, (curSideMid + 24) / 16));
  widthCapsule.style.width = `${(wNorm * 100).toFixed(1)}%`;
  if (curSideMid <= -16.5) {
    widthStateTag.textContent = "收在正中间（紧绷）";
    widthStateTag.style.color = "#38bdf8";
    widthVal.textContent = "窄如单声道";
  } else if (curSideMid >= -11.0) {
    widthStateTag.textContent = "瞬间铺满双耳（辽阔）";
    widthStateTag.style.color = accent;
    widthVal.textContent = "立体声全开";
  } else {
    widthStateTag.textContent = "正在慢慢打开";
    widthStateTag.style.color = "#f59e0b";
    widthVal.textContent = "中等宽广";
  }

  const bPct = Math.max(4, Math.min(100, ((curCent - 600) / 2000) * 100));
  brightFill.style.width = `${bPct.toFixed(1)}%`;
  brightVal.textContent = curCent < 1350 ? "暗暖柔和" : curCent > 2050 ? "清亮通透" : "温暖适中";

  vocalVal.textContent = activeSec?.vocalLabel || "纯乐器演奏";
  vocalFill.style.width = `${activeSec?.vocalHeightPct ?? 0}%`;

  const pct = (sec / DUR) * 100;
  playDot.style.left = `${pct.toFixed(2)}%`;
  segEls.forEach((el, idx) => { el.style.opacity = idx === secIdx ? "1" : "0.38"; });
  scrub.value = String(Math.round((sec / DUR) * 1000));
  secJump.value = String(activeSec?.startSec ?? 0);

  footerLeft.innerHTML = `<strong style="color:#fff;">${DATA.meta.title}</strong> · ${DATA.meta.artist}${activeSec ? `  |  ${activeSec.name}` : ""}`;
  footerMid.textContent = `${DATA.meta.keySignature} · 速度 ${BPM} · 4/4拍 · 第 ${barNum} 小节`;
  footerRight.textContent = `${fmtClock(sec)} / ${fmtClock(DUR)}`;
}

function seekTo(sec) {
  currentTime = Math.max(0, Math.min(DUR, sec));
  if (hasAudio) audioEl.currentTime = currentTime;
  renderFrame(currentTime);
}

function togglePlay() {
  if (isPlaying) {
    isPlaying = false;
    if (hasAudio) audioEl.pause();
    btnPlay.textContent = "▶ 播放 (Space)";
  } else {
    isPlaying = true;
    lastPerf = performance.now();
    if (hasAudio) {
      audioEl.playbackRate = playbackRate;
      audioEl.currentTime = currentTime;
      audioEl.play().catch(() => {});
    }
    btnPlay.textContent = "⏸ 暂停 (Space)";
  }
}

function loop(now) {
  if (isPlaying) {
    if (hasAudio && !audioEl.paused) currentTime = audioEl.currentTime;
    else if (!hasAudio) currentTime += ((now - lastPerf) / 1000) * playbackRate;
    if (currentTime >= DUR) {
      currentTime = DUR;
      isPlaying = false;
      btnPlay.textContent = "▶ 重播 (Space)";
    }
    renderFrame(currentTime);
  }
  lastPerf = now;
  requestAnimationFrame(loop);
}

btnPlay.addEventListener("click", togglePlay);
btnRestart.addEventListener("click", () => seekTo(0));
btnHide.addEventListener("click", () => controls.classList.toggle("hidden"));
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
audioFile.addEventListener("change", (e) => {
  const file = e.target.files?.[0];
  if (!file) return;
  audioEl.src = URL.createObjectURL(file);
  hasAudio = true;
  audioStatus.textContent = `已同步: ${file.name}`;
  audioEl.currentTime = currentTime;
  if (isPlaying) {
    audioEl.playbackRate = playbackRate;
    audioEl.play().catch(() => {});
  }
});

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
if (params.get("t")) currentTime = Number(params.get("t")) || 0;

renderFrame(currentTime);
requestAnimationFrame(loop);
</script>
</body>
</html>
"""


def build_html_preview(song_dir: Path, cues_path: Path, out_html: Path) -> Path:
    """Combine 10Hz real stem envelopes + real note sliders + Style-A cues into a standalone 16:9 HTML preview."""
    cues_data = json.loads(cues_path.read_text(encoding="utf-8"))
    envelopes = extract_10hz_envelopes_and_notes(song_dir, hz=10)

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
