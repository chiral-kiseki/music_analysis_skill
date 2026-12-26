"""Self-contained 16:9 HTML5 synchronized Style-A + live telemetry preview generator.

Produces a single offline-ready `preview.html` (1920x1080 scaled to any viewport) driven by
high-resolution 10 Hz envelopes extracted from the actual separated WAV stems + Style-A cues:
- Dual playback: built-in local audio file sync (URL.createObjectURL, zero CORS) OR standalone timer
- 4 instant background modes: Pure Black (#000000), Full Green Screen (#00FF00),
  Letterbox Black Bars + Green Center, and Cinema Preview Guides
- Always-visible in-video components (never collapsed):
  1. Top Safe Band: Section badge + Style-A hero technical headline + proof badge
  2. Middle 2.35:1 Window: Top-left rhythm/groove strip, top-right live stem meters ('谁在响?'),
     bottom-center beat-highlighted chord strip (leaving center open for user footage)
  3. Bottom Safe Band: Full-song + real-time Loudness Envelope ('响度排版'),
     3D Soundbox Width expander & Spectral Brightness Height gauge, lyric/cue line, and footer bar
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import librosa
import numpy as np

from .audio_io import load_audio
from .metrics import compute_spectral_height, compute_stereo_metrics, rms_dbfs
from .schema import StemName

ALL_STEMS: tuple[StemName, ...] = ("vocals", "drums", "bass", "guitar", "piano", "other")


def extract_10hz_envelopes(song_dir: Path, hz: int = 10) -> dict[str, Any]:
    """Extract compact 10 Hz envelopes from stems/ for silky 60fps interpolated browser animation."""
    stems_dir = song_dir / "stems"
    mix_path = stems_dir / "mix_48k.wav"
    if not mix_path.is_file():
        raise FileNotFoundError(f"Expected {mix_path}. Run `separate` first.")

    sr = 22050
    mix_st, _ = load_audio(mix_path, target_sr=sr, stereo=True)
    mix_mono = 0.5 * (mix_st[0] + mix_st[1])
    duration_sec = round(len(mix_mono) / sr, 3)

    step = int(round(sr / hz))
    win = int(round(sr * 0.25))  # 250ms overlapping analysis window for smooth loudness/stereo
    n_frames = max(1, int(np.ceil(len(mix_mono) / step)))

    stem_monos: dict[str, np.ndarray] = {}
    active_stems: list[str] = []
    for s in ALL_STEMS:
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

    # Precompute fast frame-wise spectral centroid on mix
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
        ci = int(np.searchsorted(cent_times, t_sec))
        ci = min(max(0, ci), len(cent_frames) - 1)
        centroid_hz.append(round(float(cent_frames[ci]), 0))

        for s in active_stems:
            stems_db[s].append(round(rms_dbfs(stem_monos[s][i0:i1]), 1))

    # Downsampled 240-bin overview waveform for the full-song Loudness Timeline canvas
    overview_bins = 240
    overview_db: list[float] = []
    bin_sz = max(1, len(mix_db) / overview_bins)
    for b in range(overview_bins):
        b0 = int(b * bin_sz)
        b1 = max(b0 + 1, min(len(mix_db), int((b + 1) * bin_sz)))
        overview_db.append(round(float(np.max(mix_db[b0:b1])), 1))

    return {
        "hz": hz,
        "durationSec": duration_sec,
        "activeStems": active_stems,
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
<title>__TITLE__ — 16:9 风格 A 音画同步测试页</title>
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

  /* Viewport wrapper keeping exact 16:9 centered stage */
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
  #stage.bg-black .top-band, #stage.bg-black .bottom-band { background: #000000; }
  #stage.bg-black .mid-window { background: #000000; }

  #stage.bg-green { background: #00ff00; }
  #stage.bg-green .top-band, #stage.bg-green .bottom-band, #stage.bg-green .mid-window { background: transparent; }
  #stage.bg-green .proof-card, #stage.bg-green .stems-box, #stage.bg-green .panel,
  #stage.bg-letterbox-green .proof-card, #stage.bg-letterbox-green .stems-box, #stage.bg-letterbox-green .panel {
    background: #0b101c;
  }

  #stage.bg-letterbox-green { background: #00ff00; }
  #stage.bg-letterbox-green .top-band, #stage.bg-letterbox-green .bottom-band { background: #000000; }
  #stage.bg-letterbox-green .mid-window { background: #00ff00; }

  #stage.bg-preview { background: #080b14; }
  #stage.bg-preview .top-band, #stage.bg-preview .bottom-band { background: #000000; }
  #stage.bg-preview .mid-window {
    background: radial-gradient(circle at 72% 42%, rgba(56,189,248,0.13), rgba(8,11,20,0.96) 72%);
    border-top: 1px dashed rgba(255,255,255,0.15);
    border-bottom: 1px dashed rgba(255,255,255,0.15);
  }

  /* Crisp dark halo stroke for readability over ANY background (black, green, or bright MV) */
  .halo {
    text-shadow:
      -2px -2px 0 rgba(0,0,0,0.92),
       2px -2px 0 rgba(0,0,0,0.92),
      -2px  2px 0 rgba(0,0,0,0.92),
       2px  2px 0 rgba(0,0,0,0.92),
       0    4px 16px rgba(0,0,0,0.85);
  }

  /* === 1. TOP SAFE BAND (0..236px) === */
  .top-band {
    position: absolute; top: 0; left: 0; width: 1920px; height: 236px;
    padding: 20px 60px 14px;
  }
  .top-row-meta {
    display: flex; justify-content: space-between; align-items: flex-start;
  }
  .sec-badge {
    display: flex; align-items: center; gap: 16px;
  }
  .sec-num {
    font-size: 46px; font-weight: 900; line-height: 1;
    font-variant-numeric: tabular-nums;
    color: var(--accent);
  }
  .sec-info { display: flex; flex-direction: column; gap: 5px; }
  .sec-pill {
    font-size: 13px; font-weight: 800; letter-spacing: 1.4px;
    padding: 3px 11px; border-radius: 999px;
    border: 1px solid rgba(255,255,255,0.28);
    background: rgba(12,16,28,0.82);
    width: fit-content;
  }
  .sec-name { font-size: 20px; font-weight: 700; color: rgba(255,255,255,0.9); }

  .proof-card {
    max-width: 470px;
    background: rgba(10, 14, 24, 0.88);
    border: 1px solid rgba(255,255,255,0.16);
    border-top: 3px solid var(--accent);
    border-radius: 10px;
    padding: 10px 16px;
  }
  .proof-label { font-size: 13px; font-weight: 800; letter-spacing: 1px; color: var(--accent); margin-bottom: 4px; }
  .proof-body { font-size: 16px; color: rgba(255,255,255,0.92); line-height: 1.38; font-weight: 500; }

  .hero-wrap {
    position: absolute; left: 60px; right: 60px; bottom: 16px;
    text-align: center;
  }
  #heroText {
    font-size: 56px; font-weight: 900; letter-spacing: 1.4px; line-height: 1.18;
    color: #ffffff;
    transition: opacity 0.14s ease, transform 0.18s ease;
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

  /* Upper-Left: Rhythm & Instrument Groove Strip (BV1dsqEBBE8Z Style) */
  .rhythm-box {
    position: absolute; top: 24px; left: 60px;
    min-width: 440px; max-width: 720px;
  }
  .rhythm-head {
    display: flex; align-items: baseline; gap: 14px; margin-bottom: 4px;
  }
  .rhythm-inst { font-size: 32px; font-weight: 900; color: #ffffff; }
  .rhythm-tag {
    font-size: 16px; font-weight: 700; padding: 3px 10px; border-radius: 6px;
    background: rgba(8, 11, 20, 0.82); border: 1px solid rgba(255,255,255,0.2);
    color: var(--cyan);
  }
  #rhythmPattern {
    font-family: var(--font-mono);
    font-size: 40px; font-weight: 900; letter-spacing: 2px; line-height: 1.2;
    white-space: pre;
  }
  .rp-char { display: inline-block; transition: transform 0.05s linear; }
  .rp-char.lit { color: var(--accent); transform: scale(1.16); }
  .rp-char.div { color: rgba(255,255,255,0.45); }

  /* Upper-Right: Always-visible Live Stem Activity Panel ("谁在响?") */
  .stems-box {
    position: absolute; top: 22px; right: 60px; width: 416px;
    background: rgba(8, 11, 20, 0.88);
    border: 1px solid rgba(255,255,255,0.18);
    border-radius: 12px;
    padding: 12px 16px;
  }
  .stems-header {
    display: flex; justify-content: space-between; align-items: center;
    margin-bottom: 8px; font-size: 14px; font-weight: 800; color: rgba(255,255,255,0.88);
  }
  .stems-count {
    font-family: var(--font-mono); color: var(--amber); font-size: 15px;
  }
  .stem-row {
    display: grid; grid-template-columns: 112px 1fr 58px; gap: 8px;
    align-items: center; margin-bottom: 7px;
  }
  .stem-row:last-child { margin-bottom: 0; }
  .stem-name { font-size: 14px; font-weight: 700; display: flex; align-items: center; gap: 6px; white-space: nowrap; }
  .stem-dot { width: 8px; height: 8px; border-radius: 50%; flex-shrink: 0; }
  .stem-track {
    height: 12px; border-radius: 999px; background: rgba(255,255,255,0.1);
    overflow: hidden; position: relative;
  }
  .stem-fill {
    height: 100%; width: 0%; border-radius: 999px;
    transition: width 0.05s linear;
  }
  .stem-state {
    font-family: var(--font-mono); font-size: 12px; font-weight: 800; text-align: right;
    padding: 1px 6px; border-radius: 4px;
  }
  .stem-state.on { color: #ffffff; background: rgba(255,255,255,0.12); }
  .stem-state.mute { color: #fb7185; background: rgba(251,113,133,0.18); border: 1px solid rgba(251,113,133,0.45); }
  .stems-foot {
    margin-top: 8px; padding-top: 6px; border-top: 1px solid rgba(255,255,255,0.1);
    font-size: 12px; color: rgba(255,255,255,0.58); display: flex; justify-content: space-between;
  }

  /* Lower-Center of Middle Window: Beat-Highlighted Chord Strip (BV1dsqEBBE8Z Style) */
  .chord-strip {
    position: absolute; bottom: 18px; left: 50%; transform: translateX(-50%);
    display: flex; gap: 36px; align-items: flex-end;
    padding: 4px 20px; white-space: nowrap;
  }
  .chord-item { text-align: center; transition: transform 0.1s ease; white-space: nowrap; }
  .chord-sym { font-size: 36px; font-weight: 900; color: rgba(255,255,255,0.82); line-height: 1.05; }
  .chord-deg { font-family: var(--font-mono); font-size: 16px; font-weight: 700; color: rgba(255,255,255,0.62); margin-top: 3px; }
  .chord-item.now .chord-sym { font-size: 46px; color: var(--accent); }
  .chord-item.now .chord-deg { color: #ffffff; }

  /* === 3. BOTTOM SAFE BAND (780..1080px, height 300px) === */
  .bottom-band {
    position: absolute; top: 780px; left: 0; width: 1920px; height: 300px;
    padding: 14px 60px 16px;
    display: flex; flex-direction: column; justify-content: space-between;
  }

  /* Row 1: Loudness Envelope Deck (left) + 3D Soundbox Width/Height Gauge (right) */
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
    font-size: 14px; font-weight: 800; color: rgba(255,255,255,0.85);
  }
  .mono-readout {
    font-family: var(--font-mono); font-size: 15px; font-weight: 800;
    font-variant-numeric: tabular-nums;
  }

  /* Loudness Canvas + Live VU */
  .loudness-body {
    display: flex; gap: 14px; align-items: center; height: 88px;
  }
  #loudnessCanvas {
    flex: 1; height: 82px; display: block; border-radius: 6px;
    background: rgba(255,255,255,0.03);
  }
  .vu-meter {
    width: 112px; display: flex; flex-direction: column; align-items: flex-end; gap: 6px;
  }
  #liveDbVal {
    font-family: var(--font-mono); font-size: 28px; font-weight: 900; line-height: 1;
    color: var(--amber); font-variant-numeric: tabular-nums;
  }
  .vu-bar-bg {
    width: 100%; height: 10px; border-radius: 999px; background: rgba(255,255,255,0.12); overflow: hidden;
  }
  #vuBarFill {
    height: 100%; width: 50%; border-radius: 999px;
    background: linear-gradient(90deg, #38bdf8, #f59e0b, #ff2a9d);
  }
  #deltaBadge {
    font-size: 12px; font-weight: 800; color: rgba(255,255,255,0.75);
  }

  /* 3D Soundbox Width (Symmetric Center-Out Expander) & Height (Brightness) */
  .soundbox-rows {
    display: flex; flex-direction: column; gap: 12px; justify-content: center; flex: 1;
  }
  .sb-row-top {
    display: flex; justify-content: space-between; font-size: 13px; margin-bottom: 5px;
    color: rgba(255,255,255,0.8); font-weight: 700;
  }
  .width-rail {
    position: relative; width: 100%; height: 22px; border-radius: 999px;
    background: rgba(255,255,255,0.08);
    border: 1px solid rgba(255,255,255,0.12);
    overflow: hidden;
  }
  .width-center-tick {
    position: absolute; left: 50%; top: 0; bottom: 0; width: 2px;
    background: rgba(255,255,255,0.35); transform: translateX(-50%);
  }
  #widthCapsule {
    position: absolute; top: 3px; bottom: 3px; left: 50%; width: 14%;
    transform: translateX(-50%);
    border-radius: 999px;
    background: linear-gradient(90deg, #38bdf8, #ff2a9d, #38bdf8);
    box-shadow: 0 0 14px rgba(56,189,248,0.65);
    transition: width 0.06s linear;
  }
  .width-labels {
    position: absolute; inset: 0; display: flex; justify-content: space-between; align-items: center;
    padding: 0 10px; font-family: var(--font-mono); font-size: 11px; color: rgba(255,255,255,0.55);
    pointer-events: none;
  }

  .height-grid {
    display: grid; grid-template-columns: 1fr 1fr; gap: 14px; align-items: center;
  }
  .mini-bar-bg {
    width: 100%; height: 10px; border-radius: 999px; background: rgba(255,255,255,0.1); overflow: hidden;
  }
  #brightFill {
    height: 100%; width: 50%; border-radius: 999px;
    background: linear-gradient(90deg, #6366f1, #38bdf8, #fde047);
  }
  #vocalFill {
    height: 100%; width: 30%; border-radius: 999px;
    background: linear-gradient(90deg, #a78bfa, #ff2a9d);
  }

  /* Row 2: Subtitle / Note Safe Line */
  .sub-line {
    text-align: center; min-height: 50px;
    display: flex; align-items: center; justify-content: center;
  }
  #subText {
    font-size: 32px; font-weight: 600; color: rgba(255,255,255,0.95); letter-spacing: 0.8px;
  }

  /* Row 3: 12-Segment Progress Bar & Footer */
  .footer-wrap { display: flex; flex-direction: column; gap: 8px; }
  .seg-bar {
    position: relative; width: 100%; height: 7px; border-radius: 999px;
    background: rgba(255,255,255,0.14); display: flex; gap: 3px; overflow: visible;
    cursor: pointer;
  }
  .seg-chunk { height: 100%; border-radius: 3px; transition: opacity 0.15s; }
  #playDot {
    position: absolute; top: -4px; left: 0%; width: 15px; height: 15px;
    border-radius: 50%; background: #ffffff; transform: translateX(-50%);
    box-shadow: 0 0 12px #ffffff; pointer-events: none;
  }
  .footer-meta {
    display: flex; justify-content: space-between; align-items: center;
    font-size: 16px; color: rgba(255,255,255,0.78); font-variant-numeric: tabular-nums;
  }

  /* === FLOATING CONTROL DOCK (Press H to completely hide for clean recording / testing) === */
  #controls {
    position: fixed; top: 12px; left: 50%; transform: translateX(-50%);
    z-index: 999;
    background: rgba(12, 16, 28, 0.92);
    backdrop-filter: blur(10px);
    border: 1px solid rgba(255,255,255,0.2);
    border-radius: 12px;
    padding: 8px 14px;
    display: flex; flex-wrap: wrap; align-items: center; gap: 10px;
    max-width: 96vw;
    box-shadow: 0 10px 30px rgba(0,0,0,0.6);
    font-size: 13px;
  }
  #controls.hidden { display: none; }
  .btn {
    background: rgba(255,255,255,0.1); color: #fff; border: 1px solid rgba(255,255,255,0.2);
    border-radius: 7px; padding: 5px 11px; cursor: pointer; font-size: 13px; font-weight: 700;
    font-family: var(--font-sans);
  }
  .btn:hover { background: rgba(255,255,255,0.2); }
  .btn.active { background: #ff2a9d; border-color: #ff2a9d; color: #fff; }
  .btn.primary { background: #38bdf8; border-color: #38bdf8; color: #04101d; }
  select.ctrl-select {
    background: #131a2c; color: #fff; border: 1px solid rgba(255,255,255,0.24);
    border-radius: 7px; padding: 5px 8px; font-size: 13px; font-weight: 700;
  }
  #scrub { width: 220px; accent-color: #ff2a9d; cursor: pointer; }
  .ctrl-hint { color: rgba(255,255,255,0.58); font-size: 12px; }
  #audioStatus { color: #38bdf8; font-weight: 700; max-width: 190px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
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
            <div class="sec-pill" id="secTag">INTRO</div>
            <div class="sec-name halo" id="secName">Intro</div>
          </div>
        </div>
        <div class="proof-card" id="proofCard">
          <div class="proof-label" id="proofLabel">实测证据</div>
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

      <!-- Upper-Left: Rhythm / Groove Pattern Strip -->
      <div class="rhythm-box" id="rhythmBox">
        <div class="rhythm-head">
          <span class="rhythm-inst halo" id="rhythmInst">律动</span>
          <span class="rhythm-tag" id="rhythmTag">16分步进</span>
        </div>
        <div id="rhythmPattern" class="halo"></div>
      </div>

      <!-- Upper-Right: Always-Visible Live Stem Activity Panel -->
      <div class="stems-box">
        <div class="stems-header">
          <span>谁在响？实测分轨电平</span>
          <span class="stems-count" id="stemsCount">在响 0 件</span>
        </div>
        <div id="stemsList"></div>
        <div class="stems-foot">
          <span id="silentLineupNote">静默轨：—</span>
          <span id="offbeatNote">反拍占比：—</span>
        </div>
      </div>

      <!-- Lower-Center: Inline Beat-Highlighted Chord Strip -->
      <div class="chord-strip" id="chordStrip"></div>
    </div>

    <!-- 3. BOTTOM SAFE BAND -->
    <div class="bottom-band">
      <!-- Row 1: Loudness Envelope + 3D Soundbox Gauges -->
      <div class="telemetry-deck">
        <div class="panel">
          <div class="panel-head">
            <span>响度动态排版 · Loudness Envelope (dBFS)</span>
            <span class="mono-readout" id="tensionReadout" style="color:var(--cyan);">Farbood Z: +0.00</span>
          </div>
          <div class="loudness-body">
            <canvas id="loudnessCanvas" width="960" height="82"></canvas>
            <div class="vu-meter">
              <div id="liveDbVal">-12.0</div>
              <div style="font-size:11px; color:rgba(255,255,255,0.6); font-family:var(--font-mono);">dBFS RMS</div>
              <div class="vu-bar-bg"><div id="vuBarFill"></div></div>
              <div id="deltaBadge">动态平稳</div>
            </div>
          </div>
        </div>

        <div class="panel">
          <div class="panel-head">
            <span>三维声箱 · 3D Soundbox (Width / Height)</span>
            <span class="mono-readout" id="widthStateTag" style="color:var(--accent);">WIDE 全景</span>
          </div>
          <div class="soundbox-rows">
            <div>
              <div class="sb-row-top">
                <span>立体声宽 Side/Mid</span>
                <span class="mono-readout" id="widthVal">-10.0 dB · r=0.82</span>
              </div>
              <div class="width-rail">
                <div class="width-center-tick"></div>
                <div id="widthCapsule"></div>
                <div class="width-labels"><span>L WIDE</span><span>MONO</span><span>WIDE R</span></div>
              </div>
            </div>
            <div class="height-grid">
              <div>
                <div class="sb-row-top">
                  <span>频谱亮度 Height</span>
                  <span class="mono-readout" id="brightVal">2000 Hz</span>
                </div>
                <div class="mini-bar-bg"><div id="brightFill"></div></div>
              </div>
              <div>
                <div class="sb-row-top">
                  <span>人声音区 Register</span>
                  <span class="mono-readout" id="vocalVal">—</span>
                </div>
                <div class="mini-bar-bg"><div id="vocalFill"></div></div>
              </div>
            </div>
          </div>
        </div>
      </div>

      <!-- Row 2: Subtitle / Analytical Caption Safe Line -->
      <div class="sub-line">
        <div id="subText" class="halo">按 Space 播放，或点击左上角「加载本地音频」自动音画同步</div>
      </div>

      <!-- Row 3: Segmented Progress Bar + Footer Metadata -->
      <div class="footer-wrap">
        <div class="seg-bar" id="segBar">
          <div id="playDot"></div>
        </div>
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
  vocals: { label: "人声 Vocals", color: "#ff2a9d" },
  guitar: { label: "电吉他 Gtr", color: "#f59e0b" },
  bass:   { label: "贝斯 Bass",   color: "#a78bfa" },
  drums:  { label: "鼓组 Drums",  color: "#38bdf8" },
  piano:  { label: "钢琴 Piano",  color: "#fb7185" },
  other:  { label: "其他 Other",  color: "#94a3b8" },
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
const segBar = document.getElementById("segBar");
const playDot = document.getElementById("playDot");
const footerLeft = document.getElementById("footerLeft");
const footerMid = document.getElementById("footerMid");
const footerRight = document.getElementById("footerRight");

const DUR = DATA.envelopes.durationSec;
const HZ = DATA.envelopes.hz;
const BPM = DATA.meta.bpm;
const BEAT_OFFSET = DATA.meta.beatOffsetSec || 0;

let hasAudio = false;
let isPlaying = false;
let currentTime = 0;
let lastPerf = 0;
let playbackRate = 1.0;
let lastHeroKey = "";
let lastChordGroupKey = "";

// Fit exact 1920x1080 stage inside any browser window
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
  const info = STEM_LABELS[s] || { label: s, color: "#38bdf8" };
  const row = document.createElement("div");
  row.className = "stem-row";
  row.innerHTML = `
    <div class="stem-name"><span class="stem-dot" style="background:${info.color}"></span>${info.label}</div>
    <div class="stem-track"><div class="stem-fill" style="background:${info.color}"></div></div>
    <div class="stem-state on">ON</div>
  `;
  stemsListEl.appendChild(row);
  stemDom[s] = {
    fill: row.querySelector(".stem-fill"),
    state: row.querySelector(".stem-state"),
    row,
  };
}
silentLineupNote.textContent = DATA.meta.silentStems?.length
  ? `全程静默：${DATA.meta.silentStems.join(" / ")}`
  : "全轨活跃";

// Build Section Jump dropdown & 12-segment footer bar
const segEls = [];
DATA.sections.forEach((sec, idx) => {
  const opt = document.createElement("option");
  opt.value = sec.startSec;
  opt.textContent = `${String(sec.index).padStart(2, "0")} ${sec.name} (${fmtClock(sec.startSec)})`;
  secJump.appendChild(opt);

  const chunk = document.createElement("div");
  chunk.className = "seg-chunk";
  chunk.style.width = `${((sec.endSec - sec.startSec) / DUR) * 100}%`;
  chunk.style.background = sec.accentColor || "#38bdf8";
  chunk.style.opacity = "0.42";
  chunk.title = `${sec.name} (${fmtClock(sec.startSec)})`;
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

function drawLoudnessCanvas(sec, accent) {
  const w = loudCanvas.width;
  const h = loudCanvas.height;
  loudCtx.clearRect(0, 0, w, h);

  const ov = DATA.envelopes.overviewDb;
  const n = ov.length;
  const barW = w / n;
  const progX = (sec / DUR) * w;

  // Reference dB guide lines (-10dB, -25dB)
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

  // Draw all loudness columns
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

  // Playhead line
  loudCtx.fillStyle = "#ffffff";
  loudCtx.fillRect(Math.max(0, progX - 1.5), 0, 3, h);
}

function renderFrame(sec) {
  sec = Math.max(0, Math.min(DUR, sec));
  const beatDur = 60 / BPM;
  const barDur = beatDur * 4;
  const barNum = Math.max(1, Math.floor(Math.max(0, sec - BEAT_OFFSET) / barDur) + 1);

  // Active Section
  let secIdx = DATA.sections.findIndex((s) => sec >= s.startSec && sec < s.endSec);
  if (secIdx < 0) secIdx = DATA.sections.length - 1;
  const activeSec = DATA.sections[secIdx];
  const accent = safeAccentColor(activeSec?.accentColor || "#ff2a9d");
  document.documentElement.style.setProperty("--accent", accent);

  if (activeSec) {
    secNumEl.textContent = String(activeSec.index).padStart(2, "0");
    secTagEl.textContent = activeSec.tag || "SECTION";
    secTagEl.style.color = accent;
    secTagEl.style.borderColor = accent + "88";
    secNameEl.textContent = activeSec.name;
    proofCardEl.style.borderTopColor = accent;
    proofLabelEl.textContent = activeSec.proofLabel || "实测技术参数";
    proofLabelEl.style.color = accent;
    proofBodyEl.textContent = activeSec.proofBody || "";
    offbeatNote.textContent = activeSec.offbeatLabel || "反拍占比：—";
  }

  // Active Style-A Commentary Cue
  const cue = DATA.cues.find((c) => sec >= c.startSec && sec < c.endSec);
  const heroText = cue ? cue.text : (activeSec ? activeSec.name : "");
  if (heroText !== lastHeroKey) {
    lastHeroKey = heroText;
    heroTextEl.textContent = heroText;
  }
  if (cue && cue.subtext) {
    subTextEl.textContent = cue.subtext;
  } else if (activeSec && activeSec.caption) {
    subTextEl.textContent = activeSec.caption;
  }

  // Rhythm Pattern Strip
  const rp = DATA.rhythmPatterns.find((p) => sec >= p.startSec && sec < p.endSec) || DATA.rhythmPatterns[0];
  if (rp) {
    rhythmInstEl.textContent = rp.instrument;
    rhythmTagEl.textContent = rp.badge || "16分步进";
    const playable = rp.pattern.replace(/\|/g, "").length;
    const stepDur = (beatDur * 4) / (rp.stepsPerBar || 16);
    const activeStep = playable > 0 ? Math.floor(Math.max(0, sec - BEAT_OFFSET) / stepDur) % playable : -1;
    let cursor = -1;
    let html = "";
    for (const ch of rp.pattern) {
      if (ch === "|") {
        html += `<span class="rp-char div">|</span>`;
      } else {
        cursor += 1;
        html += `<span class="rp-char ${cursor === activeStep ? "lit" : ""}">${ch}</span>`;
      }
    }
    rhythmPatternEl.innerHTML = html;
  }

  // Inline Chord Progression Strip (show current chord group)
  const cg = DATA.chordGroups.find((g) => sec >= g.startSec && sec < g.endSec);
  if (cg) {
    const key = cg.id;
    if (key !== lastChordGroupKey) {
      lastChordGroupKey = key;
      chordStripEl.innerHTML = cg.items
        .map((it, idx) => `<div class="chord-item" data-idx="${idx}"><div class="chord-sym halo">${it.symbol}</div><div class="chord-deg halo">${it.degree || ""}</div></div>`)
        .join("");
    }
    const itemsDom = chordStripEl.querySelectorAll(".chord-item");
    cg.items.forEach((it, idx) => {
      const isNow = sec >= it.startSec && sec < it.endSec;
      if (itemsDom[idx]) itemsDom[idx].classList.toggle("now", isNow);
    });
  } else {
    if (lastChordGroupKey !== "") {
      lastChordGroupKey = "";
      chordStripEl.innerHTML = "";
    }
  }

  // Live 10Hz Interpolated Envelopes
  const curDb = sampleEnv(DATA.envelopes.mixDb, sec);
  const curSideMid = sampleEnv(DATA.envelopes.sideMidDb, sec);
  const curCorr = sampleEnv(DATA.envelopes.stereoCorr, sec);
  const curCent = sampleEnv(DATA.envelopes.centroidHz, sec);

  // Stems Live Bars ("谁在响?")
  let activeCount = 0;
  for (const s of displayOrder) {
    const sDb = sampleEnv(DATA.envelopes.stemsDb[s], sec);
    const isOn = sDb > -48.0;
    if (isOn) activeCount += 1;
    const pct = isOn ? Math.max(8, Math.min(100, ((sDb + 50) / 40) * 100)) : 0;
    stemDom[s].fill.style.width = `${pct.toFixed(1)}%`;
    stemDom[s].state.textContent = isOn ? `${sDb.toFixed(0)}dB` : "MUTE";
    stemDom[s].state.className = `stem-state ${isOn ? "on" : "mute"}`;
    stemDom[s].row.style.opacity = isOn ? "1" : "0.52";
  }
  stemsCountEl.textContent = `在响 ${activeCount} / ${displayOrder.length} 件`;

  // Loudness Canvas & VU
  drawLoudnessCanvas(sec, accent);
  liveDbVal.textContent = curDb > -68 ? curDb.toFixed(1) : "-∞";
  const vuPct = Math.max(2, Math.min(100, ((curDb + 44) / 36) * 100));
  vuBarFill.style.width = `${vuPct.toFixed(1)}%`;
  if (curDb > -10.6) {
    deltaBadge.textContent = "高能满编峰值";
    deltaBadge.style.color = accent;
  } else if (curDb < -22.0) {
    deltaBadge.textContent = "极简真空低谷";
    deltaBadge.style.color = "#38bdf8";
  } else {
    deltaBadge.textContent = "克制铺垫区间";
    deltaBadge.style.color = "rgba(255,255,255,0.75)";
  }

  // Farbood Tension Z from nearest section/bar
  const tz = activeSec?.tensionZ ?? 0;
  tensionReadout.textContent = `Farbood Tension Z: ${tz >= 0 ? "+" : ""}${tz.toFixed(2)}`;
  tensionReadout.style.color = tz >= 0.35 ? accent : tz <= -0.6 ? "#38bdf8" : "#f59e0b";

  // 3D Soundbox Width Expander (-24 dB mono sliver -> -7 dB full wide capsule)
  const wNorm = Math.max(0.08, Math.min(0.96, (curSideMid + 24) / 16));
  widthCapsule.style.width = `${(wNorm * 100).toFixed(1)}%`;
  widthVal.textContent = `${curSideMid.toFixed(1)} dB · r=${curCorr.toFixed(2)}`;
  if (curSideMid <= -16.5) {
    widthStateTag.textContent = "MONO 窄隧道";
    widthStateTag.style.color = "#38bdf8";
  } else if (curSideMid >= -11.0) {
    widthStateTag.textContent = "WIDE 全景展开";
    widthStateTag.style.color = accent;
  } else {
    widthStateTag.textContent = "MID 过渡声场";
    widthStateTag.style.color = "#f59e0b";
  }

  // Soundbox Height (Spectral Centroid) & Vocal Register
  brightVal.textContent = `${Math.round(curCent)} Hz`;
  const bPct = Math.max(4, Math.min(100, ((curCent - 600) / 2000) * 100));
  brightFill.style.width = `${bPct.toFixed(1)}%`;

  vocalVal.textContent = activeSec?.vocalLabel || "纯乐器";
  const vPct = activeSec?.vocalHeightPct ?? 0;
  vocalFill.style.width = `${vPct}%`;

  // Progress Bar & Footer
  const pct = (sec / DUR) * 100;
  playDot.style.left = `${pct.toFixed(2)}%`;
  segEls.forEach((el, idx) => { el.style.opacity = idx === secIdx ? "1" : "0.38"; });
  scrub.value = String(Math.round((sec / DUR) * 1000));
  secJump.value = String(activeSec?.startSec ?? 0);

  footerLeft.innerHTML = `<strong style="color:#fff;">${DATA.meta.title}</strong> · ${DATA.meta.artist}${activeSec ? `  |  ${activeSec.name}` : ""}`;
  footerMid.textContent = `${DATA.meta.keySignature} · ♩=${BPM} · 4/4 · 第 ${barNum} 小节`;
  footerRight.textContent = `${fmtClock(sec)} / ${fmtClock(DUR)}`;
}

function seekTo(sec) {
  currentTime = Math.max(0, Math.min(DUR, sec));
  if (hasAudio) {
    audioEl.currentTime = currentTime;
  }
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
    if (hasAudio && !audioEl.paused) {
      currentTime = audioEl.currentTime;
    } else if (!hasAudio) {
      const dt = (now - lastPerf) / 1000;
      currentTime += dt * playbackRate;
    }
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

// Event Listeners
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
  const url = URL.createObjectURL(file);
  audioEl.src = url;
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
  else if (e.key === "h" || e.key === "H") { controls.classList.toggle("hidden"); }
  else if (e.key === "f" || e.key === "F") { btnFs.click(); }
  else if (e.code === "ArrowRight") { seekTo(currentTime + 5); }
  else if (e.code === "ArrowLeft") { seekTo(currentTime - 5); }
});

// URL query parameters for deterministic verification (?t=57&bg=black&hud=0)
const params = new URLSearchParams(window.location.search);
if (params.get("bg")) {
  bgModeSel.value = params.get("bg");
  stage.className = `bg-${bgModeSel.value}`;
}
if (params.get("hud") === "0") {
  controls.classList.add("hidden");
}
if (params.get("t")) {
  currentTime = Number(params.get("t")) || 0;
}

renderFrame(currentTime);
requestAnimationFrame(loop);
</script>
</body>
</html>
"""


def build_html_preview(song_dir: Path, cues_path: Path, out_html: Path) -> Path:
    """Combine 10Hz real stem envelopes + Style-A cues JSON into a standalone 16:9 HTML preview."""
    cues_data = json.loads(cues_path.read_text(encoding="utf-8"))
    envelopes = extract_10hz_envelopes(song_dir, hz=10)

    payload = {
        "meta": cues_data["meta"],
        "sections": cues_data["sections"],
        "cues": cues_data["cues"],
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
