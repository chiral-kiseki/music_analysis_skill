"""Self-contained 16:9 HTML5 synchronized Style-A + Borderless Full-Width Multi-Track Timeline preview generator.

Visual design:
- 100% borderless modules across the entire 1920x1080 canvas (zero card outlines/borders)
- Full-width horizontal multi-track timeline:
  * Compact opaque left zone (~0..14%) -> smooth gradient (~14..38%) -> highly transparent mid-right (~38..100%)
  * Vocals: monophonic pYIN horizontal pitch bars
  * Guitar: polyphonic CQT horizontal multi-note pitch bars (captures riffs, solos, arpeggios & chord stacks!)
  * Bass: monophonic pYIN horizontal pitch bars with crisp attack ticks
  * Drums: 4-sublane horizontal percussion dashes (Hi-Hat / Tom / Snare / Kick)
- Preserved beat-sweeping rhythm metronome (`x-ox--x-`) + borderless live 4-stem bar + Loudness & Soundbox deck + synced Chinese lyrics
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import librosa
import numpy as np
from scipy.signal import butter, filtfilt

from .audio_io import load_audio
from .metrics import compute_stereo_metrics, rms_dbfs
from .schema import StemName

TRACK_ORDER: tuple[StemName, ...] = ("vocals", "guitar", "bass", "drums", "piano", "other")


def _bandpass(y: np.ndarray, sr: int, lo: float, hi: float) -> np.ndarray:
    nyq = 0.5 * sr
    b, a = butter(3, [max(1e-4, lo / nyq), min(0.999, hi / nyq)], btype="band")
    return filtfilt(b, a, y).astype(np.float32)


def _extract_pitch_bars(
    mono: np.ndarray,
    sr: int,
    fmin: float,
    fmax: float,
    db_gate: float = -40.0,
    min_dur: float = 0.08,
    split_onsets: bool = False,
) -> list[list[float]]:
    """Extract horizontal piano-roll bars [startSec, endSec, midi, intensity] using pYIN + RMS gating."""
    hop = 512
    f0, voiced, prob = librosa.pyin(mono, fmin=fmin, fmax=fmax, sr=sr, hop_length=hop)
    rms = librosa.feature.rms(y=mono, frame_length=1024, hop_length=hop)[0]
    times = librosa.frames_to_time(np.arange(len(f0)), sr=sr, hop_length=hop)
    dbs = 20.0 * np.log10(rms + 1e-12)
    peak_db = float(np.percentile(dbs, 98)) if len(dbs) else -10.0

    onset_times = np.array([])
    if split_onsets:
        oenv = librosa.onset.onset_strength(y=mono, sr=sr, hop_length=hop)
        omax = float(np.percentile(oenv, 99)) if len(oenv) else 1.0
        if omax > 1e-6:
            oframes = librosa.onset.onset_detect(
                onset_envelope=oenv / omax,
                sr=sr,
                hop_length=hop,
                delta=0.22,
                wait=max(3, int(round(0.14 * sr / hop))),
                units="frames",
            )
            onset_times = librosa.frames_to_time(oframes, sr=sr, hop_length=hop)

    bars: list[list[float]] = []
    cur_midi: int | None = None
    cur_start = 0.0
    cur_dbs: list[float] = []

    def flush(end_t: float) -> None:
        nonlocal cur_midi, cur_dbs
        if cur_midi is not None and (end_t - cur_start) >= min_dur:
            md = float(np.mean(cur_dbs)) if cur_dbs else db_gate
            inten = float(np.clip((md - db_gate) / max(6.0, peak_db - db_gate), 0.35, 1.0))
            bars.append([round(cur_start, 3), round(end_t, 3), int(cur_midi), round(inten, 2)])
        cur_midi = None
        cur_dbs = []

    for i in range(len(f0)):
        t = float(times[i])
        db = float(dbs[i]) if i < len(dbs) else -80.0
        if (not voiced[i]) or np.isnan(f0[i]) or f0[i] <= 0 or db < db_gate or prob[i] < 0.25:
            flush(t)
            continue
        m = int(round(float(librosa.hz_to_midi(float(f0[i])))))
        if cur_midi is None:
            cur_midi = m
            cur_start = t
            cur_dbs = [db]
        elif abs(m - cur_midi) >= 1:
            flush(t)
            cur_midi = m
            cur_start = t
            cur_dbs = [db]
        else:
            cur_dbs.append(db)
    if len(times):
        flush(float(times[-1]))

    merged: list[list[float]] = []
    for s0, s1, m, inten in bars:
        if merged and merged[-1][2] == m and (s0 - merged[-1][1]) < 0.07:
            merged[-1][1] = s1
            merged[-1][3] = round(max(merged[-1][3], inten), 2)
        else:
            merged.append([s0, s1, m, inten])

    if not split_onsets or len(onset_times) == 0:
        return merged

    out: list[list[float]] = []
    for s0, s1, m, inten in merged:
        inner = onset_times[(onset_times > s0 + 0.14) & (onset_times < s1 - 0.10)]
        cuts = [s0]
        for ot in inner:
            if float(ot) - cuts[-1] >= 0.14:
                cuts.append(float(ot))
        cuts.append(s1)
        for k in range(len(cuts) - 1):
            c0, c1 = cuts[k], cuts[k + 1]
            vis_end = max(c0 + 0.06, c1 - 0.025) if k < len(cuts) - 2 else c1
            out.append([round(c0, 3), round(vis_end, 3), m, inten])
    return out


def _extract_polyphonic_pitch_bars(
    mono: np.ndarray,
    sr: int,
    min_midi: int = 40,   # E2
    n_semitones: int = 44, # E2 .. B5
    max_voices: int = 3,
    db_gate: float = -42.0,
    min_dur: float = 0.07,
) -> list[list[float]]:
    """Extract crisp polyphonic piano-roll bars [startSec, endSec, midi, intensity] for electric guitar / piano.

    Uses Constant-Q Transform (CQT) with local-peak picking across semitones + onset segmentation so
    single-note riffs, arpeggios, solos, double-stops, and full chords all display true pitch structure.
    """
    hop = 512
    fmin = float(librosa.midi_to_hz(min_midi))
    C = np.abs(librosa.cqt(y=mono, sr=sr, hop_length=hop, fmin=fmin, n_bins=n_semitones, bins_per_octave=12))
    times = librosa.frames_to_time(np.arange(C.shape[1]), sr=sr, hop_length=hop)

    rms = librosa.feature.rms(y=mono, frame_length=1024, hop_length=hop)[0]
    dbs = 20.0 * np.log10(rms + 1e-12)
    global_peak = float(np.percentile(C, 99.6)) if C.size else 1.0
    if global_peak <= 1e-6:
        return []
    C_norm = np.clip(C / global_peak, 0.0, 1.0)

    # Detect guitar attack onsets to cleanly articulate repeated strums / funk chops
    oenv = librosa.onset.onset_strength(y=mono, sr=sr, hop_length=hop)
    omax = float(np.percentile(oenv, 99)) if len(oenv) else 1.0
    onset_frames: set[int] = set()
    if omax > 1e-6:
        oframes = librosa.onset.onset_detect(
            onset_envelope=oenv / omax,
            sr=sr,
            hop_length=hop,
            delta=0.20,
            wait=max(2, int(round(0.11 * sr / hop))),
            units="frames",
        )
        onset_frames = set(int(f) for f in oframes)

    # Per-frame local-peak polyphonic selection (up to max_voices prominent distinct semitones)
    active_map: dict[int, tuple[float, list[float]]] = {}
    notes: list[list[float]] = []

    def close_voice(midi_note: int, end_t: float) -> None:
        s0, vals = active_map.pop(midi_note)
        if end_t - s0 >= min_dur:
            inten = float(np.clip(np.mean(vals) * 1.15, 0.25, 1.0))
            notes.append([round(s0, 3), round(end_t, 3), int(midi_note), round(inten, 2)])

    for fi in range(C_norm.shape[1]):
        t = float(times[fi])
        db = float(dbs[fi]) if fi < len(dbs) else -80.0

        # If a sharp guitar strum/pick onset occurs, split ongoing notes cleanly
        if fi in onset_frames and active_map:
            for m_key in list(active_map.keys()):
                if t - active_map[m_key][0] >= 0.11:
                    close_voice(m_key, max(active_map[m_key][0] + 0.06, t - 0.02))

        col = C_norm[:, fi]
        frame_max = float(np.max(col))
        chosen: dict[int, float] = {}
        if db >= db_gate and frame_max >= 0.10:
            # Find semitone local maxima (avoid smeared adjacent bins)
            peaks: list[tuple[float, int]] = []
            for b in range(n_semitones):
                v = float(col[b])
                if v < max(0.11, frame_max * 0.44):
                    continue
                left_v = float(col[b - 1]) if b > 0 else 0.0
                right_v = float(col[b + 1]) if b + 1 < n_semitones else 0.0
                if v >= left_v and v >= right_v:
                    peaks.append((v, min_midi + b))
            peaks.sort(reverse=True)

            # Suppress pure octave/fifth overtones slightly if already crowded, keep up to max_voices
            for v, m in peaks:
                if len(chosen) >= max_voices:
                    break
                # Avoid clustering two notes only 1 semitone apart
                if any(abs(m - ex) <= 1 for ex in chosen):
                    continue
                chosen[m] = v

        # Close voices no longer active
        for m_key in list(active_map.keys()):
            if m_key not in chosen:
                close_voice(m_key, t)
        # Update or open voices
        for m_key, v in chosen.items():
            if m_key in active_map:
                active_map[m_key][1].append(v)
            else:
                active_map[m_key] = (t, [v])

    if len(times):
        end_all = float(times[-1])
        for m_key in list(active_map.keys()):
            close_voice(m_key, end_all)

    notes.sort(key=lambda x: (x[0], x[2]))
    return notes


def _extract_drum_sublanes(drums_mono: np.ndarray, sr: int) -> list[list[float]]:
    """Extract 4-sublane drum dash events [timeSec, laneIdx(0=hihat,1=tom,2=snare,3=kick), intensity]."""
    bands = [
        (0, 5000.0, min(14000.0, sr * 0.45), 0.22, 0.09),  # hi-hat / cymbals (top)
        (1, 135.0, 340.0, 0.30, 0.12),                    # tom
        (2, 340.0, 2600.0, 0.24, 0.11),                   # snare
        (3, 35.0, 135.0, 0.22, 0.11),                     # kick (bottom)
    ]
    hop = 256
    events: list[list[float]] = []
    for lane_idx, lo, hi, delta, min_gap in bands:
        filt = _bandpass(drums_mono, sr, lo, hi)
        if float(np.max(np.abs(filt))) < 1e-4:
            continue
        oenv = librosa.onset.onset_strength(y=filt, sr=sr, hop_length=hop)
        omax = float(np.percentile(oenv, 99.5)) if len(oenv) else 1.0
        if omax <= 1e-6:
            continue
        norm = np.clip(oenv / omax, 0.0, 1.0)
        frames = librosa.onset.onset_detect(
            onset_envelope=norm,
            sr=sr,
            hop_length=hop,
            delta=delta,
            wait=max(2, int(round(min_gap * sr / hop))),
            units="frames",
        )
        for f in frames:
            t = float(librosa.frames_to_time(f, sr=sr, hop_length=hop))
            val = float(norm[min(f, len(norm) - 1)])
            if val < 0.18:
                continue
            events.append([round(t, 3), lane_idx, round(val, 2)])
    events.sort(key=lambda x: x[0])
    return events


def extract_preview_payload(song_dir: Path, hz: int = 10) -> dict[str, Any]:
    """Extract 10Hz envelopes + full-width multi-track pitched note bars directly from stems/."""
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
    bin_sz = max(1, len(mix_db) / overview_bins)
    for b in range(overview_bins):
        b0 = int(b * bin_sz)
        b1 = max(b0 + 1, min(len(mix_db), int((b + 1) * bin_sz)))
        overview_db.append(round(float(np.max(mix_db[b0:b1])), 1))

    tracks_data: list[dict[str, Any]] = []

    if "vocals" in stem_monos:
        v_bars = _extract_pitch_bars(stem_monos["vocals"], sr, fmin=110.0, fmax=1050.0, db_gate=-38.0, min_dur=0.09, split_onsets=False)
        mids = [b[2] for b in v_bars] or [52, 74]
        tracks_data.append({
            "id": "vocals",
            "label": "主唱人声",
            "kind": "pitch",
            "color": "#ff5fa2",
            "minMidi": int(np.percentile(mids, 2)) - 2,
            "maxMidi": int(np.percentile(mids, 98)) + 2,
            "notes": v_bars,
        })

    if "guitar" in stem_monos:
        g_bars = _extract_polyphonic_pitch_bars(stem_monos["guitar"], sr, min_midi=40, n_semitones=44, max_voices=3, db_gate=-42.0, min_dur=0.07)
        gmids = [b[2] for b in g_bars] or [48, 76]
        tracks_data.append({
            "id": "guitar",
            "label": "电吉他",
            "kind": "pitch",
            "poly": True,
            "color": "#f5b041",
            "minMidi": int(np.percentile(gmids, 2)) - 2,
            "maxMidi": int(np.percentile(gmids, 98)) + 2,
            "notes": g_bars,
        })

    if "piano" in stem_monos:
        p_bars = _extract_polyphonic_pitch_bars(stem_monos["piano"], sr, min_midi=36, n_semitones=52, max_voices=4, db_gate=-44.0, min_dur=0.07)
        pmids = [b[2] for b in p_bars] or [48, 78]
        tracks_data.append({
            "id": "piano",
            "label": "钢琴 / 键盘",
            "kind": "pitch",
            "poly": True,
            "color": "#fb7185",
            "minMidi": int(np.percentile(pmids, 2)) - 2,
            "maxMidi": int(np.percentile(pmids, 98)) + 2,
            "notes": p_bars,
        })

    if "bass" in stem_monos:
        b_bars = _extract_pitch_bars(stem_monos["bass"], sr, fmin=35.0, fmax=260.0, db_gate=-41.0, min_dur=0.08, split_onsets=True)
        bmids = [b[2] for b in b_bars] or [33, 55]
        tracks_data.append({
            "id": "bass",
            "label": "电贝斯",
            "kind": "pitch",
            "color": "#c084fc",
            "minMidi": int(np.percentile(bmids, 2)) - 2,
            "maxMidi": int(np.percentile(bmids, 98)) + 2,
            "notes": b_bars,
        })

    if "drums" in stem_monos:
        tracks_data.append({
            "id": "drums",
            "label": "架子鼓",
            "kind": "drums",
            "color": "#e2e8f0",
            "laneColors": ["#7dd3fc", "#c4b5fd", "#f8fafc", "#fbbf24"],
            "subLabels": ["镲", "嗵", "军", "底"],
            "hits": _extract_drum_sublanes(stem_monos["drums"], sr),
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
    --accent: #ff2a9d;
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
    position: relative; width: 1920px; height: 1080px;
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
  .sec-num { font-size: 46px; font-weight: 900; line-height: 1; font-variant-numeric: tabular-nums; color: var(--accent); }
  .sec-info { display: flex; flex-direction: column; gap: 4px; }
  .sec-pill {
    font-size: 13px; font-weight: 800; letter-spacing: 1.2px;
    color: var(--accent); width: fit-content;
  }
  .sec-name { font-size: 20px; font-weight: 700; color: rgba(255,255,255,0.92); }

  /* Borderless right explanation block */
  .proof-card {
    max-width: 520px; background: transparent;
    padding: 4px 0 4px 16px;
    text-align: right;
  }
  .proof-label { font-size: 14px; font-weight: 800; color: var(--accent); margin-bottom: 4px; }
  .proof-body { font-size: 16px; color: rgba(255,255,255,0.90); line-height: 1.42; font-weight: 500; }

  .hero-wrap { position: absolute; left: 60px; right: 60px; bottom: 12px; text-align: center; }
  #heroText { font-size: 52px; font-weight: 900; letter-spacing: 1px; line-height: 1.18; color: #ffffff; }

  /* === 2. MIDDLE 2.35:1 CINEMA WINDOW (232..780px, height 548px) === */
  .mid-window {
    position: absolute; top: 232px; left: 0; width: 1920px; height: 548px;
  }

  /* Middle Top Row: Preserved Borderless Metronome (Left) + Borderless Live Stem Bar (Right) */
  .mid-top-row {
    position: absolute; top: 10px; left: 60px; right: 60px; height: 74px;
    display: flex; justify-content: space-between; align-items: center;
    z-index: 4;
  }
  .rhythm-box { display: flex; flex-direction: column; gap: 2px; }
  .rhythm-head { display: flex; align-items: center; gap: 10px; }
  .rhythm-inst { font-size: 22px; font-weight: 900; color: #ffffff; }
  .rhythm-tag { font-size: 14px; font-weight: 800; color: var(--cyan); }
  .beat-dots { display: flex; gap: 6px; margin-left: 6px; }
  .beat-dot { width: 9px; height: 9px; border-radius: 50%; background: rgba(255,255,255,0.22); transition: transform 0.05s ease; }
  .beat-dot.now { background: var(--accent); transform: scale(1.38); box-shadow: 0 0 10px var(--accent); }
  #rhythmPattern {
    font-family: var(--font-mono); font-size: 28px; font-weight: 900; letter-spacing: 2px; line-height: 1.1; white-space: pre;
  }
  .rp-char { display: inline-block; transition: transform 0.05s linear; }
  .rp-char.lit { color: var(--accent); transform: scale(1.18); }
  .rp-char.div { color: rgba(255,255,255,0.45); }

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

  /* === FULL-WIDTH BORDERLESS MULTI-TRACK TIMELINE ===
     Compact Left Opaque (0..14%) -> Smooth Gradient (14..38%) -> Highly Transparent Mid-Right (38..100%)! */
  .timeline-band {
    position: absolute;
    top: 90px; left: 0; width: 1920px; height: 378px;
    background: linear-gradient(
      90deg,
      rgba(9, 13, 22, 0.98) 0%,
      rgba(9, 13, 22, 0.96) 13%,
      rgba(9, 13, 22, 0.50) 26%,
      rgba(9, 13, 22, 0.16) 44%,
      rgba(9, 13, 22, 0.05) 68%,
      rgba(9, 13, 22, 0.00) 100%
    );
    overflow: hidden;
  }

  /* Canvas opacity gradient: opaque on left (0..18%) -> smooth ramp (18..48%) -> airy transparent right (48..100%) */
  #timelineCanvas {
    width: 1920px; height: 378px; display: block;
    -webkit-mask-image: linear-gradient(
      90deg,
      rgba(0,0,0,1.0) 0%,
      rgba(0,0,0,1.0) 16%,
      rgba(0,0,0,0.86) 28%,
      rgba(0,0,0,0.46) 48%,
      rgba(0,0,0,0.28) 76%,
      rgba(0,0,0,0.20) 100%
    );
    mask-image: linear-gradient(
      90deg,
      rgba(0,0,0,1.0) 0%,
      rgba(0,0,0,1.0) 16%,
      rgba(0,0,0,0.86) 28%,
      rgba(0,0,0,0.46) 48%,
      rgba(0,0,0,0.28) 76%,
      rgba(0,0,0,0.20) 100%
    );
  }

  /* Lower-Center of Middle Window: Beat-Highlighted Chord Strip */
  .chord-strip {
    position: absolute; bottom: 8px; left: 50%; transform: translateX(-50%);
    display: flex; gap: 38px; align-items: flex-end;
    padding: 2px 20px; white-space: nowrap; z-index: 4;
  }
  .chord-item { text-align: center; transition: transform 0.1s ease; white-space: nowrap; }
  .chord-sym { font-size: 32px; font-weight: 900; color: rgba(255,255,255,0.84); line-height: 1.05; }
  .chord-deg { font-size: 14px; font-weight: 700; color: rgba(255,255,255,0.70); margin-top: 2px; }
  .chord-item.now .chord-sym { font-size: 42px; color: var(--accent); }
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
  #loudnessCanvas { flex: 1; height: 80px; display: block; background: transparent; }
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
    position: fixed; top: 12px; left: 50%; transform: translateX(-50%);
    z-index: 999; background: rgba(12, 16, 28, 0.94); backdrop-filter: blur(10px);
    border-radius: 12px; padding: 8px 14px; display: flex; flex-wrap: wrap; align-items: center; gap: 10px;
    max-width: 96vw; box-shadow: 0 10px 30px rgba(0,0,0,0.6); font-size: 13px;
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
            <span class="rhythm-tag halo" id="rhythmTag">节拍步进</span>
            <div class="beat-dots" id="beatDots">
              <span class="beat-dot"></span><span class="beat-dot"></span><span class="beat-dot"></span><span class="beat-dot"></span>
            </div>
          </div>
          <div id="rhythmPattern" class="halo"></div>
        </div>

        <div class="stems-pillbar" id="stemsPillbar">
          <span class="stems-pill-title halo" id="stemsCount">在响 0/4</span>
        </div>
      </div>

      <!-- Borderless Full-Width Horizontal Multi-Track Timeline -->
      <div class="timeline-band">
        <canvas id="timelineCanvas" width="1920" height="378"></canvas>
      </div>

      <div class="chord-strip" id="chordStrip"></div>
    </div>

    <!-- 3. BOTTOM SAFE BAND -->
    <div class="bottom-band">
      <div class="telemetry-deck">
        <div class="panel">
          <div class="panel-head halo">
            <span>全曲音量起伏 · 哪里轻轻铺垫，哪里彻底炸开</span>
            <span class="mono-readout" id="tensionReadout" style="color:var(--cyan);">情绪热度：蓄力中</span>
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
            <span>听感空间感 · 声音有多宽、多亮？</span>
            <span class="mono-readout" id="widthStateTag" style="color:var(--accent);">铺满双耳</span>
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
const beatDotsDom = document.querySelectorAll("#beatDots .beat-dot");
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
  const s = Math.min(window.innerWidth / 1920, window.innerHeight / 1080);
  stage.style.transform = `scale(${s})`;
}
window.addEventListener("resize", fitStage);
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

// === FULL-WIDTH BORDERLESS MULTI-TRACK TIMELINE ===
function drawTimeline(sec, accent) {
  const W = tlCanvas.width;   // 1920
  const H = tlCanvas.height;  // 378
  tlCtx.clearRect(0, 0, W, H);

  const labelW = 176;
  const headerH = 34;
  const rightPad = 24;
  const plotW = W - labelW - rightPad;

  // Playhead shifted left into the bright zone (~27% of screen) so mid-right is airy & transparent
  const playheadX = labelW + plotW * 0.23;
  const beatDur = 60 / BPM;
  const barDur = beatDur * 4;
  const pxPerBar = plotW / 3.6;
  const pxPerSec = pxPerBar / barDur;
  const minSec = sec - (playheadX - labelW) / pxPerSec - 0.5;
  const maxSec = sec + (W - playheadX) / pxPerSec + 0.5;

  // 1. Measure Ruler ("小节") & Subtle Vertical Barlines
  tlCtx.fillStyle = "rgba(255,255,255,0.58)";
  tlCtx.font = "700 14px 'Microsoft YaHei', 'PingFang SC', sans-serif";
  tlCtx.textAlign = "right";
  tlCtx.textBaseline = "middle";
  tlCtx.fillText("小节", labelW - 24, headerH / 2 + 2);

  const firstBar = Math.max(1, Math.floor((minSec - BEAT_OFFSET) / barDur) + 1);
  const lastBar = Math.max(firstBar, Math.ceil((maxSec - BEAT_OFFSET) / barDur) + 1);

  for (let b = firstBar; b <= lastBar; b++) {
    const bt = BEAT_OFFSET + (b - 1) * barDur;
    const x = playheadX + (bt - sec) * pxPerSec;
    if (x < labelW || x > W - rightPad) continue;

    tlCtx.strokeStyle = "rgba(255,255,255,0.10)";
    tlCtx.lineWidth = 1;
    tlCtx.beginPath();
    tlCtx.moveTo(x, headerH);
    tlCtx.lineTo(x, H - 6);
    tlCtx.stroke();

    tlCtx.fillStyle = x <= playheadX ? "rgba(255,255,255,0.80)" : "rgba(255,255,255,0.44)";
    tlCtx.font = "700 14px 'JetBrains Mono', Consolas, monospace";
    tlCtx.textAlign = "left";
    tlCtx.fillText(String(b), x + 6, headerH / 2 + 2);
  }

  // 2. Track Rows
  const weights = TRACKS.map((tr) => (tr.kind === "drums" ? 1.15 : tr.poly ? 1.2 : 0.95));
  const totalW = weights.reduce((a, b) => a + b, 0) || 1;
  const availH = H - headerH - 10;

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
      tlCtx.lineTo(W - rightPad, bandTop);
      tlCtx.stroke();
    }

    const sDb = DATA.envelopes.stemsDb[tr.id] ? sampleEnv(DATA.envelopes.stemsDb[tr.id], sec) : -75;
    const isTrackSilent = sDb <= -48;

    // Left Track Label (sits cleanly inside compact opaque left zone)
    tlCtx.save();
    tlCtx.fillStyle = isTrackSilent ? "rgba(255,255,255,0.34)" : tr.color;
    tlCtx.font = "800 18px 'Microsoft YaHei', 'PingFang SC', sans-serif";
    tlCtx.textAlign = "right";
    tlCtx.textBaseline = "middle";
    tlCtx.fillText(tr.label, labelW - 24, bandMid);
    if (isTrackSilent) {
      tlCtx.fillStyle = "rgba(251,113,133,0.78)";
      tlCtx.font = "700 11px 'Microsoft YaHei', sans-serif";
      tlCtx.fillText("静音", labelW - 24, bandMid + 17);
    }
    tlCtx.restore();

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
        tlCtx.lineTo(W - rightPad, bandTop + bandH * f);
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
          tlCtx.globalAlpha = 0.45;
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
          tlCtx.globalAlpha = isPast ? (0.48 + inten * 0.46) : (0.22 + inten * 0.24);
          tlCtx.fillRect(x0, y - thickness / 2, barW, thickness);
          // Crisp attack vertical tick (matches reference Bass/Guitar articulation)
          tlCtx.fillRect(x0, y - thickness - 2, 1.5, thickness * 2 + 4);
          tlCtx.globalAlpha = 1;
        }
      }
    }

    // === 4-SUBLANE HORIZONTAL DRUM DASHES ===
    else if (tr.kind === "drums") {
      const subCount = 4;
      const laneColors = tr.laneColors || ["#7dd3fc", "#c4b5fd", "#f8fafc", "#fbbf24"];
      const subLabels = tr.subLabels || ["镲", "嗵", "军", "底"];
      const padV = 11;
      const subStep = (bandH - padV * 2) / (subCount - 1);

      for (let li = 0; li < subCount; li++) {
        const y = bandTop + padV + li * subStep;
        tlCtx.strokeStyle = "rgba(255,255,255,0.09)";
        tlCtx.lineWidth = 1;
        tlCtx.beginPath();
        tlCtx.moveTo(labelW, y);
        tlCtx.lineTo(W - rightPad, y);
        tlCtx.stroke();

        tlCtx.fillStyle = "rgba(255,255,255,0.42)";
        tlCtx.font = "700 11px 'Microsoft YaHei', sans-serif";
        tlCtx.textAlign = "left";
        tlCtx.textBaseline = "middle";
        tlCtx.fillText(subLabels[li], labelW + 6, y);
      }

      const hits = tr.hits || [];
      let lo = 0, hi = hits.length - 1, sIdx = hits.length;
      while (lo <= hi) {
        const mid = (lo + hi) >> 1;
        if (hits[mid][0] >= minSec) { sIdx = mid; hi = mid - 1; }
        else lo = mid + 1;
      }

      for (let k = sIdx; k < hits.length; k++) {
        const [ht, laneIdx, inten] = hits[k];
        if (ht > maxSec) break;
        const x = playheadX + (ht - sec) * pxPerSec;
        const y = bandTop + padV + laneIdx * subStep;
        const dashW = 10 + inten * 8;
        const isHitNow = Math.abs(ht - sec) < 0.045;
        const isPast = ht < sec;

        tlCtx.save();
        if (isHitNow) {
          tlCtx.fillStyle = "#ffffff";
          tlCtx.shadowColor = laneColors[laneIdx];
          tlCtx.shadowBlur = 12;
          tlCtx.fillRect(x - dashW / 2, y - 3.2, dashW + 4, 6.4);
        } else {
          tlCtx.fillStyle = laneColors[laneIdx];
          tlCtx.globalAlpha = isPast ? (0.55 + inten * 0.4) : (0.24 + inten * 0.22);
          tlCtx.fillRect(x - dashW / 2, y - 2.2, dashW, 4.4);
        }
        tlCtx.restore();
      }
    }

    tlCtx.restore();
  }

  // 3. Glowing Vertical White Playhead
  tlCtx.save();
  tlCtx.strokeStyle = "rgba(255,255,255,0.92)";
  tlCtx.shadowColor = accent;
  tlCtx.shadowBlur = 10;
  tlCtx.lineWidth = 2;
  tlCtx.beginPath();
  tlCtx.moveTo(playheadX, headerH - 4);
  tlCtx.lineTo(playheadX, H - 6);
  tlCtx.stroke();

  tlCtx.fillStyle = "#ffffff";
  tlCtx.beginPath();
  tlCtx.arc(playheadX, headerH - 4, 4, 0, Math.PI * 2);
  tlCtx.fill();
  tlCtx.restore();
}

function drawLoudnessCanvas(sec, accent) {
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
    loudCtx.fillStyle = x <= progX ? (db > -11.2 ? accent : "#38bdf8") : "rgba(255,255,255,0.28)";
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
  const beatInBar = Math.floor(relBeat) % 4;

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
    secNameEl.textContent = activeSec.name;
    proofLabelEl.textContent = activeSec.proofLabel || "为什么这么好听？";
    proofLabelEl.style.color = accent;
    proofBodyEl.textContent = activeSec.proofBody || "";
  }

  const cue = DATA.cues.find((c) => sec >= c.startSec && sec < c.endSec);
  const heroText = cue ? cue.text : (activeSec ? activeSec.name : "");
  if (heroText !== lastHeroKey) {
    lastHeroKey = heroText;
    heroTextEl.textContent = heroText;
  }

  const lyric = (DATA.lyrics || []).find((l) => sec >= l.startSec && sec < l.endSec);
  if (lyric) {
    subTextEl.textContent = lyric.zh || lyric.text || "";
    subTextEl.style.opacity = "1";
    subNoteEl.textContent = lyric.jp || "";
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

  drawTimeline(sec, accent);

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
  stemsCountEl.textContent = `在响 ${activeCount}/${displayOrder.length} 件`;

  const curDb = sampleEnv(DATA.envelopes.mixDb, sec);
  const curSideMid = sampleEnv(DATA.envelopes.sideMidDb, sec);
  const curCent = sampleEnv(DATA.envelopes.centroidHz, sec);

  drawLoudnessCanvas(sec, accent);
  liveDbVal.textContent = curDb > -68 ? curDb.toFixed(1) : "-∞";
  vuBarFill.style.width = `${Math.max(2, Math.min(100, ((curDb + 44) / 36) * 100)).toFixed(1)}%`;
  if (curDb > -10.8) { deltaBadge.textContent = "火力全开"; deltaBadge.style.color = accent; }
  else if (curDb < -22.0) { deltaBadge.textContent = "极轻放空"; deltaBadge.style.color = "#38bdf8"; }
  else { deltaBadge.textContent = "克制铺垫"; deltaBadge.style.color = "rgba(255,255,255,0.82)"; }

  const tz = activeSec?.tensionZ ?? 0;
  if (tz >= 0.45) { tensionReadout.textContent = "情绪热度：高潮爆发"; tensionReadout.style.color = accent; }
  else if (tz <= -0.7) { tensionReadout.textContent = "情绪热度：彻底放空"; tensionReadout.style.color = "#38bdf8"; }
  else if (tz < -0.1) { tensionReadout.textContent = "情绪热度：压抑克制"; tensionReadout.style.color = "#94a3b8"; }
  else { tensionReadout.textContent = "情绪热度：加速推高"; tensionReadout.style.color = "#f59e0b"; }

  const wNorm = Math.max(0.08, Math.min(0.96, (curSideMid + 24) / 16));
  widthCapsule.style.width = `${(wNorm * 100).toFixed(1)}%`;
  if (curSideMid <= -16.5) {
    widthStateTag.textContent = "收在正中间（紧绷）"; widthStateTag.style.color = "#38bdf8"; widthVal.textContent = "窄如单声道";
  } else if (curSideMid >= -11.0) {
    widthStateTag.textContent = "瞬间铺满双耳（辽阔）"; widthStateTag.style.color = accent; widthVal.textContent = "立体声全开";
  } else {
    widthStateTag.textContent = "正在慢慢打开"; widthStateTag.style.color = "#f59e0b"; widthVal.textContent = "中等宽广";
  }

  brightFill.style.width = `${Math.max(4, Math.min(100, ((curCent - 600) / 2000) * 100)).toFixed(1)}%`;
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
    """Combine real polyphonic/monophonic pitch bars, drum sublanes, 10Hz envelopes & cues into preview.html."""
    cues_data = json.loads(cues_path.read_text(encoding="utf-8"))
    envelopes = extract_preview_payload(song_dir, hz=10)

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
