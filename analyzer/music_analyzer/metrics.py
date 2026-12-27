"""Research-backed quantitative MIR & popular-musicology metrics module.

Computes verifiable audio/stem descriptors mapped to academic frameworks:
- Long-range verified BPM & beat grid stability (autocorrelation + IBI)
- McAdams Orchestration: 6-stem RMS levels, active lineup, silent dropout spans
- Allan Moore 3D Soundbox: Width (Side/Mid dB, L/R corr), Height (Spectral Centroid & band ratios)
- Longuet-Higgins & Lee / Witek Syncopation Index, Off-beat ratio, Temperley Anticipatory Syncopation
- Temperley / Narmour Vocal Pitch quartiles (p5/med/p97/max), register span, melodic leap rate
- Nobile / Chew Per-bar bass root, harmonic CQT chroma, out-of-key tonal tension ratio
- Farbood Multi-Parameter Composite Tension Curve (peaks & troughs)
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import librosa
import numpy as np
from pydantic import BaseModel, Field

from .audio_io import get_ffmpeg_exe, load_audio
from .schema import StemName

ALL_STEMS: tuple[StemName, ...] = ("vocals", "drums", "bass", "guitar", "piano", "other")
NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
MAJOR_SCALE_INTERVALS = {0, 2, 4, 5, 7, 9, 11}
MINOR_SCALE_INTERVALS = {0, 2, 3, 5, 7, 8, 10}
KEY_PROFILES_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
KEY_PROFILES_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])

# Longuet-Higgins & Lee (1984) metrical salience weights for 16th-note positions in 4/4
LHL_WEIGHTS_16 = np.array([0, -4, -3, -4, -2, -4, -3, -4, -1, -4, -3, -4, -2, -4, -3, -4], dtype=np.float32)


class StemSummary(BaseModel):
    rmsDbfs: float
    peak: float
    active: bool
    silentSpansSec: list[tuple[float, float]] = Field(default_factory=list)


class SectionWindowMetrics(BaseModel):
    label: str
    startSec: float
    endSec: float
    mixRmsDbfs: float
    activeStemCount: int
    activeStems: list[StemName]
    # Allan Moore 3D Soundbox
    spectralCentroidHz: float
    subBassRatio: float  # 20-120 Hz energy share
    midRatio: float      # 120-2500 Hz energy share
    highAirRatio: float  # 5000-16000 Hz energy share
    stereoSideMidDb: float  # higher = wider stereo image
    stereoCorrelation: float  # 1.0 = mono, 0 = wide decorrelated
    # Groove / Witek / Temperley
    drumOnsetRatePerSec: float
    syncopationIndex: float  # average LHL/Witek syncopation score per bar
    offbeatEnergyRatio: float  # share of onset energy off quarter-note downbeats
    anticipatoryRate: float  # share of bar-end anticipatory steps (step 14/15)
    # Melody / Narmour / Temperley
    vocalP5: str | None = None
    vocalMedian: str | None = None
    vocalMedianMidi: int | None = None
    vocalP97: str | None = None
    vocalMax: str | None = None
    vocalSpanSemitones: int | None = None
    vocalLeapRate: float | None = None  # % of pitch transitions >= 3 semitones
    # Chew / Nobile Tonal Tension
    outOfKeyRatio: float
    # Farbood Composite Tension (z-score)
    farboodTensionZ: float = 0.0


class BarMetrics(BaseModel):
    bar: int
    startSec: float
    endSec: float
    mixRmsDbfs: float
    activeStemCount: int
    stemDbfs: dict[StemName, float]
    bassRoot: str | None = None
    topChordPcs: list[str] = Field(default_factory=list)
    outOfKeyRatio: float
    spectralCentroidHz: float
    stereoSideMidDb: float
    drumSyncopation: float
    onsetDensity: float
    vocalMedianMidi: int | None = None
    farboodTensionZ: float = 0.0


class SongMetricsReport(BaseModel):
    slug: str
    durationSec: float
    bpmBeatTrack: float | None
    bpmRefined: float | None
    bpmUsed: float
    bpmCandidates: list[float] = Field(default_factory=list)
    drumOnsetsSec: list[float] = Field(default_factory=list)
    beatOffsetSec: float
    keySignature: str
    keyCorrelation: float
    trueLineup: list[StemName]
    silentStems: list[StemName]
    dynamicRangeDb: float  # p95 - p10 bar RMS dB
    stemSummaries: dict[str, StemSummary]
    topTensionPeaks: list[dict[str, Any]]
    topTensionTroughs: list[dict[str, Any]]
    windowMetrics: list[SectionWindowMetrics]
    barMetrics: list[BarMetrics]


def midi_to_name(midi_num: int) -> str:
    return f"{NOTE_NAMES[midi_num % 12]}{(midi_num // 12) - 1}"


def rms_dbfs(x: np.ndarray) -> float:
    val = float(np.sqrt(np.mean(x * x)) + 1e-12)
    return round(20.0 * float(np.log10(val)), 2)


def validate_grid(bpm: float | None, offset: float | None = None, duration: float = float("inf")) -> None:
    if bpm is not None and (not np.isfinite(bpm) or bpm <= 0):
        raise ValueError("BPM must be positive and finite.")
    if offset is not None and not 0 <= offset < duration:
        raise ValueError("Beat offset must be within the audio duration.")


def refine_bpm_long_range(
    drums_or_mix_mono: np.ndarray, sr: int, bpm_override: float | None = None,
) -> tuple[float | None, float | None, float]:
    """Estimate tempo using 4/8-beat lags. The phase estimate is not a verified downbeat."""
    validate_grid(bpm_override, None, len(drums_or_mix_mono) / sr)
    onset_env = librosa.onset.onset_strength(y=drums_or_mix_mono, sr=sr, hop_length=256)
    tempo_bt, beat_frames = librosa.beat.beat_track(onset_envelope=onset_env, sr=sr, hop_length=256)
    bpm_bt = float(np.atleast_1d(tempo_bt)[0])
    if not np.isfinite(bpm_bt) or bpm_bt <= 0 or len(beat_frames) < 2:
        if bpm_override is not None:
            return None, None, 0.0
        raise ValueError("No reliable beat detected. Confirm BPM and supply --bpm and --beat-offset.")

    # Autocorrelate across middle active portion to avoid intro claps/outro fade
    n = len(onset_env)
    s0, s1 = int(n * 0.03), int(n * 0.85)
    seg = onset_env[s0:s1] if (s1 - s0) > 200 else onset_env
    fps = sr / 256.0
    max_lag = min(len(seg) - 1, int(round(12.0 * fps)))
    ac = librosa.autocorrelate(seg, max_size=max_lag)
    if ac[0] > 0:
        ac = ac / ac[0]

    # Score 4/8-beat lags near the detected tempo, without forcing a half/double-time decision.
    lo = max(55.0, bpm_bt - 5.0)
    hi = min(210.0, bpm_bt + 5.0)
    best_bpm = bpm_bt
    best_score = -1e9
    candidates = np.linspace(lo, hi, int(round((hi - lo) * 10)) + 1) if hi >= lo else ()
    for cand in candidates:
        lag4 = int(round(4.0 * 60.0 / cand * fps))
        lag8 = int(round(8.0 * 60.0 / cand * fps))
        score = 0.0
        if 0 < lag4 < len(ac):
            score += float(ac[lag4])
        if 0 < lag8 < len(ac):
            score += 1.2 * float(ac[lag8])
        if score > best_score:
            best_score = score
            best_bpm = float(cand)

    beat_times = librosa.frames_to_time(beat_frames, sr=sr, hop_length=256)
    beat_dur = 60.0 / (bpm_override or best_bpm)
    offset = float(beat_times[0] % beat_dur) if len(beat_times) > 0 else 0.0
    return round(bpm_bt, 2), round(best_bpm, 2), round(offset, 4)


def estimate_key_with_confidence(harm_mono: np.ndarray, sr: int) -> tuple[str, float, set[int]]:
    chroma = librosa.feature.chroma_cqt(y=harm_mono, sr=sr)
    mean_c = chroma.mean(axis=1)
    if np.allclose(mean_c, 0):
        return "C major", 0.0, MAJOR_SCALE_INTERVALS

    best_score = -1e9
    best_key = "C major"
    best_pcs = MAJOR_SCALE_INTERVALS
    for root in range(12):
        maj_corr = float(np.corrcoef(mean_c, np.roll(KEY_PROFILES_MAJOR, root))[0, 1])
        min_corr = float(np.corrcoef(mean_c, np.roll(KEY_PROFILES_MINOR, root))[0, 1])
        if maj_corr > best_score:
            best_score = maj_corr
            best_key = f"{NOTE_NAMES[root]} major"
            best_pcs = {(root + iv) % 12 for iv in MAJOR_SCALE_INTERVALS}
        if min_corr > best_score:
            best_score = min_corr
            best_key = f"{NOTE_NAMES[root]} minor"
            best_pcs = {(root + iv) % 12 for iv in MINOR_SCALE_INTERVALS}
    return best_key, round(best_score, 4), best_pcs


def find_silent_spans(mono: np.ndarray, sr: int, threshold_db: float = -55.0, min_span_sec: float = 4.0) -> list[tuple[float, float]]:
    """Detect contiguous silent stretches >= min_span_sec (e.g. Verse bass dropouts, Bridge drum silence)."""
    step_sec = 0.5
    step_samples = int(step_sec * sr)
    n_steps = len(mono) // step_samples
    spans: list[tuple[float, float]] = []
    in_silence = False
    start_s = 0.0
    for i in range(n_steps):
        seg = mono[i * step_samples : (i + 1) * step_samples]
        db = rms_dbfs(seg)
        t = i * step_sec
        if db < threshold_db:
            if not in_silence:
                in_silence = True
                start_s = t
        else:
            if in_silence:
                if t - start_s >= min_span_sec:
                    spans.append((round(start_s, 1), round(t, 1)))
                in_silence = False
    if in_silence:
        end_s = n_steps * step_sec
        if end_s - start_s >= min_span_sec:
            spans.append((round(start_s, 1), round(end_s, 1)))
    return spans


def compute_stereo_metrics(stereo_seg: np.ndarray) -> tuple[float, float]:
    """Compute Allan Moore Soundbox Width: Side-to-Mid dB ratio & L/R correlation."""
    if stereo_seg.shape[0] < 2 or stereo_seg.shape[1] < 64:
        return -60.0, 1.0
    left, right = stereo_seg[0], stereo_seg[1]
    mid = 0.5 * (left + right)
    side = 0.5 * (left - right)
    rms_m = float(np.sqrt(np.mean(mid * mid)) + 1e-12)
    rms_s = float(np.sqrt(np.mean(side * side)) + 1e-12)
    side_mid_db = round(20.0 * float(np.log10(rms_s / rms_m)), 2)
    denom = float(np.std(left) * np.std(right))
    corr = float(np.corrcoef(left, right)[0, 1]) if denom > 1e-10 else 1.0
    if np.isnan(corr):
        corr = 1.0
    return side_mid_db, round(corr, 3)


def compute_spectral_height(mono_seg: np.ndarray, sr: int) -> tuple[float, float, float, float]:
    """Compute Allan Moore Soundbox Height: spectral centroid (Hz) + Sub/Mid/Air band shares."""
    if len(mono_seg) < 512 or float(np.max(np.abs(mono_seg))) < 1e-5:
        return 0.0, 0.0, 0.0, 0.0
    S = np.abs(librosa.stft(mono_seg, n_fft=2048, hop_length=512)) ** 2
    freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)
    total = float(np.sum(S)) + 1e-12
    sub = float(np.sum(S[(freqs >= 20) & (freqs < 120)])) / total
    mid = float(np.sum(S[(freqs >= 120) & (freqs < 2500)])) / total
    air = float(np.sum(S[(freqs >= 5000) & (freqs <= min(16000, sr * 0.49))])) / total
    cent = librosa.feature.spectral_centroid(S=np.sqrt(S), sr=sr)
    cent_hz = float(np.mean(cent))
    return round(cent_hz, 1), round(sub, 3), round(mid, 3), round(air, 3)


def compute_lhl_syncopation_bar(step_energies: np.ndarray) -> tuple[float, float, float]:
    """Compute Longuet-Higgins & Lee / Witek syncopation score for a 16-step bar vector.

    A syncopation occurs when a note/onset hits a metrically weak step and the immediately
    following stronger metrical step is silent (rest/sustain), weighted by salience difference.
    """
    if len(step_energies) != 16 or float(np.max(step_energies)) < 1e-6:
        return 0.0, 0.0, 0.0
    norm = step_energies / (float(np.max(step_energies)) + 1e-9)
    active = norm > 0.28

    sync_score = 0.0
    for i in range(16):
        if not active[i]:
            continue
        nxt = (i + 1) % 16
        # Check if next step is metrically stronger AND silent
        if (not active[nxt]) and (LHL_WEIGHTS_16[nxt] > LHL_WEIGHTS_16[i]):
            sync_score += float(LHL_WEIGHTS_16[nxt] - LHL_WEIGHTS_16[i]) * float(norm[i])

    downbeats = float(np.sum(norm[[0, 4, 8, 12]]))
    total = float(np.sum(norm)) + 1e-9
    offbeat_ratio = max(0.0, min(1.0, 1.0 - downbeats / total))
    anticipatory = float(np.sum(norm[[14, 15]])) / total
    return round(sync_score, 3), round(offbeat_ratio, 3), round(anticipatory, 3)


def compute_song_metrics(
    song_dir: Path,
    bpm_override: float | None = None,
    key_override: str | None = None,
    windows: list[tuple[str, float, float]] | None = None,
    beat_offset_override: float | None = None,
) -> SongMetricsReport:
    """Compute full MIR & popular-musicology technical metrics from separated stems."""
    stems_dir = song_dir / "stems"
    mix_path = stems_dir / "mix_48k.wav"
    if not mix_path.is_file():
        raise FileNotFoundError(f"Expected {mix_path}. Run `separate` first.")

    sr = 22050
    mix_st, _ = load_audio(mix_path, target_sr=sr, stereo=True)
    mix_mono = 0.5 * (mix_st[0] + mix_st[1])
    duration_sec = round(len(mix_mono) / sr, 3)
    validate_grid(bpm_override, beat_offset_override, duration_sec)
    if windows is not None:
        for label, start, end in windows:
            if not 0 <= start < end <= duration_sec + 0.1 or start >= duration_sec:
                raise ValueError(f"Invalid section window {label!r}: {start}–{end}s")

    stem_stereos: dict[StemName, np.ndarray] = {}
    stem_monos: dict[StemName, np.ndarray] = {}
    stem_summaries: dict[str, StemSummary] = {"mix": StemSummary(rmsDbfs=rms_dbfs(mix_mono), peak=round(float(np.max(np.abs(mix_mono))), 3), active=True)}

    true_lineup: list[StemName] = []
    silent_stems: list[StemName] = []

    for s in ALL_STEMS:
        p = stems_dir / f"{s}.wav"
        if not p.is_file():
            silent_stems.append(s)
            continue
        arr_st, _ = load_audio(p, target_sr=sr, stereo=True)
        arr_m = 0.5 * (arr_st[0] + arr_st[1])
        stem_stereos[s] = arr_st
        stem_monos[s] = arr_m
        db = rms_dbfs(arr_m)
        pk = round(float(np.max(np.abs(arr_m))), 3)
        is_active = db > -55.0
        spans = find_silent_spans(arr_m, sr) if is_active else []
        stem_summaries[s] = StemSummary(rmsDbfs=db, peak=pk, active=is_active, silentSpansSec=spans)
        if is_active:
            true_lineup.append(s)
        else:
            silent_stems.append(s)

    # 1. Long-range verified BPM
    bpm_source = stem_monos["drums"] if "drums" in true_lineup else mix_mono
    bpm_bt, bpm_refined, beat_offset = refine_bpm_long_range(bpm_source, sr, bpm_override)
    bpm_use = bpm_override if bpm_override is not None else bpm_refined
    assert bpm_use is not None
    if beat_offset_override is not None:
        beat_offset = beat_offset_override

    # 2. Key estimation from harmonic stems
    harm_parts = [stem_monos[k] for k in ("guitar", "piano", "bass", "other") if k in stem_monos and stem_summaries[k].active]
    harm_mono = sum(harm_parts) if harm_parts else mix_mono
    key_est, key_corr, key_pcs = estimate_key_with_confidence(harm_mono, sr)
    if key_override:
        key_est = key_override
        parts = key_override.split()
        if parts and parts[0] in NOTE_NAMES:
            r_idx = NOTE_NAMES.index(parts[0])
            is_min = len(parts) > 1 and "min" in parts[1].lower()
            ivs = MINOR_SCALE_INTERVALS if is_min else MAJOR_SCALE_INTERVALS
            key_pcs = {(r_idx + iv) % 12 for iv in ivs}

    # 3. Precompute global pitch/chroma/onset curves once (fast!)
    hop = 512
    # Harmonic CQT (excluding drums & vocals)
    non_bass_harm = [stem_monos[k] for k in ("guitar", "piano", "other") if k in stem_monos and stem_summaries[k].active]
    chord_src = sum(non_bass_harm) if non_bass_harm else harm_mono
    chroma_cqt = librosa.feature.chroma_cqt(y=chord_src, sr=sr, hop_length=hop)
    t_chroma = librosa.frames_to_time(np.arange(chroma_cqt.shape[1]), sr=sr, hop_length=hop)

    # Drum onset strength (hop=256 for crisp 16th-note resolution)
    drum_mono = stem_monos.get("drums", mix_mono)
    drum_onset = librosa.onset.onset_strength(y=drum_mono, sr=sr, hop_length=256)
    t_donset = librosa.frames_to_time(np.arange(len(drum_onset)), sr=sr, hop_length=256)
    drum_peaks_t = librosa.onset.onset_detect(onset_envelope=drum_onset, sr=sr, hop_length=256, units="time")

    # Bass fundamental
    bass_mono = stem_monos.get("bass")
    if bass_mono is not None and stem_summaries["bass"].active:
        f0_b, v_b, _ = librosa.pyin(bass_mono, fmin=35.0, fmax=260.0, sr=sr, hop_length=hop)
        t_b = librosa.frames_to_time(np.arange(len(f0_b)), sr=sr, hop_length=hop)
    else:
        f0_b, v_b, t_b = np.array([]), np.array([]), np.array([])

    # Vocal pitch (Temperley / Narmour)
    voc_mono = stem_monos.get("vocals")
    if voc_mono is not None and stem_summaries["vocals"].active:
        f0_v, v_v, p_v = librosa.pyin(voc_mono, fmin=110.0, fmax=1100.0, sr=sr, hop_length=hop)
        t_v = librosa.frames_to_time(np.arange(len(f0_v)), sr=sr, hop_length=hop)
    else:
        f0_v, v_v, p_v, t_v = np.array([]), np.array([]), np.array([]), np.array([])

    # 4. Beat-locked per-bar quantitative metrics (anchored to real local beats so syncopation never drifts!)
    beat_dur = 60.0 / bpm_use
    bar_dur = beat_dur * 4.0
    _, local_beat_frames = librosa.beat.beat_track(
        onset_envelope=drum_onset,
        sr=sr,
        hop_length=256,
        bpm=bpm_use,
    )
    local_beat_times = librosa.frames_to_time(local_beat_frames, sr=sr, hop_length=256)

    def bar_beat_locked_steps(t0: float, t1: float) -> np.ndarray:
        """Sample 16th-note drum onset vector locked to local beat timestamps inside [t0, t1]."""
        b_in = local_beat_times[(local_beat_times >= t0 - 0.18) & (local_beat_times <= t1 + 0.18)]
        # Build 4 beat anchors starting at the first local beat near t0
        if len(b_in) >= 2:
            # Estimate local beat duration from median spacing inside/near bar
            local_bd = float(np.median(np.diff(b_in)))
            if not (0.65 * beat_dur <= local_bd <= 1.35 * beat_dur):
                local_bd = beat_dur
            anchor = float(b_in[0])
            while anchor > t0 + 0.5 * local_bd:
                anchor -= local_bd
        else:
            anchor = t0
            local_bd = beat_dur

        step_vec = np.zeros(16, dtype=np.float32)
        sd = local_bd / 4.0
        for st_i in range(16):
            st0 = anchor + st_i * sd - 0.25 * sd
            st1 = anchor + st_i * sd + 0.55 * sd
            dm = (t_donset >= st0) & (t_donset < st1)
            if np.any(dm):
                step_vec[st_i] = float(np.max(drum_onset[dm]))
        return step_vec

    num_bars = max(1, int(np.floor((duration_sec - beat_offset) / bar_dur)))

    bar_metrics: list[BarMetrics] = []
    for b in range(num_bars):
        t0 = beat_offset + b * bar_dur
        t1 = min(duration_sec, t0 + bar_dur)
        i0, i1 = max(0, int(t0 * sr)), min(len(mix_mono), int(t1 * sr))
        if i1 - i0 < 512:
            continue

        m_db = rms_dbfs(mix_mono[i0:i1])
        s_dbs: dict[StemName, float] = {}
        active_cnt = 0
        for s in ALL_STEMS:
            if s in stem_monos:
                db = rms_dbfs(stem_monos[s][i0:i1])
                s_dbs[s] = db
                if db > -48.0:
                    active_cnt += 1
            else:
                s_dbs[s] = -80.0

        cent_hz, _, _, _ = compute_spectral_height(mix_mono[i0:i1], sr)
        side_mid_db, _ = compute_stereo_metrics(mix_st[:, i0:i1])

        # Bass root
        bass_root = None
        if len(t_b) > 0 and s_dbs.get("bass", -80.0) > -45.0:
            mb = (t_b >= t0) & (t_b < t1) & v_b & (~np.isnan(f0_b))
            if np.any(mb):
                mids = np.round(librosa.hz_to_midi(f0_b[mb])).astype(int)
                vals, cnts = np.unique(mids, return_counts=True)
                bass_root = midi_to_name(int(vals[int(np.argmax(cnts))]))

        # Chord chroma & out-of-key tonal tension ratio
        mc_mask = (t_chroma >= t0) & (t_chroma < t1)
        top_pcs: list[str] = []
        ook_ratio = 0.0
        if np.any(mc_mask):
            mean_bar_c = chroma_cqt[:, mc_mask].mean(axis=1)
            order = np.argsort(-mean_bar_c)
            top_pcs = [NOTE_NAMES[int(k)] for k in order[:3]]
            tot_c = float(np.sum(mean_bar_c)) + 1e-9
            ook_sum = sum(float(mean_bar_c[pc]) for pc in range(12) if pc not in key_pcs)
            ook_ratio = round(ook_sum / tot_c, 3)

        # Beat-locked 16th-step drum energy & LHL syncopation
        if s_dbs.get("drums", -80.0) > -48.0:
            step_vec = bar_beat_locked_steps(t0, t1)
            sync_score, _, _ = compute_lhl_syncopation_bar(step_vec)
        else:
            sync_score = 0.0
        bar_onsets = int(np.sum((drum_peaks_t >= t0) & (drum_peaks_t < t1)))
        onset_dens = round(bar_onsets / max(0.1, t1 - t0), 2)

        # Vocal median MIDI
        v_med = None
        if len(t_v) > 0 and s_dbs.get("vocals", -80.0) > -42.0:
            mv = (t_v >= t0) & (t_v < t1) & v_v & (~np.isnan(f0_v)) & (p_v > 0.35)
            if np.any(mv):
                v_med = int(round(float(np.median(librosa.hz_to_midi(f0_v[mv])))))

        bar_metrics.append(
            BarMetrics(
                bar=b + 1,
                startSec=round(t0, 2),
                endSec=round(t1, 2),
                mixRmsDbfs=m_db,
                activeStemCount=active_cnt,
                stemDbfs=s_dbs,
                bassRoot=bass_root,
                topChordPcs=top_pcs,
                outOfKeyRatio=ook_ratio,
                spectralCentroidHz=cent_hz,
                stereoSideMidDb=side_mid_db,
                drumSyncopation=sync_score,
                onsetDensity=onset_dens,
                vocalMedianMidi=v_med,
            )
        )

    # 5. Farbood Parametric Tension z-score aggregation across bars
    def znorm(arr: np.ndarray) -> np.ndarray:
        sd = float(np.std(arr))
        return (arr - float(np.mean(arr))) / (sd if sd > 1e-6 else 1.0)

    if bar_metrics:
        z_loud = znorm(np.array([b.mixRmsDbfs for b in bar_metrics], dtype=np.float32))
        z_cent = znorm(np.array([b.spectralCentroidHz for b in bar_metrics], dtype=np.float32))
        z_wide = znorm(np.array([b.stereoSideMidDb for b in bar_metrics], dtype=np.float32))
        z_dens = znorm(np.array([b.onsetDensity for b in bar_metrics], dtype=np.float32))
        z_stems = znorm(np.array([b.activeStemCount for b in bar_metrics], dtype=np.float32))
        valid_vm = [b.vocalMedianMidi for b in bar_metrics if b.vocalMedianMidi is not None]
        v_fill = float(np.median(valid_vm)) if valid_vm else 60.0
        z_pitch = znorm(np.array([b.vocalMedianMidi if b.vocalMedianMidi is not None else v_fill for b in bar_metrics], dtype=np.float32))

        comp = 0.28 * z_loud + 0.18 * z_pitch + 0.16 * z_dens + 0.16 * z_stems + 0.12 * z_cent + 0.10 * z_wide
        for idx, bm in enumerate(bar_metrics):
            bm.farboodTensionZ = round(float(comp[idx]), 3)

    # Dynamic range (p95 - p10 bar RMS excluding silent outro tail > -55 dB)
    audible_dbs = [b.mixRmsDbfs for b in bar_metrics if b.mixRmsDbfs > -50.0]
    dyn_range = round(float(np.percentile(audible_dbs, 95) - np.percentile(audible_dbs, 10)), 2) if len(audible_dbs) >= 4 else 0.0

    # Top peaks & troughs (spaced by at least 4 bars so they represent distinct moments)
    def pick_extrema(reverse: bool, k: int = 5) -> list[dict[str, Any]]:
        ranked = sorted(
            [b for b in bar_metrics if b.mixRmsDbfs > -55.0],
            key=lambda x: x.farboodTensionZ,
            reverse=reverse,
        )
        chosen: list[dict[str, Any]] = []
        for cand in ranked:
            if all(abs(cand.bar - c["bar"]) >= 5 for c in chosen):
                chosen.append(
                    {
                        "bar": cand.bar,
                        "startSec": cand.startSec,
                        "endSec": cand.endSec,
                        "tensionZ": cand.farboodTensionZ,
                        "mixRmsDbfs": cand.mixRmsDbfs,
                        "activeStemCount": cand.activeStemCount,
                        "spectralCentroidHz": cand.spectralCentroidHz,
                        "stereoSideMidDb": cand.stereoSideMidDb,
                    }
                )
            if len(chosen) >= k:
                break
        return chosen

    # 6. Section-window summary (defaults to equal 16-bar or user-provided windows)
    if not windows:
        windows = []
        chunk = 16 * bar_dur
        t_cur = beat_offset
        idx_w = 1
        while t_cur < duration_sec - 2.0:
            windows.append((f"Block {idx_w:02d}", round(t_cur, 2), round(min(duration_sec, t_cur + chunk), 2)))
            t_cur += chunk
            idx_w += 1

    win_metrics: list[SectionWindowMetrics] = []
    for label, t0, t1 in windows:
        i0, i1 = max(0, int(t0 * sr)), min(len(mix_mono), int(t1 * sr))
        if i1 - i0 < 512:
            continue
        m_db = rms_dbfs(mix_mono[i0:i1])
        cent_hz, sub_r, mid_r, air_r = compute_spectral_height(mix_mono[i0:i1], sr)
        side_mid_db, st_corr = compute_stereo_metrics(mix_st[:, i0:i1])

        # Groove & active stems over interior bars (median bar dBFS avoids boundary cymbal-tail bleed)
        in_bars = [b for b in bar_metrics if (b.startSec + b.endSec) * 0.5 >= t0 and (b.startSec + b.endSec) * 0.5 < t1]
        if in_bars:
            act_stems = [
                s for s in ALL_STEMS
                if float(np.median([bm.stemDbfs.get(s, -80.0) for bm in in_bars])) > -48.0
            ]
        else:
            act_stems = [s for s in ALL_STEMS if s in stem_monos and rms_dbfs(stem_monos[s][i0:i1]) > -48.0]

        sync_vals: list[float] = []
        off_vals: list[float] = []
        ant_vals: list[float] = []
        for bm in in_bars:
            if bm.stemDbfs.get("drums", -80.0) < -48.0:
                continue
            sv = bar_beat_locked_steps(bm.startSec, bm.endSec)
            sc, ofr, antr = compute_lhl_syncopation_bar(sv)
            sync_vals.append(sc)
            off_vals.append(ofr)
            ant_vals.append(antr)

        w_onsets = int(np.sum((drum_peaks_t >= t0) & (drum_peaks_t < t1)))
        d_rate = round(w_onsets / max(0.1, t1 - t0), 2)

        # Vocal stats
        vp5 = vmed_s = vp97 = vmax_s = None
        vmed_m = vspan = None
        vleap = None
        if len(t_v) > 0:
            mv = (t_v >= t0) & (t_v < t1) & v_v & (~np.isnan(f0_v)) & (p_v > 0.35)
            if int(np.sum(mv)) >= 5:
                mids = librosa.hz_to_midi(f0_v[mv])
                p5_m = int(round(float(np.percentile(mids, 5))))
                med_m = int(round(float(np.median(mids))))
                p97_m = int(round(float(np.percentile(mids, 97))))
                max_m = int(round(float(np.max(mids))))
                vp5, vmed_s, vp97, vmax_s = midi_to_name(p5_m), midi_to_name(med_m), midi_to_name(p97_m), midi_to_name(max_m)
                vmed_m = med_m
                vspan = p97_m - p5_m
                # Quantized note transitions for leap rate (>= 3 semitones)
                q_mids = np.round(mids).astype(int)
                changes = np.abs(np.diff(q_mids))
                nonzero = changes[changes > 0]
                vleap = round(float(np.mean(nonzero >= 3)), 3) if len(nonzero) > 0 else 0.0

        ook = round(float(np.mean([b.outOfKeyRatio for b in in_bars])), 3) if in_bars else 0.0
        ftz = round(float(np.mean([b.farboodTensionZ for b in in_bars])), 3) if in_bars else 0.0

        win_metrics.append(
            SectionWindowMetrics(
                label=label,
                startSec=t0,
                endSec=t1,
                mixRmsDbfs=m_db,
                activeStemCount=len(act_stems),
                activeStems=act_stems,
                spectralCentroidHz=cent_hz,
                subBassRatio=sub_r,
                midRatio=mid_r,
                highAirRatio=air_r,
                stereoSideMidDb=side_mid_db,
                stereoCorrelation=st_corr,
                drumOnsetRatePerSec=d_rate,
                syncopationIndex=round(float(np.mean(sync_vals)), 3) if sync_vals else 0.0,
                offbeatEnergyRatio=round(float(np.mean(off_vals)), 3) if off_vals else 0.0,
                anticipatoryRate=round(float(np.mean(ant_vals)), 3) if ant_vals else 0.0,
                vocalP5=vp5,
                vocalMedian=vmed_s,
                vocalMedianMidi=vmed_m,
                vocalP97=vp97,
                vocalMax=vmax_s,
                vocalSpanSemitones=vspan,
                vocalLeapRate=vleap,
                outOfKeyRatio=ook,
                farboodTensionZ=ftz,
            )
        )

    return SongMetricsReport(
        slug=song_dir.name,
        durationSec=duration_sec,
        bpmBeatTrack=bpm_bt,
        bpmRefined=bpm_refined,
        bpmUsed=bpm_use,
        bpmCandidates=[bpm_refined / 2, bpm_refined, bpm_refined * 2] if bpm_refined else [],
        drumOnsetsSec=np.round(drum_peaks_t, 4).tolist() if "drums" in true_lineup else [],
        beatOffsetSec=beat_offset,
        keySignature=key_est,
        keyCorrelation=key_corr,
        trueLineup=true_lineup,
        silentStems=silent_stems,
        dynamicRangeDb=dyn_range,
        stemSummaries=stem_summaries,
        topTensionPeaks=pick_extrema(reverse=True, k=5),
        topTensionTroughs=pick_extrema(reverse=False, k=5),
        windowMetrics=win_metrics,
        barMetrics=bar_metrics,
    )


def export_listening_previews(song_dir: Path, bitrate: str = "96k") -> list[Path]:
    """Transcode active lossless 48kHz stems to lightweight MP3 previews under cache/previews/ for fast AI listening."""
    stems_dir = song_dir / "stems"
    out_dir = song_dir / "cache" / "previews"
    out_dir.mkdir(parents=True, exist_ok=True)
    ff = get_ffmpeg_exe()
    written: list[Path] = []
    for s in ALL_STEMS:
        src = stems_dir / f"{s}.wav"
        if not src.is_file():
            continue
        # Skip silent stems
        arr, _ = load_audio(src, target_sr=11025, stereo=False)
        if rms_dbfs(arr[0]) <= -55.0:
            continue
        dst = out_dir / f"{s}_preview.mp3"
        cmd = [ff, "-y", "-i", str(src), "-ac", "2", "-b:a", bitrate, str(dst)]
        subprocess.run(cmd, capture_output=True, check=True)
        written.append(dst)
    return written
