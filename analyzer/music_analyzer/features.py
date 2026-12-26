"""Audio feature extraction: BPM/beats, 4-band drum 16th-note grid, melody pitch/MIDI, and per-bar stem loudness."""

from __future__ import annotations

import json
from pathlib import Path

import librosa
import mido
import numpy as np
from scipy.signal import butter, filtfilt

from .audio_io import load_audio
from .schema import (
    AudioAssets,
    BarStemEnergy,
    DrumHitEvent,
    DrumLane,
    SongMeta,
    SongProject,
    StaffNoteEvent,
    StemName,
)

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
KEY_PROFILES_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
KEY_PROFILES_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
ALL_STEMS: tuple[StemName, ...] = ("vocals", "drums", "bass", "guitar", "piano", "other")


def midi_to_pitch_name(midi_num: int) -> str:
    octave = (midi_num // 12) - 1
    return f"{NOTE_NAMES[midi_num % 12]}{octave}"


def estimate_key(mono: np.ndarray, sr: int) -> str:
    """Krumhansl-Schmuckler key estimation from harmonic CQT chroma."""
    chroma = librosa.feature.chroma_cqt(y=mono, sr=sr)
    mean_chroma = chroma.mean(axis=1)
    if np.allclose(mean_chroma, 0):
        return "C major"

    best_score = -1e9
    best_key = "C major"
    for root in range(12):
        maj_rot = np.roll(KEY_PROFILES_MAJOR, root)
        min_rot = np.roll(KEY_PROFILES_MINOR, root)
        maj_corr = float(np.corrcoef(mean_chroma, maj_rot)[0, 1])
        min_corr = float(np.corrcoef(mean_chroma, min_rot)[0, 1])
        if maj_corr > best_score:
            best_score = maj_corr
            best_key = f"{NOTE_NAMES[root]} major"
        if min_corr > best_score:
            best_score = min_corr
            best_key = f"{NOTE_NAMES[root]} minor"
    return best_key


def estimate_tempo_and_offset(mono: np.ndarray, sr: int, bpm_override: float | None = None) -> tuple[float, float]:
    """Combine beat_track with long-range 4/8-bar autocorrelation to avoid +-1-3 BPM drift."""
    onset_env = librosa.onset.onset_strength(y=mono, sr=sr, hop_length=256)
    tempo, beat_frames = librosa.beat.beat_track(onset_envelope=onset_env, sr=sr, hop_length=256)
    tempo_bt = float(np.atleast_1d(tempo)[0])
    if tempo_bt <= 0:
        tempo_bt = 120.0

    if bpm_override is not None:
        tempo_val = float(bpm_override)
    else:
        n = len(onset_env)
        s0, s1 = int(n * 0.03), int(n * 0.85)
        seg = onset_env[s0:s1] if (s1 - s0) > 200 else onset_env
        fps = sr / 256.0
        max_lag = min(len(seg) - 1, int(round(12.0 * fps)))
        ac = librosa.autocorrelate(seg, max_size=max_lag)
        if ac[0] > 0:
            ac = ac / ac[0]
        lo, hi = max(55.0, tempo_bt - 5.0), min(210.0, tempo_bt + 5.0)
        best_bpm, best_score = tempo_bt, -1e9
        for cand in np.linspace(lo, hi, int(round((hi - lo) * 10)) + 1):
            lag4 = int(round(4.0 * 60.0 / cand * fps))
            lag8 = int(round(8.0 * 60.0 / cand * fps))
            sc = (float(ac[lag4]) if 0 < lag4 < len(ac) else 0.0) + (1.2 * float(ac[lag8]) if 0 < lag8 < len(ac) else 0.0)
            if sc > best_score:
                best_score, best_bpm = sc, float(cand)
        tempo_val = best_bpm

    beat_times = librosa.frames_to_time(beat_frames, sr=sr, hop_length=256)
    offset = float(beat_times[0]) if len(beat_times) > 0 else 0.0
    beat_dur = 60.0 / tempo_val
    offset = float(offset % beat_dur)
    return round(tempo_val, 2), round(offset, 4)


def _bandpass(y: np.ndarray, sr: int, low_hz: float, high_hz: float) -> np.ndarray:
    nyq = 0.5 * sr
    low = max(1e-4, low_hz / nyq)
    high = min(0.999, high_hz / nyq)
    b, a = butter(3, [low, high], btype="band")
    return filtfilt(b, a, y).astype(np.float32)


def extract_drum_hits(
    drums_mono: np.ndarray,
    sr: int,
    bpm: float,
    beat_offset: float,
    beats_per_bar: int = 4,
) -> list[DrumHitEvent]:
    """Split drum stem into 4 rough frequency bands (kick/tom/snare/hihat) and quantize onsets to 16th grid."""
    bands: list[tuple[DrumLane, float, float, float]] = [
        ("kick", 35.0, 130.0, 0.25),
        ("tom", 130.0, 320.0, 0.32),
        ("snare", 320.0, 2600.0, 0.28),
        ("hihat", 5000.0, min(14000.0, sr * 0.45), 0.22),
    ]
    beat_dur = 60.0 / bpm
    step_dur = beat_dur / 4.0
    bar_dur = beat_dur * beats_per_bar
    hits_by_key: dict[tuple[int, int, DrumLane], DrumHitEvent] = {}

    for lane, lo, hi, delta in bands:
        filtered = _bandpass(drums_mono, sr, lo, hi)
        if np.max(np.abs(filtered)) < 1e-4:
            continue
        onset_env = librosa.onset.onset_strength(y=filtered, sr=sr, hop_length=256)
        max_env = float(np.max(onset_env)) if len(onset_env) else 0.0
        if max_env <= 1e-6:
            continue
        norm_env = onset_env / max_env
        peaks = librosa.onset.onset_detect(
            onset_envelope=norm_env,
            sr=sr,
            hop_length=256,
            delta=delta,
            wait=max(1, int(step_dur * sr / 256 * 0.6)),
            units="frames",
        )
        for frame in peaks:
            t = float(librosa.frames_to_time(frame, sr=sr, hop_length=256))
            rel = t - beat_offset
            if rel < -step_dur * 0.5:
                continue
            step_total = max(0, int(round(rel / step_dur)))
            bar = step_total // (beats_per_bar * 4) + 1
            step16 = step_total % (beats_per_bar * 4)
            q_time = beat_offset + step_total * step_dur
            intensity = float(np.clip(norm_env[frame], 0.2, 1.0))
            key = (bar, step16, lane)
            if key not in hits_by_key or intensity > hits_by_key[key].intensity:
                hits_by_key[key] = DrumHitEvent(
                    timeSec=round(q_time, 4),
                    bar=bar,
                    step16=step16,
                    lane=lane,
                    intensity=round(intensity, 3),
                )

    return sorted(hits_by_key.values(), key=lambda h: (h.timeSec, h.lane))


def extract_melody_notes(
    mono: np.ndarray,
    sr: int,
    bpm: float,
    beat_offset: float,
    beats_per_bar: int = 4,
    track: str = "melody",
    fmin: float = 80.0,
    fmax: float = 1200.0,
    min_note_sec: float = 0.08,
) -> list[StaffNoteEvent]:
    """Extract monophonic melody contour via pYIN and segment into quantized note events."""
    hop = 512
    f0, voiced_flag, voiced_prob = librosa.pyin(
        mono,
        fmin=fmin,
        fmax=fmax,
        sr=sr,
        hop_length=hop,
    )
    times = librosa.frames_to_time(np.arange(len(f0)), sr=sr, hop_length=hop)
    beat_dur = 60.0 / bpm
    step_dur = beat_dur / 4.0

    events: list[StaffNoteEvent] = []
    cur_midi: int | None = None
    cur_start: float = 0.0
    cur_probs: list[float] = []

    def flush(end_t: float) -> None:
        nonlocal cur_midi, cur_start, cur_probs
        if cur_midi is None:
            return
        dur = end_t - cur_start
        if dur >= min_note_sec and 21 <= cur_midi <= 108:
            # Quantize start/duration gently to 16th-note grid
            q_start_steps = max(0, int(round((cur_start - beat_offset) / step_dur)))
            q_dur_steps = max(1, int(round(dur / step_dur)))
            q_start = beat_offset + q_start_steps * step_dur
            q_end = q_start + q_dur_steps * step_dur
            bar = q_start_steps // (beats_per_bar * 4) + 1
            beat = (q_start_steps % (beats_per_bar * 4)) / 4.0 + 1.0
            vel = float(np.clip(np.mean(cur_probs) if cur_probs else 0.8, 0.3, 1.0))
            events.append(
                StaffNoteEvent(
                    startSec=round(q_start, 4),
                    endSec=round(q_end, 4),
                    midi=cur_midi,
                    pitchName=midi_to_pitch_name(cur_midi),
                    durationBeats=round(q_dur_steps / 4.0, 3),
                    track=track,  # type: ignore[arg-type]
                    bar=bar,
                    beat=round(beat, 3),
                    velocity=round(vel, 3),
                )
            )
        cur_midi = None
        cur_probs = []

    for idx, (freq, voiced, prob) in enumerate(zip(f0, voiced_flag, voiced_prob)):
        t = float(times[idx])
        if not voiced or np.isnan(freq) or freq <= 0:
            flush(t)
            continue
        midi_num = int(round(librosa.hz_to_midi(float(freq))))
        if cur_midi is None:
            cur_midi = midi_num
            cur_start = t
            cur_probs = [float(prob)]
        elif abs(midi_num - cur_midi) >= 1:
            flush(t)
            cur_midi = midi_num
            cur_start = t
            cur_probs = [float(prob)]
        else:
            cur_probs.append(float(prob))

    if len(times) > 0:
        flush(float(times[-1]))

    return events


def compute_stem_bar_activity(
    stem_paths: dict[StemName, Path],
    duration_sec: float,
    bpm: float,
    beat_offset: float,
    beats_per_bar: int = 4,
) -> list[BarStemEnergy]:
    """Compute normalized per-bar RMS activity (0..1) for each stem ('谁在响？' matrix)."""
    bar_dur = (60.0 / bpm) * beats_per_bar
    num_bars = max(1, int(np.ceil((duration_sec - beat_offset) / bar_dur)))
    raw_matrix: dict[StemName, np.ndarray] = {s: np.zeros(num_bars, dtype=np.float32) for s in ALL_STEMS}

    for stem_name, path in stem_paths.items():
        if not path.is_file():
            continue
        audio, sr = load_audio(path, target_sr=22050, stereo=False)
        mono = audio[0] if audio.ndim == 2 else audio
        vals = np.zeros(num_bars, dtype=np.float32)
        for b in range(num_bars):
            s0 = max(0, int((beat_offset + b * bar_dur) * sr))
            s1 = min(len(mono), int((beat_offset + (b + 1) * bar_dur) * sr))
            if s1 > s0:
                seg = mono[s0:s1]
                vals[b] = float(np.sqrt(np.mean(seg * seg)))
        peak = float(np.percentile(vals, 95)) if np.max(vals) > 1e-6 else 1.0
        if peak > 1e-6:
            vals = np.clip(vals / peak, 0.0, 1.0)
        # Gate tiny bleed below 8%
        vals[vals < 0.08] = 0.0
        raw_matrix[stem_name] = vals

    result: list[BarStemEnergy] = []
    for b in range(num_bars):
        start = round(max(0.0, beat_offset + b * bar_dur), 4)
        end = round(min(duration_sec, beat_offset + (b + 1) * bar_dur), 4)
        energies: dict[StemName, float] = {
            s: round(float(raw_matrix[s][b]), 3) for s in ALL_STEMS
        }
        result.append(BarStemEnergy(bar=b + 1, startSec=start, endSec=end, energies=energies))
    return result


def import_midi_notes(
    midi_path: Path,
    bpm: float,
    beat_offset: float = 0.0,
    beats_per_bar: int = 4,
    track_label: str = "melody",
) -> list[StaffNoteEvent]:
    """Import a curated MIDI file directly into StaffNoteEvent list for 100% accurate staff notation."""
    mid = mido.MidiFile(str(midi_path))
    beat_dur = 60.0 / bpm
    bar_dur = beat_dur * beats_per_bar

    active: dict[tuple[int, int], tuple[float, int]] = {}
    events: list[StaffNoteEvent] = []
    cur_sec = 0.0

    for msg in mid:
        cur_sec += float(msg.time)
        if msg.type == "note_on" and msg.velocity > 0:
            active[(msg.channel, msg.note)] = (cur_sec, msg.velocity)
        elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
            key = (msg.channel, msg.note)
            if key in active:
                start_t, vel = active.pop(key)
                end_t = max(start_t + 0.05, cur_sec)
                rel_start = max(0.0, start_t - beat_offset)
                bar = int(rel_start // bar_dur) + 1
                beat = (rel_start % bar_dur) / beat_dur + 1.0
                events.append(
                    StaffNoteEvent(
                        startSec=round(start_t, 4),
                        endSec=round(end_t, 4),
                        midi=msg.note,
                        pitchName=midi_to_pitch_name(msg.note),
                        durationBeats=round((end_t - start_t) / beat_dur, 3),
                        track=track_label,  # type: ignore[arg-type]
                        bar=bar,
                        beat=round(beat, 3),
                        velocity=round(vel / 127.0, 3),
                    )
                )

    return sorted(events, key=lambda e: (e.startSec, e.midi))


def analyze_song_directory(
    song_dir: Path,
    slug: str,
    title: str,
    artist: str = "",
    bpm_override: float | None = None,
    key_override: str | None = None,
) -> SongProject:
    """Run full feature extraction over stems/ (or raw/ fallback) and return a SongProject."""
    stems_dir = song_dir / "stems"
    mix_path = stems_dir / "mix_48k.wav"
    if not mix_path.is_file():
        raw_files = sorted((song_dir / "raw").glob("*")) if (song_dir / "raw").is_dir() else []
        if not raw_files:
            raise FileNotFoundError(f"No mix_48k.wav in {stems_dir} and no audio in {song_dir / 'raw'}")
        mix_path = raw_files[0]

    audio, sr = load_audio(mix_path, target_sr=22050, stereo=False)
    mono = audio[0] if audio.ndim == 2 else audio
    duration_sec = round(len(mono) / sr, 3)

    bpm, beat_offset = estimate_tempo_and_offset(mono, sr, bpm_override=bpm_override)
    key_sig = key_override or estimate_key(mono, sr)

    stem_rel_map: dict[StemName, str] = {}
    stem_abs_map: dict[StemName, Path] = {}
    for s in ALL_STEMS:
        p = stems_dir / f"{s}.wav"
        if p.is_file():
            stem_rel_map[s] = f"stems/{s}.wav"
            stem_abs_map[s] = p

    drum_hits: list[DrumHitEvent] = []
    staff_events: list[StaffNoteEvent] = []
    score_path = song_dir / "midi" / "score.json"

    if score_path.is_file():
        # Prefer unified neural MIDI score (auto + overrides) as single source of truth!
        score_data = json.loads(score_path.read_text(encoding="utf-8"))
        score_tracks = score_data.get("tracks", {})
        beat_dur = 60.0 / bpm
        step_dur = beat_dur / 4.0
        lane_names: dict[int, DrumLane] = {0: "hihat", 1: "tom", 2: "snare", 3: "kick"}

        if "drums" in score_tracks:
            hits_by_key: dict[tuple[int, int, DrumLane], DrumHitEvent] = {}
            for h in score_tracks["drums"].get("hits", []):
                ht, l_idx, inten = float(h[0]), int(h[1]), float(h[2])
                lane = lane_names.get(l_idx, "hihat")
                rel = ht - beat_offset
                if rel < -step_dur * 0.5:
                    continue
                step_total = max(0, int(round(rel / step_dur)))
                bar = step_total // 16 + 1
                step16 = step_total % 16
                key = (bar, step16, lane)
                if key not in hits_by_key or inten > hits_by_key[key].intensity:
                    hits_by_key[key] = DrumHitEvent(
                        timeSec=round(ht, 4),
                        bar=bar,
                        step16=step16,
                        lane=lane,
                        intensity=round(inten, 3),
                    )
            drum_hits = sorted(hits_by_key.values(), key=lambda x: (x.timeSec, x.lane))

        track_map = [("vocals", "melody"), ("guitar", "guitar"), ("bass", "bass"), ("piano", "piano_rh")]
        for stem_k, tr_label in track_map:
            if stem_k not in score_tracks:
                continue
            for n in score_tracks[stem_k].get("notes", []):
                s0, s1, midi_n, inten = float(n[0]), float(n[1]), int(n[2]), float(n[3])
                rel_s = max(0.0, s0 - beat_offset)
                bar_n = int(rel_s // (beat_dur * 4.0)) + 1
                beat_n = (rel_s % (beat_dur * 4.0)) / beat_dur + 1.0
                staff_events.append(
                    StaffNoteEvent(
                        startSec=round(s0, 4),
                        endSec=round(max(s0 + 0.05, s1), 4),
                        midi=midi_n,
                        pitchName=midi_to_pitch_name(midi_n),
                        durationBeats=round(max(0.125, (s1 - s0) / beat_dur), 3),
                        track=tr_label,  # type: ignore[arg-type]
                        bar=bar_n,
                        beat=round(beat_n, 3),
                        velocity=round(inten, 3),
                    )
                )
        staff_events.sort(key=lambda e: (e.startSec, e.midi))
    else:
        if "drums" in stem_abs_map:
            d_audio, d_sr = load_audio(stem_abs_map["drums"], target_sr=22050, stereo=False)
            drum_hits = extract_drum_hits(d_audio[0], d_sr, bpm, beat_offset)

        melody_src = stem_abs_map.get("vocals") or stem_abs_map.get("piano")
        if melody_src is not None:
            m_audio, m_sr = load_audio(melody_src, target_sr=22050, stereo=False)
            staff_events = extract_melody_notes(m_audio[0], m_sr, bpm, beat_offset, track="melody")

    stem_activity = compute_stem_bar_activity(stem_abs_map, duration_sec, bpm, beat_offset)

    rel_mix = mix_path.relative_to(song_dir).as_posix() if mix_path.is_relative_to(song_dir) else mix_path.name
    return SongProject(
        meta=SongMeta(
            slug=slug,
            title=title or slug,
            artist=artist,
            durationSec=duration_sec,
            bpm=bpm,
            keySignature=key_sig,
            beatOffsetSec=beat_offset,
        ),
        audio=AudioAssets(
            fullMix=rel_mix,
            stems=stem_rel_map,
        ),
        staffEvents=staff_events,
        drumHits=drum_hits,
        stemActivity=stem_activity,
    )
