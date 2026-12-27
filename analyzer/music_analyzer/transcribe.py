"""Multi-track neural music transcription (AMT) + musical MIDI post-processing + override layer.

Default hybrid engine (proven on isolated Demucs stems):
- Pitched stems (vocals, guitar, bass, piano): Spotify Basic Pitch (ONNX Runtime, zero TensorFlow)
  with per-instrument musical post-processing (stem RMS silence gate, monophonic decoding for
  vocals/bass, overtone pruning & clean polyphony voicing cap for guitar/piano).
- Drum stem (drums): ADTOF-pytorch neural drum transcriber (GPU-accelerated Kick/Snare/Hi-Hat/Tom/Crash).
- Optional `--engine yourmt3`: OpenMIRLab `mt3-infer` YourMT3+ Perceiver-TF MoE backend.

Override-first score architecture under `songs/<slug>/midi/`:
- `midi/auto/<stem>.mid`      : AI-transcribed MIDI (safe to re-run anytime)
- `midi/overrides/<stem>.mid` : User-supplied or DAW-edited MIDI (NEVER overwritten; always wins!)
- `midi/full_band.mid`        : Merged multi-track GM MIDI (overrides + auto)
- `midi/score.json`           : Unified JSON score consumed by `html_preview.py` & `features.py`
"""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import pretty_midi
import soundfile as sf
import torch

from .audio_io import get_ffmpeg_exe, load_audio
from .metrics import rms_dbfs, validate_grid
from .schema import StemName

PITCHED_STEMS: tuple[StemName, ...] = ("vocals", "guitar", "piano", "bass")
ALL_SCORE_STEMS: tuple[StemName, ...] = ("vocals", "guitar", "piano", "bass", "drums")

GM_PROGRAMS: dict[str, int] = {
    "vocals": 52,   # Choir Aahs / Voice Lead
    "guitar": 27,   # Electric Guitar (clean)
    "piano": 0,     # Acoustic Grand Piano
    "bass": 33,     # Electric Bass (finger)
}

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


@dataclass
class NoteEvent:
    start: float
    end: float
    pitch: int
    velocity: int  # 1..127

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


def midi_to_name(midi_num: int) -> str:
    return f"{NOTE_NAMES[midi_num % 12]}{(midi_num // 12) - 1}"


def _stem_rms_envelope(mono: np.ndarray, sr: int, hop: int = 256) -> tuple[np.ndarray, np.ndarray]:
    rms = librosa.feature.rms(y=mono, frame_length=1024, hop_length=hop)[0]
    dbs = 20.0 * np.log10(rms + 1e-12)
    times = librosa.frames_to_time(np.arange(len(dbs)), sr=sr, hop_length=hop)
    return times, dbs


def _filter_by_stem_rms(
    notes: list[NoteEvent],
    times: np.ndarray,
    dbs: np.ndarray,
    db_gate: float,
    is_drum: bool = False,
) -> list[NoteEvent]:
    """Eliminate phantom MIDI bleed notes occurring during true stem dropouts (silence)."""
    if not notes or len(dbs) == 0:
        return notes
    kept: list[NoteEvent] = []
    for n in notes:
        t0 = max(0.0, n.start - (0.02 if is_drum else 0.01))
        t1 = (n.start + 0.08) if is_drum else max(n.end, n.start + 0.04)
        i0 = int(np.searchsorted(times, t0))
        i1 = int(np.searchsorted(times, t1))
        i0 = max(0, min(len(dbs) - 1, i0))
        i1 = max(i0 + 1, min(len(dbs), i1))
        seg = dbs[i0:i1]
        # Use 80th percentile for pitched sustain (ignores tail fade), max for percussive hit
        level = float(np.max(seg)) if is_drum else float(np.percentile(seg, 80))
        if level >= db_gate:
            kept.append(n)
    return kept


def _merge_same_pitch_gaps(notes: list[NoteEvent], max_gap: float = 0.045) -> list[NoteEvent]:
    """Merge micro-flutter re-triggers on the exact same pitch."""
    if not notes:
        return []
    by_pitch: dict[int, list[NoteEvent]] = {}
    for n in notes:
        by_pitch.setdefault(n.pitch, []).append(n)
    out: list[NoteEvent] = []
    for p, lst in by_pitch.items():
        lst.sort(key=lambda x: x.start)
        merged: list[NoteEvent] = [NoteEvent(lst[0].start, lst[0].end, p, lst[0].velocity)]
        for cur in lst[1:]:
            prev = merged[-1]
            if cur.start - prev.end <= max_gap:
                prev.end = max(prev.end, cur.end)
                prev.velocity = max(prev.velocity, cur.velocity)
            else:
                merged.append(NoteEvent(cur.start, cur.end, p, cur.velocity))
        out.extend(merged)
    out.sort(key=lambda x: (x.start, x.pitch))
    return out


def _suppress_overtones(
    notes: list[NoteEvent],
    intervals: tuple[int, ...] = (12, 19, 24),
    vel_ratio: float = 0.90,
    min_overlap_ratio: float = 0.65,
) -> list[NoteEvent]:
    """Suppress simultaneous harmonic/distortion overtones (+12, +19, +24st) that shadow a stronger lower root."""
    if not notes:
        return []
    notes = sorted(notes, key=lambda x: (x.start, x.pitch))
    drop: set[int] = set()
    for i, hi in enumerate(notes):
        if i in drop:
            continue
        hi_dur = max(1e-4, hi.duration)
        for j, lo in enumerate(notes):
            if i == j or j in drop:
                continue
            if lo.start > hi.end:
                break
            diff = hi.pitch - lo.pitch
            if diff not in intervals:
                continue
            ov = min(hi.end, lo.end) - max(hi.start, lo.start)
            if ov <= 0:
                continue
            if (ov / hi_dur) >= min_overlap_ratio and hi.velocity <= lo.velocity * vel_ratio:
                drop.add(i)
                break
    return [n for idx, n in enumerate(notes) if idx not in drop]


def _dedup_adjacent_semitones(notes: list[NoteEvent], onset_tol: float = 0.055) -> list[NoteEvent]:
    """Remove distorted-chord semitone smear where two notes 1 semitone apart trigger together."""
    if not notes:
        return []
    notes = sorted(notes, key=lambda x: (x.start, -x.velocity))
    drop: set[int] = set()
    for i, a in enumerate(notes):
        if i in drop:
            continue
        for j in range(i + 1, len(notes)):
            if j in drop:
                continue
            b = notes[j]
            if b.start - a.start > onset_tol:
                break
            if abs(a.pitch - b.pitch) == 1:
                ov = min(a.end, b.end) - max(a.start, b.start)
                if ov > 0.4 * min(a.duration, b.duration):
                    if a.velocity >= b.velocity:
                        drop.add(j)
                    else:
                        drop.add(i)
                        break
    return [n for idx, n in enumerate(notes) if idx not in drop]


def _decode_monophonic(
    notes: list[NoteEvent],
    prefer_lower_octave: bool = False,
    min_dur: float = 0.06,
) -> list[NoteEvent]:
    """Convert raw pitch detections into a crisp, non-overlapping monophonic melody/bass line."""
    if not notes:
        return []
    # First kill obvious octave/12th overtones (especially important for low bass strings)
    cleaned = _suppress_overtones(
        notes,
        intervals=(12, 19, 24),
        vel_ratio=1.18 if prefer_lower_octave else 0.92,
        min_overlap_ratio=0.50,
    )
    cleaned.sort(key=lambda x: (x.start, -x.velocity))
    out: list[NoteEvent] = []
    for cur in cleaned:
        if cur.duration < min_dur:
            continue
        if not out:
            out.append(NoteEvent(cur.start, cur.end, cur.pitch, cur.velocity))
            continue
        prev = out[-1]
        if cur.start < prev.end:
            # Simultaneous onset conflict -> pick better voice
            if cur.start - prev.start < 0.055:
                cur_score = cur.velocity * (1.15 if (prefer_lower_octave and cur.pitch < prev.pitch) else 1.0)
                prev_score = prev.velocity * (1.15 if (prefer_lower_octave and prev.pitch < cur.pitch) else 1.0)
                if cur_score > prev_score:
                    out[-1] = NoteEvent(cur.start, cur.end, cur.pitch, cur.velocity)
                continue
            # Sequential overlap -> trim previous note cleanly before new onset
            if prev.end > cur.start:
                if cur.start - prev.start >= min_dur:
                    prev.end = cur.start - 0.005
                    out.append(NoteEvent(cur.start, cur.end, cur.pitch, cur.velocity))
                else:
                    # Previous note was a tiny grace glitch before a real note
                    if cur.velocity >= prev.velocity * 0.85:
                        out[-1] = NoteEvent(cur.start, cur.end, cur.pitch, cur.velocity)
        else:
            out.append(NoteEvent(cur.start, cur.end, cur.pitch, cur.velocity))
    return [n for n in out if n.duration >= min_dur]


def _cap_polyphony(notes: list[NoteEvent], max_voices: int = 3) -> list[NoteEvent]:
    """Cap simultaneous polyphonic voices (keeping lowest anchor + highest melody + strongest inner voices)."""
    if not notes or max_voices <= 0:
        return notes
    notes = sorted(notes, key=lambda x: (x.start, -x.velocity))
    kept: list[NoteEvent] = []
    for cur in notes:
        active = [n for n in kept if n.start <= cur.start < n.end - 0.02]
        if len(active) < max_voices:
            kept.append(cur)
            continue
        # Evaluate candidate set = active + [cur]; keep anchor low + top high + strongest remaining
        pool = active + [cur]
        low_n = min(pool, key=lambda x: x.pitch)
        high_n = max(pool, key=lambda x: x.pitch)
        chosen: list[NoteEvent] = [low_n]
        if high_n is not low_n:
            chosen.append(high_n)
        rest = sorted([x for x in pool if x not in chosen], key=lambda x: (-x.velocity, -x.duration))
        for r in rest:
            if len(chosen) >= max_voices:
                break
            chosen.append(r)
        if cur in chosen:
            # Drop the displaced active voice only if it started around the same time; otherwise truncate it
            displaced = [x for x in active if x not in chosen]
            for d in displaced:
                if cur.start - d.start < 0.06:
                    kept.remove(d)
                else:
                    d.end = max(d.start + 0.05, cur.start - 0.01)
            kept.append(cur)
    kept.sort(key=lambda x: (x.start, x.pitch))
    return kept


def _clean_pitched_notes(
    stem: StemName,
    raw_notes: list[NoteEvent],
    stem_mono: np.ndarray,
    sr: int,
) -> list[NoteEvent]:
    """Apply instrument-specific musical cleanup so MIDI looks & sounds like a clean score."""
    times, dbs = _stem_rms_envelope(stem_mono, sr)

    if stem == "bass":
        notes = [n for n in raw_notes if 28 <= n.pitch <= 67 and n.velocity >= 26]
        notes = _filter_by_stem_rms(notes, times, dbs, db_gate=-44.0)
        notes = _merge_same_pitch_gaps(notes, max_gap=0.045)
        return _decode_monophonic(notes, prefer_lower_octave=True, min_dur=0.065)

    if stem == "vocals":
        notes = [n for n in raw_notes if 43 <= n.pitch <= 86 and n.velocity >= 24]
        notes = _filter_by_stem_rms(notes, times, dbs, db_gate=-42.0)
        notes = _merge_same_pitch_gaps(notes, max_gap=0.04)
        return _decode_monophonic(notes, prefer_lower_octave=False, min_dur=0.07)

    if stem == "guitar":
        notes = [n for n in raw_notes if 40 <= n.pitch <= 88 and n.velocity >= 32 and n.duration >= 0.07]
        notes = _filter_by_stem_rms(notes, times, dbs, db_gate=-46.0)
        notes = _merge_same_pitch_gaps(notes, max_gap=0.045)
        notes = _suppress_overtones(notes, intervals=(12, 19, 24), vel_ratio=0.92, min_overlap_ratio=0.60)
        notes = _dedup_adjacent_semitones(notes, onset_tol=0.06)
        notes = _cap_polyphony(notes, max_voices=3)
        return [n for n in notes if n.duration >= 0.065]

    # piano / keys
    notes = [n for n in raw_notes if 21 <= n.pitch <= 108 and n.velocity >= 28 and n.duration >= 0.06]
    notes = _filter_by_stem_rms(notes, times, dbs, db_gate=-46.0)
    notes = _merge_same_pitch_gaps(notes, max_gap=0.04)
    notes = _suppress_overtones(notes, intervals=(12, 24), vel_ratio=0.72, min_overlap_ratio=0.75)
    notes = _cap_polyphony(notes, max_voices=4)
    return notes


def _transcribe_basic_pitch_onnx(wav_path: Path, stem: StemName) -> list[NoteEvent]:
    """Run Spotify Basic Pitch (ONNX Runtime, zero TensorFlow) with per-instrument frequency bounds."""
    logging.getLogger().setLevel(logging.ERROR)
    from basic_pitch.inference import predict as bp_predict

    cfg_map: dict[str, dict[str, float]] = {
        "vocals": {"min_f": 100.0, "max_f": 1150.0, "onset": 0.46, "frame": 0.30, "min_ms": 80.0},
        "guitar": {"min_f": 75.0, "max_f": 1350.0, "onset": 0.52, "frame": 0.36, "min_ms": 85.0},
        "bass": {"min_f": 32.0, "max_f": 300.0, "onset": 0.48, "frame": 0.30, "min_ms": 75.0},
        "piano": {"min_f": 27.5, "max_f": 4200.0, "onset": 0.50, "frame": 0.32, "min_ms": 70.0},
    }
    cfg = cfg_map[stem]
    _, _, events = bp_predict(
        wav_path,
        onset_threshold=cfg["onset"],
        frame_threshold=cfg["frame"],
        minimum_frequency=cfg["min_f"],
        maximum_frequency=cfg["max_f"],
        minimum_note_length=cfg["min_ms"],
    )
    out = [
        NoteEvent(
            start=float(s),
            end=float(e),
            pitch=int(p),
            velocity=max(1, min(127, int(round(float(amp) * 127.0)))),
        )
        for s, e, p, amp, *_ in events
    ]
    out.sort(key=lambda x: (x.start, x.pitch))
    return out


def _normalize_gm_drum_pitch(pitch: int) -> int:
    """Map raw GM drum pitches cleanly into standard 6-piece kit notes."""
    if pitch in (35, 36):
        return 36  # Bass Drum / Kick
    if pitch in (37, 38, 39, 40):
        return 38  # Snare / Rimshot
    if pitch in (41, 43, 45, 47, 48, 50):
        return 47  # Tom
    if pitch in (42, 44, 46):
        return 42  # Hi-Hat
    if pitch in (49, 52, 55, 57):
        return 49  # Crash
    if pitch in (51, 53, 59):
        return 51  # Ride
    return pitch


def drum_pitch_to_lane(pitch: int) -> tuple[int, bool]:
    """Map GM drum MIDI note -> (sublane_idx 0=Cymbal/Hat,1=Tom,2=Snare,3=Kick, is_accent_crash)."""
    p = _normalize_gm_drum_pitch(pitch)
    if p == 36:
        return 3, False
    if p == 38:
        return 2, False
    if p == 47:
        return 1, False
    if p == 49:
        return 0, True
    return 0, False


def _transcribe_drums_adtof(wav_path: Path, stem_mono: np.ndarray, sr: int, device: str) -> list[NoteEvent]:
    """Run ADTOF-pytorch neural drum transcription and apply silence gating."""
    import adtof_pytorch

    tmp_mid = wav_path.parent / "_adtof_tmp.mid"
    try:
        adtof_pytorch.transcribe_to_midi(wav_path, tmp_mid, device=device)
        pm = pretty_midi.PrettyMIDI(str(tmp_mid))
    finally:
        tmp_mid.unlink(missing_ok=True)

    raw: list[NoteEvent] = []
    for inst in pm.instruments:
        for n in inst.notes:
            norm_p = _normalize_gm_drum_pitch(int(n.pitch))
            raw.append(
                NoteEvent(
                    start=float(n.start),
                    end=max(float(n.start) + 0.06, float(n.end)),
                    pitch=norm_p,
                    velocity=max(40, min(127, int(n.velocity))),
                )
            )
    raw.sort(key=lambda x: (x.start, x.pitch))
    times, dbs = _stem_rms_envelope(stem_mono, sr)
    return _filter_by_stem_rms(raw, times, dbs, db_gate=-44.0, is_drum=True)


def _write_single_track_midi(
    notes: list[NoteEvent],
    out_mid: Path,
    stem: str,
    bpm: float = 120.0,
) -> Path:
    pm = pretty_midi.PrettyMIDI(initial_tempo=bpm)
    is_drum = stem == "drums"
    program = 0 if is_drum else GM_PROGRAMS.get(stem, 0)
    inst = pretty_midi.Instrument(program=program, is_drum=is_drum, name=stem)
    for n in notes:
        inst.notes.append(
            pretty_midi.Note(
                velocity=max(1, min(127, n.velocity)),
                pitch=max(0, min(127, n.pitch)),
                start=max(0.0, n.start),
                end=max(n.start + 0.03, n.end),
            )
        )
    pm.instruments.append(inst)
    out_mid.parent.mkdir(parents=True, exist_ok=True)
    pm.write(str(out_mid))
    return out_mid


def read_midi_notes(mid_path: Path, is_drum_hint: bool = False) -> list[NoteEvent]:
    """Read notes from any standard .mid file (auto-generated or user/DAW override)."""
    pm = pretty_midi.PrettyMIDI(str(mid_path))
    notes: list[NoteEvent] = []
    # Prefer matching drum/non-drum instruments if multi-track file is dropped as override
    matching = [inst for inst in pm.instruments if inst.is_drum == is_drum_hint]
    chosen = matching if matching else pm.instruments
    for inst in chosen:
        for n in inst.notes:
            notes.append(
                NoteEvent(
                    start=float(n.start),
                    end=float(n.end),
                    pitch=int(n.pitch),
                    velocity=max(1, min(127, int(n.velocity))),
                )
            )
    notes.sort(key=lambda x: (x.start, x.pitch))
    return notes


def build_unified_score(song_dir: Path, bpm: float = 120.0) -> dict[str, Any]:
    """Merge `midi/overrides/<stem>.mid` (priority) over `midi/auto/<stem>.mid` into score.json + full_band.mid."""
    validate_grid(bpm)
    midi_dir = song_dir / "midi"
    auto_dir = midi_dir / "auto"
    ov_dir = midi_dir / "overrides"
    ov_dir.mkdir(parents=True, exist_ok=True)

    readme_hint = ov_dir / "README.txt"
    if not readme_hint.exists():
        readme_hint.write_text(
            "Drop any curated or downloaded MIDI file here to override AI transcription for that track:\n"
            "  vocals.mid / guitar.mid / bass.mid / drums.mid / piano.mid\n"
            "Then re-run `music-analyze transcribe <song_dir> --rebuild-only` or `export-html <song_dir>`.\n",
            encoding="utf-8",
        )

    full_pm = pretty_midi.PrettyMIDI(initial_tempo=bpm)
    tracks_json: dict[str, Any] = {}

    for stem in ALL_SCORE_STEMS:
        ov_path = ov_dir / f"{stem}.mid"
        auto_path = auto_dir / f"{stem}.mid"
        if ov_path.is_file():
            src_path = ov_path
            source_kind = "override"
        elif auto_path.is_file():
            src_path = auto_path
            source_kind = "auto"
        else:
            continue

        is_drum = stem == "drums"
        notes = read_midi_notes(src_path, is_drum_hint=is_drum)

        inst = pretty_midi.Instrument(
            program=0 if is_drum else GM_PROGRAMS.get(stem, 0),
            is_drum=is_drum,
            name=f"{stem} ({source_kind})",
        )
        for n in notes:
            inst.notes.append(
                pretty_midi.Note(
                    velocity=max(1, min(127, n.velocity)),
                    pitch=max(0, min(127, n.pitch)),
                    start=max(0.0, n.start),
                    end=max(n.start + 0.03, n.end),
                )
            )
        full_pm.instruments.append(inst)

        if is_drum:
            hits_payload = []
            for n in notes:
                lane_idx, is_crash = drum_pitch_to_lane(n.pitch)
                inten = round(min(1.0, max(0.35, n.velocity / 127.0)), 2)
                if is_crash:
                    inten = 1.0
                hits_payload.append([round(n.start, 3), lane_idx, inten, int(n.pitch)])
            tracks_json[stem] = {
                "source": source_kind,
                "midiFile": str(src_path.relative_to(song_dir)).replace("\\", "/"),
                "count": len(hits_payload),
                "hits": hits_payload,
            }
        else:
            pitches = [n.pitch for n in notes]
            notes_payload = [
                [round(n.start, 3), round(n.end, 3), int(n.pitch), round(max(0.25, n.velocity / 127.0), 2)]
                for n in notes
            ]
            tracks_json[stem] = {
                "source": source_kind,
                "midiFile": str(src_path.relative_to(song_dir)).replace("\\", "/"),
                "count": len(notes_payload),
                "minMidi": int(np.percentile(pitches, 2)) - 2 if pitches else 40,
                "maxMidi": int(np.percentile(pitches, 98)) + 2 if pitches else 76,
                "notes": notes_payload,
            }

    if not any(track.get("count", 0) > 0 for track in tracks_json.values()):
        raise ValueError(f"No MIDI note events found in {auto_dir} or {ov_dir}; score was not written.")

    full_mid_path = midi_dir / "full_band.mid"
    full_pm.write(str(full_mid_path))
    score_data = {
        "schemaVersion": "1.0.0",
        "bpm": bpm,
        "fullBandMidi": "midi/full_band.mid",
        "tracks": tracks_json,
        "overrideHashes": _override_hashes(song_dir),
    }
    score_path = midi_dir / "score.json"
    score_path.write_text(json.dumps(score_data, ensure_ascii=False, indent=2), encoding="utf-8")
    return score_data


def _synth_notes_for_audition(notes: list[NoteEvent], duration_sec: float, sr: int = 22050, is_drum: bool = False) -> np.ndarray:
    y = np.zeros(int(np.ceil(duration_sec * sr)), dtype=np.float32)
    for n in notes:
        i0 = int(max(0, round(n.start * sr)))
        if i0 >= len(y):
            continue
        gain = (n.velocity / 127.0) * 0.28
        if is_drum:
            n_len = min(len(y) - i0, int(0.11 * sr))
            if n_len < 16:
                continue
            t = np.arange(n_len) / sr
            p = _normalize_gm_drum_pitch(n.pitch)
            if p == 36:
                freq = 120.0 * np.exp(-t * 28.0) + 48.0
                sig = np.sin(2 * np.pi * np.cumsum(freq) / sr) * np.exp(-t * 18.0) * 1.4
            elif p == 38:
                rng = np.random.default_rng(i0)
                sig = (0.4 * np.sin(2 * np.pi * 195 * t) + 0.6 * rng.standard_normal(n_len)) * np.exp(-t * 26.0)
            elif p == 47:
                sig = np.sin(2 * np.pi * 170 * t) * np.exp(-t * 16.0)
            elif p == 49:
                rng = np.random.default_rng(i0)
                sig = rng.standard_normal(n_len) * np.exp(-t * 14.0) * 0.85
            else:
                rng = np.random.default_rng(i0)
                sig = rng.standard_normal(n_len) * np.exp(-t * 48.0) * 0.65
            y[i0 : i0 + n_len] += (sig * gain).astype(np.float32)
        else:
            d = max(0.04, min(2.5, n.duration))
            n_len = min(len(y) - i0, int(round(d * sr)))
            if n_len < 16:
                continue
            t = np.arange(n_len) / sr
            f = librosa.midi_to_hz(n.pitch)
            env = np.minimum(1.0, t / 0.008) * np.exp(-t * 2.1)
            fade = min(n_len, int(0.015 * sr))
            env[-fade:] *= np.linspace(1.0, 0.0, fade)
            sig = (0.75 * np.sin(2 * np.pi * f * t) + 0.25 * np.sin(4 * np.pi * f * t)) * env
            y[i0 : i0 + n_len] += (sig * gain).astype(np.float32)
    peak = float(np.max(np.abs(y)))
    if peak > 0.9:
        y = y / peak * 0.9
    return y


def export_audition_mp3s(song_dir: Path, score_data: dict[str, Any]) -> list[Path]:
    """Export compact L/R stereo MP3 auditions (Left=real stem, Right=MIDI synth) for ears-on QA."""
    stems_dir = song_dir / "stems"
    out_dir = song_dir / "midi" / "auditions"
    out_dir.mkdir(parents=True, exist_ok=True)
    ff = get_ffmpeg_exe()
    sr = 22050
    written: list[Path] = []

    for stem, info in score_data.get("tracks", {}).items():
        wav_path = stems_dir / f"{stem}.wav"
        mid_path = song_dir / info["midiFile"]
        if not wav_path.is_file() or not mid_path.is_file():
            continue
        arr, _ = load_audio(wav_path, target_sr=sr, stereo=False)
        orig = arr[0]
        dur = len(orig) / sr
        is_drum = stem == "drums"
        notes = read_midi_notes(mid_path, is_drum_hint=is_drum)
        synth = _synth_notes_for_audition(notes, dur, sr=sr, is_drum=is_drum)
        n = min(len(orig), len(synth))
        peak = float(np.max(np.abs(orig[:n]))) or 1.0
        st = np.stack([orig[:n] / peak * 0.75, synth[:n]], axis=1)

        out_mp3 = out_dir / f"audition_{stem}.mp3"
        tmp_wav = out_mp3.with_suffix(".wav")
        sf.write(str(tmp_wav), st, sr)
        subprocess.run(
            [ff, "-y", "-i", str(tmp_wav), "-b:a", "96k", str(out_mp3)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        tmp_wav.unlink(missing_ok=True)
        written.append(out_mp3)

    return written


def import_track_override(song_dir: Path, stem: str, midi_path: Path, bpm: float | None = None) -> dict[str, Any]:
    """Copy a user-curated .mid into `midi/overrides/<stem>.mid` and rebuild unified score.json + full_band.mid."""
    if stem not in ALL_SCORE_STEMS:
        raise ValueError(f"Unsupported track '{stem}'. Choose from: {', '.join(ALL_SCORE_STEMS)}")
    if not midi_path.is_file():
        raise FileNotFoundError(f"MIDI file not found: {midi_path}")
    if midi_path.stat().st_size == 0:
        raise ValueError(f"MIDI file is empty: {midi_path}")
    try:
        incoming_notes = read_midi_notes(midi_path, is_drum_hint=(stem == "drums"))
    except Exception as exc:
        raise ValueError(f"Could not read MIDI file {midi_path}: {exc}") from exc
    if not incoming_notes:
        raise ValueError(f"MIDI file contains no usable notes for track '{stem}': {midi_path}")
    resolved_bpm = bpm if bpm is not None else _detect_song_bpm(song_dir)
    validate_grid(resolved_bpm)
    ov_dir = song_dir / "midi" / "overrides"
    target = ov_dir / f"{stem}.mid"
    ov_dir.mkdir(parents=True, exist_ok=True)
    try:
        with midi_path.open("rb") as src, target.open("xb") as dst:
            shutil.copyfileobj(src, dst)
    except FileExistsError as exc:
        if _file_sha256(target) != _file_sha256(midi_path):
            raise FileExistsError(f"Refusing to replace existing curated override: {target}") from exc
    return build_unified_score(song_dir, bpm=resolved_bpm)


def _file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _override_hashes(song_dir: Path) -> dict[str, str]:
    return {p.name: _file_sha256(p) for p in (song_dir / "midi/overrides").glob("*.mid") if p.is_file()}


def load_current_score(song_dir: Path) -> dict[str, Any]:
    """Reuse existing MIDI before inference and refresh changed overrides."""
    score_path = song_dir / "midi" / "score.json"
    if not score_path.is_file():
        midi_dir = song_dir / "midi"
        if any(p.is_file() for subdir in ("auto", "overrides") for p in (midi_dir / subdir).glob("*.mid")):
            return build_unified_score(song_dir, bpm=_detect_song_bpm(song_dir))
        return transcribe_song_stems(song_dir, engine="hybrid")
    score_data = json.loads(score_path.read_text(encoding="utf-8"))
    if score_needs_rebuild(song_dir, score_data):
        return build_unified_score(song_dir, bpm=float(score_data.get("bpm", 120.0)))
    return score_data


def score_needs_rebuild(song_dir: Path, score_data: dict[str, Any]) -> bool:
    """Return whether override files differ from the score's recorded snapshot."""
    current = _override_hashes(song_dir)
    if "overrideHashes" not in score_data:
        return bool(current) or any(t.get("source") == "override" for t in score_data.get("tracks", {}).values())
    return score_data["overrideHashes"] != current


def _detect_song_bpm(song_dir: Path) -> float:
    for name, key in (("midi/score.json", "bpm"), ("metrics.json", "bpmUsed"),
                      ("style_a_cues.json", "bpm"), ("metrics.json", "bpmRefined"), ("project.json", "bpm")):
        path = song_dir / name
        if not path.is_file():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        value = data.get("meta", data).get(key)
        if value is not None:
            bpm = float(value)
            validate_grid(bpm)
            return bpm
    return 120.0


def transcribe_song_stems(
    song_dir: Path,
    engine: str = "hybrid",
    bpm: float | None = None,
    device: str | None = None,
    rebuild_only: bool = False,
    export_auditions: bool = False,
) -> dict[str, Any]:
    """Transcribe all active Demucs stems into clean per-track MIDI files + unified score.json."""
    stems_dir = song_dir / "stems"
    if not stems_dir.is_dir():
        raise FileNotFoundError(f"Expected separated stems in {stems_dir}. Run `separate` first.")

    resolved_bpm = bpm if bpm is not None else _detect_song_bpm(song_dir)
    validate_grid(resolved_bpm)
    resolved_device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    if not rebuild_only:
        auto_dir = song_dir / "midi" / "auto"
        auto_dir.mkdir(parents=True, exist_ok=True)

        if engine == "yourmt3":
            import mt3_infer

            ymt = mt3_infer.load_model("yourmt3", device=resolved_device, auto_download=True)
            for stem in ALL_SCORE_STEMS:
                wav_path = stems_dir / f"{stem}.wav"
                if not wav_path.is_file():
                    continue
                arr22, _ = load_audio(wav_path, target_sr=22050, stereo=False)
                mono22 = arr22[0]
                if rms_dbfs(mono22) <= -55.0:
                    continue
                mono16 = librosa.resample(mono22, orig_sr=22050, target_sr=16000)
                mf = ymt.transcribe(mono16, sr=16000)
                tmp_mid = auto_dir / f"_{stem}_ymt.mid"
                mf.save(str(tmp_mid))
                raw_notes = read_midi_notes(tmp_mid, is_drum_hint=(stem == "drums"))
                tmp_mid.unlink(missing_ok=True)
                if stem == "drums":
                    times, dbs = _stem_rms_envelope(mono22, 22050)
                    norm_d = [NoteEvent(n.start, n.end, _normalize_gm_drum_pitch(n.pitch), n.velocity) for n in raw_notes]
                    clean = _filter_by_stem_rms(norm_d, times, dbs, db_gate=-44.0, is_drum=True)
                else:
                    clean = _clean_pitched_notes(stem, raw_notes, mono22, 22050)
                _write_single_track_midi(clean, auto_dir / f"{stem}.mid", stem=stem, bpm=resolved_bpm)
        else:
            # Default proven `hybrid` engine: Basic Pitch (ONNX) + ADTOF-pytorch neural drums
            for stem in PITCHED_STEMS:
                wav_path = stems_dir / f"{stem}.wav"
                if not wav_path.is_file():
                    continue
                arr22, _ = load_audio(wav_path, target_sr=22050, stereo=False)
                mono22 = arr22[0]
                if rms_dbfs(mono22) <= -55.0:
                    continue
                raw_notes = _transcribe_basic_pitch_onnx(wav_path, stem)
                clean = _clean_pitched_notes(stem, raw_notes, mono22, 22050)
                _write_single_track_midi(clean, auto_dir / f"{stem}.mid", stem=stem, bpm=resolved_bpm)

            drums_wav = stems_dir / "drums.wav"
            if drums_wav.is_file():
                arr22, _ = load_audio(drums_wav, target_sr=22050, stereo=False)
                mono22 = arr22[0]
                if rms_dbfs(mono22) > -55.0:
                    clean_drums = _transcribe_drums_adtof(drums_wav, mono22, 22050, device=resolved_device)
                    _write_single_track_midi(clean_drums, auto_dir / "drums.mid", stem="drums", bpm=resolved_bpm)

    score_data = build_unified_score(song_dir, bpm=resolved_bpm)
    if export_auditions:
        export_audition_mp3s(song_dir, score_data)
    return score_data
