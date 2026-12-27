"""Audio excerpt isolation, Solo/Mute remixing, and pitch-preserving slow-down export (48kHz WAV for Premiere Pro)."""

from __future__ import annotations

from pathlib import Path

import librosa
import numpy as np

from .audio_io import PREMIERE_SR, load_audio, save_wav
from .schema import AudioExcerpt, StemName

ALL_STEMS: tuple[StemName, ...] = ("vocals", "drums", "bass", "guitar", "piano", "other")


def apply_fade(audio: np.ndarray, sr: int, fade_sec: float = 0.03) -> np.ndarray:
    n_fade = min(int(sr * fade_sec), audio.shape[-1] // 4)
    if n_fade <= 1:
        return audio
    ramp = np.linspace(0.0, 1.0, n_fade, dtype=np.float32)
    out = audio.copy()
    out[..., :n_fade] *= ramp
    out[..., -n_fade:] *= ramp[::-1]
    return out


def time_stretch_stereo(audio: np.ndarray, rate: float) -> np.ndarray:
    """Pitch-preserving time stretch for (2, samples) array; rate < 1.0 slows down."""
    if abs(rate - 1.0) < 1e-3:
        return audio
    channels = [librosa.effects.time_stretch(audio[c], rate=rate) for c in range(audio.shape[0])]
    min_len = min(len(ch) for ch in channels)
    return np.stack([ch[:min_len] for ch in channels], axis=0).astype(np.float32)


def render_excerpt(
    song_dir: Path,
    excerpt: AudioExcerpt,
    out_dir: Path,
    sr: int = PREMIERE_SR,
) -> Path:
    """Mix selected stems (solo/mute/backgroundGain), slice [start, end], optionally slow down, and write 48kHz WAV."""
    stems_dir = song_dir / "stems"
    available: dict[StemName, Path] = {
        s: stems_dir / f"{s}.wav" for s in ALL_STEMS if (stems_dir / f"{s}.wav").is_file()
    }
    if not available:
        raise FileNotFoundError(f"No separated stems found under {stems_dir}. Run `music-analyze separate` first.")

    start_idx = max(0, int(round(excerpt.sourceStartSec * sr)))
    end_idx = max(start_idx + 1, int(round(excerpt.sourceEndSec * sr)))
    mix: np.ndarray | None = None

    for stem_name, path in available.items():
        if excerpt.solo:
            gain = 1.0 if stem_name in excerpt.solo else excerpt.backgroundGain
        elif stem_name in excerpt.mute:
            gain = excerpt.backgroundGain
        else:
            gain = 1.0

        if gain <= 0.0:
            continue

        audio, _ = load_audio(path, target_sr=sr, stereo=True)
        seg = audio[:, start_idx : min(end_idx, audio.shape[1])]
        if seg.shape[1] == 0:
            continue
        if mix is None:
            mix = seg * gain
        else:
            common = min(mix.shape[1], seg.shape[1])
            mix = mix[:, :common] + seg[:, :common] * gain

    if mix is None:
        raise ValueError(f"Excerpt '{excerpt.id}' resulted in silence (no matching stems or empty time range).")

    # Normalize gently if clipping
    peak = float(np.max(np.abs(mix)))
    if peak > 0.98:
        mix = mix * (0.98 / peak)

    mix = time_stretch_stereo(mix, excerpt.playbackRate)
    mix = apply_fade(mix, sr, fade_sec=0.04)

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = excerpt_output_path(excerpt, out_dir)
    return save_wav(out_path, mix, sr=sr)


def excerpt_output_path(excerpt: AudioExcerpt, out_dir: Path) -> Path:
    rate_tag = f"_{int(round(excerpt.playbackRate * 100))}pct" if abs(excerpt.playbackRate - 1.0) >= 1e-3 else ""
    return out_dir / f"{excerpt.id}{rate_tag}.wav"
