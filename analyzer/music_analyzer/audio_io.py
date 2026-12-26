"""Safe audio loading, resampling, and Premiere-native 48kHz WAV writing.

Uses soundfile directly for WAV/FLAC/OGG and falls back to imageio-ffmpeg's
bundled FFmpeg binary for MP3/M4A/AAC so the repo works cleanly on Windows
without requiring a system-wide FFmpeg installation.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from math import gcd
from pathlib import Path

import imageio_ffmpeg
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

PREMIERE_SR = 48000


def get_ffmpeg_exe() -> str:
    system_ffmpeg = shutil.which("ffmpeg")
    if system_ffmpeg:
        return system_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def resample_audio(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Resample (channels, samples) float32 array cleanly with polyphase filtering."""
    if orig_sr == target_sr:
        return audio.astype(np.float32, copy=False)
    g = gcd(orig_sr, target_sr)
    up = target_sr // g
    down = orig_sr // g
    resampled = resample_poly(audio, up, down, axis=-1)
    return resampled.astype(np.float32)


def load_audio(path: Path, target_sr: int | None = None, stereo: bool = True) -> tuple[np.ndarray, int]:
    """Load any audio file into float32 shape (channels, samples)."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Audio file not found: {path}")

    data: np.ndarray
    sr: int
    try:
        raw, sr = sf.read(str(path), always_2d=True, dtype="float32")
        data = raw.T  # (channels, samples)
    except Exception:
        ffmpeg = get_ffmpeg_exe()
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_wav = Path(tmpdir) / "decoded.wav"
            cmd = [
                ffmpeg,
                "-y",
                "-i",
                str(path),
                "-vn",
                "-acodec",
                "pcm_f32le",
                str(tmp_wav),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode != 0:
                raise RuntimeError(f"FFmpeg decode failed for {path}: {proc.stderr[-400:]}")
            raw, sr = sf.read(str(tmp_wav), always_2d=True, dtype="float32")
            data = raw.T

    if stereo:
        if data.shape[0] == 1:
            data = np.repeat(data, 2, axis=0)
        elif data.shape[0] > 2:
            data = data[:2, :]

    if target_sr is not None and sr != target_sr:
        data = resample_audio(data, sr, target_sr)
        sr = target_sr

    return data.astype(np.float32, copy=False), sr


def save_wav(path: Path, audio: np.ndarray, sr: int = PREMIERE_SR, subtype: str = "PCM_24") -> Path:
    """Save (channels, samples) or (samples,) array as WAV using soundfile."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if audio.ndim == 2:
        out = np.clip(audio.T, -1.0, 1.0)
    else:
        out = np.clip(audio, -1.0, 1.0)
    sf.write(str(path), out, sr, subtype=subtype)
    return path
