"""GPU-accelerated Demucs 6-stem separation with direct soundfile I/O.

Uses Demucs Python API directly (avoiding torchaudio.save backend issues on Windows)
and exports Premiere-native 48kHz 24-bit WAV stems + aligned mix_48k.wav.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from demucs.apply import apply_model
from demucs.pretrained import get_model

from .audio_io import PREMIERE_SR, load_audio, resample_audio, save_wav
from .schema import StemName

SUPPORTED_STEMS: tuple[StemName, ...] = ("vocals", "drums", "bass", "guitar", "piano", "other")


def select_device(prefer_gpu: bool = True) -> str:
    if prefer_gpu and torch.cuda.is_available():
        return "cuda"
    if prefer_gpu and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def separate_stems(
    audio_path: Path,
    out_dir: Path,
    model_name: str = "htdemucs_6s",
    device: str | None = None,
    shifts: int = 1,
    overlap: float = 0.25,
    export_sr: int = PREMIERE_SR,
) -> dict[str, Path]:
    """Separate audio into stems (default htdemucs_6s: vocals/drums/bass/guitar/piano/other)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = device or select_device(prefer_gpu=True)

    model = get_model(model_name)
    model.to(dev)
    model.eval()

    model_sr = int(model.samplerate)
    audio, _ = load_audio(audio_path, target_sr=model_sr, stereo=True)

    # Save aligned Premiere-native full mix first
    mix_export = resample_audio(audio, model_sr, export_sr)
    mix_path = save_wav(out_dir / "mix_48k.wav", mix_export, sr=export_sr)

    wav_tensor = torch.from_numpy(audio).unsqueeze(0).to(dev)
    ref = wav_tensor.mean(0)
    mean = ref.mean()
    std = ref.std().clamp(min=1e-8)
    wav_norm = (wav_tensor - mean) / std

    with torch.no_grad():
        sources = apply_model(
            model,
            wav_norm,
            device=dev,
            shifts=shifts,
            split=True,
            overlap=overlap,
            progress=True,
        )[0]

    sources = sources * std + mean
    sources_np = sources.detach().cpu().numpy()

    outputs: dict[str, Path] = {"fullMix": mix_path}
    for idx, name in enumerate(model.sources):
        stem_audio = resample_audio(sources_np[idx], model_sr, export_sr)
        stem_path = save_wav(out_dir / f"{name}.wav", stem_audio, sr=export_sr)
        outputs[str(name)] = stem_path

    if dev == "cuda":
        torch.cuda.empty_cache()

    return outputs
