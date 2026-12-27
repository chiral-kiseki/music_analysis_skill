"""Typer CLI entrypoint (`music-analyze`) for the music analysis pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import typer
from rich.console import Console
from rich.table import Table

from .audio_io import PREMIERE_SR, get_ffmpeg_exe, save_wav
from .checks import check_delivery
from .clips import excerpt_output_path, render_excerpt
from .features import analyze_song_directory, import_midi_notes
from .html_preview import build_html_preview
from .metrics import compute_song_metrics, export_listening_previews
from .schema import (
    AudioAssets,
    AudioCue,
    AudioExcerpt,
    BarStemEnergy,
    ChordItem,
    CommentaryItem,
    DrumHitEvent,
    LyricLine,
    RhythmPatternBlock,
    SongMeta,
    SongProject,
    SongSection,
    StaffNoteEvent,
)
from .srt import export_commentary_srt, export_lyrics_srt, import_lyrics_srt
from .stems import separate_stems
from .transcribe import import_track_override, transcribe_song_stems

app = typer.Typer(help="Music analysis & Premiere/Remotion data pipeline CLI.")
console = Console()


@app.command()
def check(
    song_dir: Path = typer.Argument(..., exists=True, file_okay=False),
    stage: int = typer.Option(1, "--stage", min=1, max=3, help="1 script, 2 HTML, 3 pre-render project"),
) -> None:
    """Check files, timing, and consistency without modifying any song data."""
    review: list[str] = []
    try:
        issues = check_delivery(song_dir, stage, review=review)
    except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError) as exc:
        issues = [f"Invalid or incomplete input: {exc}"]
    for hint in review:
        typer.echo(f"Review: {hint}")
    if issues:
        for issue in issues:
            typer.echo(f"- {issue}", err=True)
        raise typer.Exit(1)
    typer.echo(f"Stage {stage} data checks passed. Listening and visual review remain separate.")


@app.command()
def doctor() -> None:
    """Verify Python, PyTorch CUDA GPU, Demucs, librosa, and bundled FFmpeg availability."""
    table = Table(title="music-analyze environment check")
    table.add_column("Component", style="cyan")
    table.add_column("Status", style="green")
    table.add_row("PyTorch", torch.__version__)
    cuda_ok = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if cuda_ok else "CPU only"
    table.add_row("CUDA GPU", f"{'READY' if cuda_ok else 'UNAVAILABLE'} ({gpu_name})")
    table.add_row("FFmpeg", get_ffmpeg_exe())
    import demucs
    import librosa

    table.add_row("Demucs", getattr(demucs, "__version__", "installed"))
    table.add_row("librosa", librosa.__version__)
    console.print(table)


@app.command()
def separate(
    song_dir: Path = typer.Argument(..., help="Song directory (e.g. songs/my_song)"),
    audio: Optional[Path] = typer.Option(None, "--audio", help="Explicit raw audio path (defaults to first file in raw/)"),
    model: str = typer.Option("htdemucs_6s", "--model", help="Demucs model name (htdemucs_6s for 6 stems)"),
    device: Optional[str] = typer.Option(None, "--device", help="Force device: cuda / cpu"),
    shifts: int = typer.Option(1, "--shifts", help="Demucs equivariance shifts (higher=slower, slightly cleaner)"),
) -> None:
    """Run GPU-accelerated 6-stem Demucs separation into 48kHz WAVs."""
    if audio is None:
        raw_dir = song_dir / "raw"
        candidates = sorted(p for p in raw_dir.glob("*") if p.is_file()) if raw_dir.is_dir() else []
        if not candidates:
            raise typer.BadParameter(f"No audio files found in {raw_dir}. Pass --audio or place audio into raw/.")
        audio = candidates[0]

    console.print(f"[bold cyan]Separating[/] {audio.name} with [green]{model}[/] ...")
    outputs = separate_stems(audio, song_dir / "stems", model_name=model, device=device, shifts=shifts)
    for name, path in outputs.items():
        console.print(f"  [green]OK[/] {name:8s} -> {path}")


@app.command()
def analyze(
    song_dir: Path = typer.Argument(..., help="Song directory (e.g. songs/my_song)"),
    title: str = typer.Option("", "--title", help="Display title"),
    artist: str = typer.Option("", "--artist", help="Artist / band"),
    bpm: Optional[float] = typer.Option(None, "--bpm", help="Override detected BPM"),
    beat_offset: Optional[float] = typer.Option(None, "--beat-offset", help="First downbeat in seconds"),
    key: Optional[str] = typer.Option(None, "--key", help="Override detected key (e.g. 'E major')"),
    overwrite_project: bool = typer.Option(
        False,
        "--overwrite-project",
        help="Replace curated project.json only when explicitly requested.",
    ),
) -> None:
    """Extract BPM, key, 16th-note drum grid, melody notes, and per-bar stem loudness."""
    slug = song_dir.name
    project = analyze_song_directory(
        song_dir=song_dir,
        slug=slug,
        title=title or slug,
        artist=artist,
        bpm_override=bpm,
        beat_offset_override=beat_offset,
        key_override=key,
    )
    auto_path = song_dir / "analysis.auto.json"
    auto_path.write_text(project.model_dump_json(indent=2), encoding="utf-8")
    console.print(f"[green]Wrote auto analysis:[/] {auto_path}")

    proj_path = song_dir / "project.json"
    if not proj_path.exists() or overwrite_project:
        proj_path.write_text(project.model_dump_json(indent=2), encoding="utf-8")
        console.print(f"[green]Initialized curated project:[/] {proj_path}")
    else:
        console.print(f"[yellow]Kept existing curated project untouched:[/] {proj_path}")


@app.command("extract-clips")
def extract_clips(
    song_dir: Path = typer.Argument(..., help="Song directory containing project.json and stems/"),
    out_dir: Optional[Path] = typer.Option(None, "--out-dir", help="Output folder (defaults to <song_dir>/clips)"),
) -> None:
    """Render all audio.excerpts (Solo/Mute/slow-mo) into 48kHz WAV clips for Premiere Pro."""
    proj_path = song_dir / "project.json"
    project = SongProject.model_validate_json(proj_path.read_text(encoding="utf-8"))
    target_dir = out_dir or (song_dir / "clips")
    if not project.audio.excerpts:
        console.print("[yellow]No audio.excerpts defined in project.json.[/]")
        return
    targets = [excerpt_output_path(ex, target_dir) for ex in project.audio.excerpts]
    conflicts = [path for path in targets if path.exists()]
    if len(set(targets)) != len(targets):
        raise ValueError("Multiple excerpts resolve to the same output file. Give each excerpt a unique id or playback rate.")
    if conflicts:
        raise FileExistsError(
            f"Export target already exists: {conflicts[0]}. Choose a new version directory with --out-dir."
        )
    for ex in project.audio.excerpts:
        written = render_excerpt(song_dir, ex, target_dir)
        console.print(f"  [green]CLIP[/] {ex.id} -> {written}")


@app.command("export-srt")
def export_srt_cmd(
    song_dir: Path = typer.Argument(..., help="Song directory containing project.json"),
    out_dir: Optional[Path] = typer.Option(None, "--out-dir", help="Output folder (defaults to <song_dir>/subtitles)"),
) -> None:
    """Export lyrics.srt and commentary.srt for Jianying (剪映) and Premiere Pro."""
    proj_path = song_dir / "project.json"
    project = SongProject.model_validate_json(proj_path.read_text(encoding="utf-8"))
    sub_dir = out_dir or (song_dir / "subtitles")
    targets = []
    if project.lyrics:
        targets.append(sub_dir / "lyrics.srt")
    if project.commentary:
        targets.append(sub_dir / "commentary.srt")
    conflicts = [path for path in targets if path.exists()]
    if conflicts:
        raise FileExistsError(
            f"Export target already exists: {conflicts[0]}. Choose a new version directory with --out-dir."
        )
    if project.lyrics:
        p = export_lyrics_srt(project.lyrics, sub_dir / "lyrics.srt")
        console.print(f"[green]Exported lyrics SRT:[/] {p}")
    if project.commentary:
        p = export_commentary_srt(project.commentary, sub_dir / "commentary.srt")
        console.print(f"[green]Exported commentary SRT:[/] {p}")


@app.command("import-srt")
def import_srt_cmd(
    song_dir: Path = typer.Argument(..., help="Song directory containing project.json"),
    srt_path: Path = typer.Argument(..., help="Edited SRT file from Jianying or Premiere"),
) -> None:
    """Import an edited lyrics SRT back into project.json."""
    proj_path = song_dir / "project.json"
    project = SongProject.model_validate_json(proj_path.read_text(encoding="utf-8"))
    project.lyrics = import_lyrics_srt(srt_path)
    proj_path.write_text(project.model_dump_json(indent=2), encoding="utf-8")
    console.print(f"[green]Imported {len(project.lyrics)} lyric lines into[/] {proj_path}")


@app.command("import-midi")
def import_midi_cmd(
    song_dir: Path = typer.Argument(..., help="Song directory containing project.json"),
    midi_path: Path = typer.Argument(..., help="MIDI file (.mid) for high-accuracy staff notes"),
    track: str = typer.Option("melody", "--track", help="Target track label: melody/piano_rh/piano_lh/bass/guitar"),
    replace: bool = typer.Option(True, "--replace/--append", help="Replace existing staffEvents for this track"),
) -> None:
    """Import curated MIDI notes into project.json for exact 5-line staff rendering."""
    proj_path = song_dir / "project.json"
    project = SongProject.model_validate_json(proj_path.read_text(encoding="utf-8"))
    imported = import_midi_notes(
        midi_path=midi_path,
        bpm=project.meta.bpm,
        beat_offset=project.meta.beatOffsetSec,
        beats_per_bar=project.meta.timeSignature[0],
        track_label=track,
    )
    if replace:
        project.staffEvents = [e for e in project.staffEvents if e.track != track] + imported
    else:
        project.staffEvents.extend(imported)
    project.staffEvents.sort(key=lambda e: (e.startSec, e.midi))
    proj_path.write_text(project.model_dump_json(indent=2), encoding="utf-8")
    console.print(f"[green]Imported {len(imported)} MIDI note events into[/] {proj_path}")


@app.command("metrics")
def metrics_cmd(
    song_dir: Path = typer.Argument(..., help="Song directory containing stems/"),
    bpm: Optional[float] = typer.Option(None, "--bpm", help="Optional verified BPM override"),
    beat_offset: Optional[float] = typer.Option(None, "--beat-offset", help="First downbeat in seconds"),
    key: Optional[str] = typer.Option(None, "--key", help="Optional verified key override (e.g. 'E major')"),
    sections_json: Optional[Path] = typer.Option(
        None,
        "--sections-json",
        help="Optional JSON file containing [[label, startSec, endSec], ...] section windows",
    ),
    export_previews: bool = typer.Option(
        False,
        "--export-previews",
        help="Also export lightweight 96kbps MP3 stem previews under cache/previews/ for fast listening",
    ),
) -> None:
    """Compute research-backed MIR & popular-musicology metrics (Soundbox, Syncopation, Vocal Register, Farbood Tension)."""
    windows = None
    if sections_json is not None:
        if not sections_json.is_file():
            raise typer.BadParameter(f"Section windows not found: {sections_json}")
        raw_w = json.loads(sections_json.read_text(encoding="utf-8"))
        if not isinstance(raw_w, list) or not raw_w or not all(isinstance(w, list) and len(w) == 3 for w in raw_w):
            raise typer.BadParameter("Expected a nonempty list of [label, startSec, endSec] windows.")
        windows = [(str(item[0]), float(item[1]), float(item[2])) for item in raw_w]
    elif (song_dir / "project.json").is_file():
        proj = SongProject.model_validate_json((song_dir / "project.json").read_text(encoding="utf-8"))
        if proj.sections:
            windows = [(s.name, s.startSec, s.endSec) for s in proj.sections]

    console.print(f"[bold cyan]Computing MIR & musicology metrics[/] for [green]{song_dir.name}[/] ...")
    report = compute_song_metrics(
        song_dir=song_dir, bpm_override=bpm, key_override=key,
        windows=windows, beat_offset_override=beat_offset,
    )
    out_path = song_dir / "metrics.json"
    out_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")

    # Pretty console summary
    summary = Table(title=f"Technical Metrics Summary: {report.slug}")
    summary.add_column("Metric", style="cyan")
    summary.add_column("Measured Value", style="green")
    summary.add_row("Duration", f"{report.durationSec:.2f} s")
    summary.add_row("BPM (beat_track / refined)", f"{report.bpmBeatTrack} / {report.bpmRefined}")
    if report.bpmCandidates:
        summary.add_row("Check half / normal / double", " / ".join(f"{x:g}" for x in report.bpmCandidates))
    summary.add_row("Grid in use", f"{report.bpmUsed} BPM (offset {report.beatOffsetSec}s)")
    summary.add_row("Key Signature", f"{report.keySignature} (manual)" if key else
                    f"{report.keySignature} (CQT corr={report.keyCorrelation})")
    summary.add_row("Detected active stems", ", ".join(report.trueLineup) or "none")
    summary.add_row("Silent Stems (<-55 dBFS)", ", ".join(report.silentStems) or "none")
    summary.add_row("Dynamic Range (p95-p10)", f"{report.dynamicRangeDb} dB")
    console.print(summary)

    wtable = Table(title="Section Soundbox, Groove & Vocal Register")
    wtable.add_column("Section")
    wtable.add_column("Time")
    wtable.add_column("dBFS")
    wtable.add_column("Stems")
    wtable.add_column("Centroid")
    wtable.add_column("Side/Mid")
    wtable.add_column("Syncop")
    wtable.add_column("Offbeat%")
    wtable.add_column("Vocal Med(Span)")
    wtable.add_column("Tension Z")
    for w in report.windowMetrics:
        vstr = f"{w.vocalMedian} ({w.vocalSpanSemitones}st)" if w.vocalMedian else "-"
        wtable.add_row(
            w.label,
            f"{w.startSec:.1f}-{w.endSec:.1f}s",
            f"{w.mixRmsDbfs:.1f}",
            str(w.activeStemCount),
            f"{w.spectralCentroidHz:.0f}Hz",
            f"{w.stereoSideMidDb:+.1f}dB",
            f"{w.syncopationIndex:.2f}",
            f"{int(round(w.offbeatEnergyRatio * 100))}%",
            vstr,
            f"{w.farboodTensionZ:+.2f}",
        )
    console.print(wtable)
    console.print(f"[green]Wrote full metrics report:[/] {out_path}")

    if export_previews:
        previews = export_listening_previews(song_dir)
        console.print(f"[green]Exported {len(previews)} lightweight stem preview MP3(s)[/] under {song_dir / 'cache' / 'previews'}")


@app.command("transcribe")
def transcribe_cmd(
    song_dir: Path = typer.Argument(..., help="Song directory containing separated stems/"),
    engine: str = typer.Option("hybrid", "--engine", help="AMT engine: hybrid (Basic Pitch ONNX + ADTOF drums) or yourmt3"),
    bpm: Optional[float] = typer.Option(None, "--bpm", help="Override MIDI tempo metadata"),
    device: Optional[str] = typer.Option(None, "--device", help="Force device: cuda / cpu"),
    rebuild_only: bool = typer.Option(False, "--rebuild-only", help="Skip AI inference and rebuild score.json/full_band.mid from auto/ + overrides/"),
    export_auditions: bool = typer.Option(False, "--export-auditions", help="Export L/R stereo MP3 auditions (Left=real stem, Right=MIDI synth)"),
) -> None:
    """Transcribe separated stems into clean per-track MIDI files + unified score.json (respecting midi/overrides/)."""
    console.print(f"[bold cyan]Transcribing stems[/] for [green]{song_dir.name}[/] (engine={engine}) ...")
    score = transcribe_song_stems(
        song_dir=song_dir,
        engine=engine,
        bpm=bpm,
        device=device,
        rebuild_only=rebuild_only,
        export_auditions=export_auditions,
    )
    tbl = Table(title=f"Unified MIDI Score: {song_dir.name}")
    tbl.add_column("Track", style="cyan")
    tbl.add_column("Source", style="magenta")
    tbl.add_column("Events", style="green")
    tbl.add_column("MIDI File")
    for stem, info in score.get("tracks", {}).items():
        tbl.add_row(stem, info["source"], str(info["count"]), info["midiFile"])
    console.print(tbl)
    console.print(f"[bold green]Ready:[/] {song_dir / 'midi' / 'score.json'} & {song_dir / 'midi' / 'full_band.mid'}")
    if export_auditions:
        console.print(f"[green]Audition MP3s saved under:[/] {song_dir / 'midi' / 'auditions'}")


@app.command("import-track-midi")
def import_track_midi_cmd(
    song_dir: Path = typer.Argument(..., help="Song directory"),
    track: str = typer.Argument(..., help="Track name: vocals / guitar / bass / drums / piano"),
    midi_path: Path = typer.Argument(..., help="Path to user-curated or downloaded .mid file"),
    bpm: Optional[float] = typer.Option(None, "--bpm", help="Optional tempo metadata"),
) -> None:
    """Install a curated .mid override for one track and rebuild score.json + full_band.mid."""
    try:
        score = import_track_override(song_dir=song_dir, stem=track, midi_path=midi_path, bpm=bpm)
    except (OSError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    info = score["tracks"].get(track, {})
    console.print(f"[bold green]Installed override for {track}:[/] {info.get('count', 0)} events -> {info.get('midiFile', '')}")


@app.command("export-html")
def export_html_cmd(
    song_dir: Path = typer.Argument(..., help="Song directory containing stems/ and style_a_cues.json"),
    cues: Optional[Path] = typer.Option(None, "--cues", help="Path to Style-A cues JSON (defaults to <song_dir>/style_a_cues.json)"),
    out: Optional[Path] = typer.Option(None, "--out", help="Output HTML path (defaults to <song_dir>/preview.html)"),
) -> None:
    """Build a standalone 16:9 interactive HTML preview (Pure Black / Green Screen + real 10Hz Loudness/Soundbox/Stem meters)."""
    cues_path = cues or (song_dir / "style_a_cues.json")
    out_path = out or (song_dir / "preview.html")
    if not cues_path.is_file():
        raise typer.BadParameter(f"Cues JSON not found: {cues_path}")
    console.print(f"[bold cyan]Building 16:9 interactive HTML preview[/] from {cues_path} ...")
    written = build_html_preview(song_dir=song_dir, cues_path=cues_path, out_html=out_path)
    size_kb = written.stat().st_size / 1024
    console.print(f"[bold green]Ready:[/] {written} ({size_kb:.1f} KB)")


@app.command("create-demo")
def create_demo(
    out_dir: Path = typer.Option(Path("songs/_smoke_demo"), "--out-dir", help="Synthetic smoke-test directory"),
) -> None:
    """Generate a synthetic 8-second multi-stem demo song + project.json + SRT + slow clip for end-to-end verification."""
    sr = PREMIERE_SR
    bpm = 120.0
    beat_dur = 60.0 / bpm  # 0.5s
    bar_dur = beat_dur * 4  # 2.0s
    duration = 8.0  # 4 bars
    t = np.linspace(0, duration, int(sr * duration), endpoint=False, dtype=np.float32)

    # Synthesize simple musical stems (kick/snare/hat, bass, piano chords, vocal melody)
    drums = np.zeros_like(t)
    for beat_i in range(16):
        b_t = beat_i * beat_dur
        idx = int(b_t * sr)
        win = int(0.12 * sr)
        tt = np.linspace(0, 0.12, win, endpoint=False, dtype=np.float32)
        if beat_i % 2 == 0:  # kick
            env = np.exp(-tt * 28.0)
            freq = 120.0 * np.exp(-tt * 20.0) + 48.0
            drums[idx : idx + win] += 0.65 * env * np.sin(2 * np.pi * freq * tt)
        else:  # snare
            rng = np.random.default_rng(beat_i)
            env = np.exp(-tt * 30.0)
            drums[idx : idx + win] += 0.45 * env * rng.standard_normal(win).astype(np.float32)

    # Bass E2 -> F#2 -> G#2 -> A2
    bass_freqs = [82.41, 92.50, 103.83, 110.00]
    bass = np.zeros_like(t)
    for bar_i, f in enumerate(bass_freqs):
        s0, s1 = int(bar_i * bar_dur * sr), int((bar_i + 1) * bar_dur * sr)
        seg_t = t[s0:s1] - bar_i * bar_dur
        bass[s0:s1] = 0.35 * np.sin(2 * np.pi * f * seg_t) * np.exp(-seg_t * 0.6)

    # Melody arpeggio in E major: E4, G#4, B4, E5, D#5, B4, A4, G#4
    melody_notes_spec = [
        (0.0, 0.5, 64, "E4"),
        (0.5, 1.0, 68, "G#4"),
        (1.0, 1.5, 71, "B4"),
        (1.5, 2.0, 76, "E5"),
        (2.0, 2.5, 75, "D#5"),
        (2.5, 3.0, 71, "B4"),
        (3.0, 3.5, 69, "A4"),
        (3.5, 4.0, 68, "G#4"),
        (4.0, 4.5, 64, "E4"),
        (4.5, 5.0, 66, "F#4"),
        (5.0, 5.5, 68, "G#4"),
        (5.5, 6.0, 71, "B4"),
        (6.0, 6.5, 73, "C#5"),
        (6.5, 7.0, 71, "B4"),
        (7.0, 7.5, 68, "G#4"),
        (7.5, 8.0, 64, "E4"),
    ]
    piano = np.zeros_like(t)
    vocals = np.zeros_like(t)
    staff_events: list[StaffNoteEvent] = []
    for s_t, e_t, midi_n, pname in melody_notes_spec:
        freq = 440.0 * (2.0 ** ((midi_n - 69) / 12.0))
        i0, i1 = int(s_t * sr), int(e_t * sr)
        seg = np.linspace(0, e_t - s_t, i1 - i0, endpoint=False, dtype=np.float32)
        env = np.minimum(1.0, seg / 0.02) * np.exp(-seg * 2.5)
        tone = 0.28 * env * (np.sin(2 * np.pi * freq * seg) + 0.3 * np.sin(4 * np.pi * freq * seg))
        piano[i0:i1] += tone
        if s_t >= 2.0:
            vocals[i0:i1] += tone * 0.9
        staff_events.append(
            StaffNoteEvent(
                startSec=s_t,
                endSec=e_t,
                midi=midi_n,
                pitchName=pname,
                durationBeats=1.0,
                track="melody",
                bar=int(s_t // bar_dur) + 1,
                beat=(s_t % bar_dur) / beat_dur + 1.0,
                highlight=(midi_n >= 73),
            )
        )

    guitar = np.zeros_like(t)
    other = np.zeros_like(t)
    mix = np.clip(drums + bass + piano + vocals, -0.95, 0.95)

    stems_dir = out_dir / "stems"
    for name, arr in [
        ("mix_48k", mix),
        ("drums", drums),
        ("bass", bass),
        ("piano", piano),
        ("vocals", vocals),
        ("guitar", guitar),
        ("other", other),
    ]:
        stereo = np.stack([arr, arr], axis=0)
        save_wav(stems_dir / f"{name}.wav", stereo, sr=sr)

    drum_hits = [
        DrumHitEvent(
            timeSec=round(b * beat_dur, 4),
            bar=(b // 4) + 1,
            step16=(b % 4) * 4,
            lane="kick" if b % 2 == 0 else "snare",
            intensity=0.92 if b % 2 == 0 else 0.85,
        )
        for b in range(16)
    ]

    stem_activity = [
        BarStemEnergy(
            bar=bar_i + 1,
            startSec=bar_i * bar_dur,
            endSec=(bar_i + 1) * bar_dur,
            energies={
                "vocals": 0.0 if bar_i == 0 else 0.85,
                "piano": 0.82,
                "guitar": 0.0,
                "bass": 0.78,
                "drums": 0.90,
                "other": 0.0,
            },
        )
        for bar_i in range(4)
    ]

    project = SongProject(
        meta=SongMeta(
            slug="_smoke_demo",
            title="合成链路验证样片 (Smoke Demo)",
            artist="music_analysis pipeline",
            subtitle="五线谱 · 鼓点步进 · 分轨 Solo · Premiere 透明通道测试",
            durationSec=duration,
            bpm=bpm,
            keySignature="E major",
        ),
        audio=AudioAssets(
            fullMix="stems/mix_48k.wav",
            stems={
                "vocals": "stems/vocals.wav",
                "drums": "stems/drums.wav",
                "bass": "stems/bass.wav",
                "guitar": "stems/guitar.wav",
                "piano": "stems/piano.wav",
                "other": "stems/other.wav",
            },
            audioCues=[
                AudioCue(
                    id="solo-drums-bass",
                    startSec=4.0,
                    endSec=6.0,
                    label="单独提出：鼓 + 贝斯",
                    solo=["drums", "bass"],
                    backgroundGain=0.08,
                )
            ],
            excerpts=[
                AudioExcerpt(
                    id="demo_piano_slow75",
                    sourceStartSec=0.0,
                    sourceEndSec=4.0,
                    playbackRate=0.75,
                    solo=["piano"],
                    label="0.75× 慢放钢琴旋律",
                )
            ],
        ),
        sections=[
            SongSection(
                id="sec-01",
                index=1,
                name="滚动五线谱与和弦",
                tag="MELODY 旋律",
                startSec=0.0,
                endSec=4.0,
                startBar=1,
                endBar=2,
                accentColor="#FF2A9D",
                activeWidget="staff",
                noteCardTitle="E 大调分解上行",
                noteCardBody="扫描线经过音符时自动高亮，透明底可直接叠在 Premiere V2 轨道",
            ),
            SongSection(
                id="sec-02",
                index=2,
                name="Solo 鼓组与贝斯律动",
                tag="DRUMS & STEMS",
                startSec=4.0,
                endSec=6.0,
                startBar=3,
                endBar=3,
                accentColor="#38BDF8",
                activeWidget="drums",
                noteCardTitle="部分音乐单独提出",
                noteCardBody="此时人声与钢琴自动淡出，仅保留鼓组 + 贝斯并同步触发步进网格",
            ),
            SongSection(
                id="sec-03",
                index=3,
                name="全轨编配活跃度矩阵",
                tag="ARRANGEMENT",
                startSec=6.0,
                endSec=8.0,
                startBar=4,
                endBar=4,
                accentColor="#F59E0B",
                activeWidget="stems",
                noteCardTitle="谁在响？6 轨实测",
                noteCardBody="每格代表 1 小节响度，实时显示在响声部与 Solo 状态",
            ),
        ],
        commentary=[
            CommentaryItem(startSec=0.0, endSec=2.0, text="E 大调主歌动机：分解音上行"),
            CommentaryItem(startSec=2.0, endSec=4.0, text="人声进入 + 和弦级进推动"),
            CommentaryItem(startSec=4.0, endSec=6.0, text="单独提出鼓 + 贝斯（Solo 对比）"),
            CommentaryItem(startSec=6.0, endSec=8.0, text="全声部回归：多轨织体总览"),
        ],
        lyrics=[
            LyricLine(startSec=0.0, endSec=4.0, text="这是底部安全区歌词字幕演示（支持导出剪映 SRT）"),
            LyricLine(startSec=4.0, endSec=8.0, text="中间 2.35:1 区域保留透明 / 绿幕用于叠加你的背景素材"),
        ],
        chords=[
            ChordItem(startSec=0.0, endSec=2.0, symbol="E", degree="I"),
            ChordItem(startSec=2.0, endSec=4.0, symbol="F#m7", degree="ii7"),
            ChordItem(startSec=4.0, endSec=6.0, symbol="G#m7", degree="iii7"),
            ChordItem(startSec=6.0, endSec=8.0, symbol="Aadd9", degree="IV"),
        ],
        rhythmPatterns=[
            RhythmPatternBlock(
                id="rp-bass",
                startSec=0.0,
                endSec=4.0,
                instrument="贝斯",
                pattern="xoo---x-|xoo+----",
                stepsPerBar=16,
                accentColor="#FF2A9D",
                legibilityMode="stroke",
            )
        ],
        staffEvents=staff_events,
        drumHits=drum_hits,
        stemActivity=stem_activity,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    proj_path = out_dir / "project.json"
    proj_path.write_text(project.model_dump_json(indent=2), encoding="utf-8")
    export_lyrics_srt(project.lyrics, out_dir / "subtitles" / "lyrics.srt")
    export_commentary_srt(project.commentary, out_dir / "subtitles" / "commentary.srt")
    for ex in project.audio.excerpts:
        render_excerpt(out_dir, ex, out_dir / "clips")
    console.print(f"[bold green]Demo generated cleanly at:[/] {out_dir}")


if __name__ == "__main__":
    app()
