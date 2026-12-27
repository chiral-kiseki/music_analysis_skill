"""Read-only checks at the three handoffs. Musical judgments still need listening."""
from __future__ import annotations

import json
import math
import re
from bisect import bisect_left
from pathlib import Path
from statistics import median

import soundfile as sf

from .features import score_drum_hits_to_events
from .html_preview import _validate_cues_data
from .manuscript import V05_MARKER, check_script
from .metrics import ALL_STEMS, validate_grid
from .schema import SongProject
from .transcribe import score_needs_rebuild


def _pitch_class(label: str) -> int | None:
    match = re.match(r"^([A-G])([#b♯♭]?)", label)
    if not match:
        return None
    base = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
    accidental = {"#": 1, "♯": 1, "b": -1, "♭": -1, "": 0}
    return (base[match[1]] + accidental[match[2]]) % 12


def listening_hints(metrics: dict, hits: list, chord_groups: list) -> list[str]:
    """Find places worth auditioning. Never retime notes or infer a corrected chord."""
    hints = []
    peaks = metrics.get("drumOnsetsSec", [])
    if peaks and hits:
        times = sorted({float(hit[0]) for hit in hits})
        deltas = []
        for time in times:
            i = bisect_left(peaks, time)
            closest = min(peaks[max(i - 1, 0):i + 1], key=lambda p: abs(p - time))
            deltas.append(time - closest)
        shift = median(deltas)
        # A stable discrepancy across many onsets is more useful than an isolated mismatch.
        if len(times) >= 8 and abs(shift) >= 0.05 and median(abs(x - shift) for x in deltas) <= 0.025:
            hints.append(f"Drum MIDI minus nearest detected onset: {shift * 1000:+.0f} ms median. Verify by ear.")

    for group in chord_groups:
        for chord in group["items"]:
            symbol = chord.get("symbol", "")
            root = _pitch_class(symbol)
            if root is None:
                continue
            for bar in metrics.get("barMetrics", []):
                # Do not use mixed whole-bar evidence to reject short passing chords.
                if not float(chord["startSec"]) <= bar["startSec"] < bar["endSec"] <= float(chord["endSec"]):
                    continue
                bass, pcs = bar.get("bassRoot"), bar.get("topChordPcs")
                if bass and pcs and root not in {_pitch_class(p) for p in [bass, *pcs]}:
                    hints.append(f"{bar['startSec']:.2f}s: verify {symbol} against bass {bass} and chroma {pcs}.")
                    break
    return hints


def check_delivery(song_dir: Path, stage: int, *, review: list[str] | None = None) -> list[str]:
    issues: list[str] = []

    def present(name: str) -> bool:
        path = song_dir / name
        if path.is_file() and path.stat().st_size:
            return True
        issues.append(f"{name}: missing or empty")
        return False

    def read(name: str) -> dict:
        try:
            data = json.loads((song_dir / name).read_text(encoding="utf-8-sig"))
            if not isinstance(data, dict):
                raise ValueError("Expected a JSON object")
            return data
        except (ValueError, OSError) as exc:
            raise ValueError(f"{name}: {exc}") from exc

    def check_audio(name: str, *, stem: bool) -> None:
        if not present(name):
            return
        try:
            info = sf.info(str(song_dir / name))
        except (OSError, RuntimeError, ValueError) as exc:
            issues.append(f"{name}: unreadable audio ({exc})")
            return
        if info.channels != 2 or (stem and info.samplerate != 48000):
            expected = "48 kHz stereo" if stem else "stereo L/R audition"
            issues.append(f"{name}: expected {expected}, got {info.samplerate} Hz / {info.channels} channels")
        if abs(info.duration - duration) > 0.05:
            issues.append(f"{name}: duration is {info.duration:.3f}s, expected {duration:.3f}s")

    metrics = read("metrics.json")
    duration = float(metrics["durationSec"])
    offset = float(metrics["beatOffsetSec"])
    auto = SongProject.model_validate(read("analysis.auto.json"))
    if "bpmUsed" not in metrics:
        issues.append("metrics.json: missing bpmUsed. Re-run metrics with the confirmed BPM and offset.")
    bpm = float(metrics.get("bpmUsed", auto.meta.bpm))
    validate_grid(bpm, offset, duration)

    def check_timing(name: str, meta: dict) -> None:
        for key, expected, tolerance in (("bpm", bpm, 0.001), ("beatOffsetSec", offset, 0.001),
                                         ("durationSec", duration, 0.1)):
            actual = meta.get(key, duration if key == "durationSec" else 0)
            if not math.isclose(float(actual), expected, abs_tol=tolerance):
                issues.append(f"{name}: {key} is {actual}, expected {expected}")

    for stem in ("mix_48k", *ALL_STEMS):
        check_audio(f"stems/{stem}.wav", stem=True)

    check_timing("analysis.auto.json", auto.meta.model_dump())
    script = ""
    if present("analysis.md"):
        script = (song_dir / "analysis.md").read_text(encoding="utf-8-sig")
        issues.extend(check_script(script, duration))

    score = read("midi/score.json")
    present("midi/full_band.mid")
    if not math.isclose(float(score["bpm"]), bpm, abs_tol=0.001):
        issues.append(f"midi/score.json: bpm differs from {bpm}")
    if score_needs_rebuild(song_dir, score):
        issues.append("midi/score.json: overrides changed. Rebuild the score and auditions.")
    events = {}
    for stem, track in score["tracks"].items():
        events[stem] = track["hits" if stem == "drums" else "notes"]
        if len(events[stem]) != track["count"]:
            issues.append(f"midi/score.json: invalid count for {stem}")
        present(track["midiFile"])
        for idx, event in enumerate(events[stem]):
            if (not isinstance(event, list) or len(event) != 4
                    or not all(isinstance(x, (int, float)) and math.isfinite(x) for x in event)):
                return issues + [f"midi/score.json: invalid {stem} event {idx}"]
            start, second = event[:2]
            if not 0 <= start < duration or (stem != "drums" and not start < second <= duration + 0.05):
                issues.append(f"midi/score.json: invalid {stem} event {idx} time range")
            if stem == "drums" and second not in (0, 1, 2, 3):
                issues.append(f"midi/score.json: invalid drum lane in event {idx}")
        check_audio(f"midi/auditions/audition_{stem}.mp3", stem=False)
    if not any(events.values()):
        issues.append("midi/score.json: no events")
    labels = {"vocals": "melody", "piano": "piano_rh", "guitar": "guitar", "bass": "bass"}
    notes = [(label, n[0], round(max(n[1], n[0] + 0.05), 4), n[2])
             for stem, label in labels.items() for n in events.get(stem, [])]
    if sorted(notes) != sorted((n.track, n.startSec, n.endSec, n.midi) for n in auto.staffEvents):
        issues.append("analysis.auto.json: notes differ from score. Re-run analyze.")
    # Check the conversion on its own grid. The grid comparison above reports any drift.
    score_drums = score_drum_hits_to_events(events.get("drums", []), auto.meta.bpm, auto.meta.beatOffsetSec)
    score_drum_keys = sorted((h.bar, h.step16, h.lane) for h in score_drums)
    auto_drum_keys = sorted((h.bar, h.step16, h.lane) for h in auto.drumHits)
    if score_drum_keys != auto_drum_keys:
        issues.append("analysis.auto.json: drum hits differ from score after 16th-grid quantization. Re-run analyze.")
    for idx, event in enumerate(auto.staffEvents):
        if event.startSec < 0 or event.endSec <= event.startSec or event.endSec > duration + 0.05:
            issues.append(f"analysis.auto.json: invalid staffEvents event {idx} time range")
    for idx, hit in enumerate(auto.drumHits):
        if hit.timeSec < 0 or hit.timeSec > duration + 0.05:
            issues.append(f"analysis.auto.json: invalid drumHits event {idx} time")
    if review is not None:
        review.extend(listening_hints(metrics, events.get("drums", []), []))
    if stage == 1:
        return issues

    cues = read("style_a_cues.json")
    _validate_cues_data(cues, duration)
    if review is not None:
        review.extend(listening_hints(metrics, [], cues.get("chordGroups", [])))
        if V05_MARKER in script:
            # An editor can intentionally leave space or use the section explainer.
            if not cues["cues"]:
                review.append("style_a_cues.json: no commentary. Verify the preview against the manuscript.")
            for cue in cues["cues"]:
                detail = cue.get("detail")
                if not isinstance(detail, str) or not detail.strip() or detail.strip() == cue.get("text"):
                    review.append(f"{cue['startSec']}s: missing or repeated cue detail. Check the on-screen explanation.")
    check_timing("style_a_cues.json", cues["meta"])
    if present("preview.html"):
        html = (song_dir / "preview.html").read_text(encoding="utf-8")
        try:
            payload, _ = json.JSONDecoder().raw_decode(html.partition("const DATA = ")[2])
            embedded = {t["id"]: t["hits" if t["id"] == "drums" else "notes"]
                        for t in payload["envelopes"]["tracks"]}
            fields = ("meta", "sections", "cues", "lyrics", "rhythmPatterns", "chordGroups")
            if embedded != events or any(payload.get(k, []) != cues.get(k, []) for k in fields):
                issues.append("preview.html: outdated cues or score. Re-run export-html.")
        except (ValueError, KeyError, TypeError):
            issues.append("preview.html: invalid embedded data")
    if stage == 2:
        return issues

    project = SongProject.model_validate(read("project.json"))
    check_timing("project.json", project.meta.model_dump())
    for src, dest in (("sections", "sections"), ("cues", "commentary"), ("lyrics", "lyrics"),
                      ("chordGroups", "chords"), ("rhythmPatterns", "rhythmPatterns")):
        items = getattr(project, dest)
        if cues.get(src) and not items:
            issues.append(f"project.json: missing {dest} from approved preview")
        elif cues.get(src):
            expected = cues[src]
            if src == "chordGroups":
                expected = [chord for group in expected for chord in group["items"]]
            if len(expected) != len(items) or any(
                abs(float(c["startSec"]) - item.startSec) > 0.1 or abs(float(c["endSec"]) - item.endSec) > 0.1
                for c, item in zip(expected, items)
            ):
                issues.append(f"project.json: {dest} timing differs from approved preview")
        if any(not 0 <= x.startSec < x.endSec <= duration + 0.1 for x in items):
            issues.append(f"project.json: invalid {dest} timestamps")
    for key in ("staffEvents", "drumHits"):
        if getattr(auto, key) and not getattr(project, key):
            issues.append(f"project.json: missing {key}")
        elif review is not None and getattr(auto, key) != getattr(project, key):
            review.append(f"project.json: {key} differs from analysis.auto.json. Confirm intentional edits.")
    auto_tracks = {event.track for event in auto.staffEvents}
    project_tracks = {event.track for event in project.staffEvents}
    missing_tracks = sorted(auto_tracks - project_tracks)
    if missing_tracks:
        issues.append(f"project.json: missing staffEvents tracks from analysis.auto.json: {', '.join(missing_tracks)}")
    return issues
