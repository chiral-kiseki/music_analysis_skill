import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pretty_midi

from music_analyzer.transcribe import (
    _detect_song_bpm,
    build_unified_score,
    import_track_override,
    load_current_score,
)


def midi_file(path: Path, *, note: bool = True, pitch: int = 60) -> Path:
    pm = pretty_midi.PrettyMIDI()
    inst = pretty_midi.Instrument(program=0)
    if note:
        inst.notes.append(pretty_midi.Note(velocity=90, pitch=pitch, start=0.1, end=0.4))
    pm.instruments.append(inst)
    pm.write(str(path))
    return path


class TranscribeGuardTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.song = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_invalid_or_empty_override_does_not_replace_existing(self):
        ov = self.song / "midi" / "overrides" / "piano.mid"
        ov.parent.mkdir(parents=True)
        midi_file(ov)
        original = ov.read_bytes()
        invalid = self.song / "bad.mid"
        invalid.write_bytes(b"not midi")
        empty = midi_file(self.song / "empty.mid", note=False)
        for incoming in (invalid, empty):
            with self.assertRaises(ValueError):
                import_track_override(self.song, "piano", incoming)
            self.assertEqual(ov.read_bytes(), original)

    def test_import_refuses_to_overwrite_different_curated_file(self):
        ov = self.song / "midi" / "overrides" / "piano.mid"
        ov.parent.mkdir(parents=True)
        midi_file(ov)
        original = ov.read_bytes()
        incoming = midi_file(self.song / "other.mid", pitch=64)
        with self.assertRaises(FileExistsError):
            import_track_override(self.song, "piano", incoming)
        self.assertEqual(ov.read_bytes(), original)

    def test_identical_override_import_is_idempotent(self):
        auto = self.song / "midi" / "auto" / "piano.mid"
        auto.parent.mkdir(parents=True)
        midi_file(auto)
        incoming = midi_file(self.song / "incoming.mid")
        first = import_track_override(self.song, "piano", incoming)
        target = self.song / "midi" / "overrides" / "piano.mid"
        before = target.read_bytes()
        second = import_track_override(self.song, "piano", incoming)
        self.assertEqual(target.read_bytes(), before)
        self.assertEqual(first["tracks"], second["tracks"])

    def test_empty_score_rebuild_fails_without_replacing_score(self):
        midi_dir = self.song / "midi"
        midi_dir.mkdir()
        score = midi_dir / "score.json"
        full_band = midi_dir / "full_band.mid"
        score.write_text('{"bpm": 99, "tracks": {}}', encoding="utf-8")
        full_band.write_bytes(b"previous valid full band")
        with self.assertRaises(ValueError):
            build_unified_score(self.song)
        self.assertEqual(json.loads(score.read_text()), {"bpm": 99, "tracks": {}})
        self.assertEqual(full_band.read_bytes(), b"previous valid full band")

    def test_bpm_resolution_prefers_score_then_metrics_used(self):
        midi_dir = self.song / "midi"
        midi_dir.mkdir()
        (midi_dir / "score.json").write_text('{"bpm": 137, "tracks": {}}', encoding="utf-8")
        (self.song / "metrics.json").write_text('{"bpmUsed": 121, "bpmRefined": 118}', encoding="utf-8")
        (self.song / "style_a_cues.json").write_text('{"meta": {"bpm": 144}}', encoding="utf-8")
        self.assertEqual(_detect_song_bpm(self.song), 137)
        (midi_dir / "score.json").unlink()
        self.assertEqual(_detect_song_bpm(self.song), 121)

    def test_load_current_score_rebuilds_when_override_changes_even_with_old_mtime(self):
        auto = self.song / "midi" / "auto" / "piano.mid"
        auto.parent.mkdir(parents=True)
        midi_file(auto)
        build_unified_score(self.song, bpm=123)
        ov = self.song / "midi" / "overrides" / "piano.mid"
        ov.parent.mkdir(parents=True, exist_ok=True)
        midi_file(ov)
        ov_time = ov.stat().st_mtime
        self.assertEqual(load_current_score(self.song)["tracks"]["piano"]["source"], "override")
        current = ov.read_bytes()
        altered = midi_file(self.song / "altered.mid", pitch=64)
        ov.write_bytes(altered.read_bytes())
        os.utime(ov, (ov_time - 100, ov_time - 100))
        refreshed = load_current_score(self.song)
        self.assertEqual(refreshed["bpm"], 123)
        self.assertEqual(refreshed["tracks"]["piano"]["source"], "override")
        self.assertEqual(refreshed["tracks"]["piano"]["notes"][0][2], 64)
        self.assertNotEqual(current, ov.read_bytes())

    def test_load_current_score_rebuilds_when_override_is_removed(self):
        auto = self.song / "midi" / "auto" / "piano.mid"
        auto.parent.mkdir(parents=True)
        midi_file(auto)
        ov = self.song / "midi" / "overrides" / "piano.mid"
        ov.parent.mkdir(parents=True)
        midi_file(ov, pitch=64)
        build_unified_score(self.song, bpm=123)
        ov.unlink()
        refreshed = load_current_score(self.song)
        self.assertEqual(refreshed["bpm"], 123)
        self.assertEqual(refreshed["tracks"]["piano"]["source"], "auto")

    def test_load_without_score_builds_existing_midi_without_transcription(self):
        auto = self.song / "midi" / "auto" / "piano.mid"
        auto.parent.mkdir(parents=True)
        midi_file(auto)
        with patch("music_analyzer.transcribe.transcribe_song_stems") as transcribe:
            score = load_current_score(self.song)
        transcribe.assert_not_called()
        self.assertEqual(score["tracks"]["piano"]["source"], "auto")

    def test_invalid_bpm_does_not_install_an_override(self):
        incoming = midi_file(self.song / "incoming.mid")
        with self.assertRaisesRegex(ValueError, "BPM"):
            import_track_override(self.song, "piano", incoming, bpm=0)
        self.assertFalse((self.song / "midi/overrides/piano.mid").exists())


if __name__ == "__main__":
    unittest.main()
