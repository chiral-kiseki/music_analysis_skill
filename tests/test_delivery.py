"""Stage checks must detect stale data without rewriting approved files."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf
from typer.testing import CliRunner

from music_analyzer.cli import app
from music_analyzer.transcribe import NoteEvent, _write_single_track_midi, build_unified_score
from scripts import new_song


class DeliveryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.song = Path(tmp.name)
        for name in ["mix_48k", "drums", "bass", "guitar", "vocals", "piano", "other"]:
            self.write_audio(f"stems/{name}.wav", np.zeros((8 * 48000, 2)), 48000, "WAV")
        self.write("analysis.md", "# Review\n00:00 – 00:08")
        _write_single_track_midi([NoteEvent(1, 1.5, 40, 100)], self.song / "midi/auto/bass.mid", "bass")
        _write_single_track_midi([NoteEvent(1.001, 1.01, 36, 100)], self.song / "midi/auto/drums.mid", "drums")
        self.score = build_unified_score(self.song)
        self.write_audio("midi/auditions/audition_bass.mp3", np.zeros((8 * 22050, 2)), 22050, "WAV")
        self.write_audio("midi/auditions/audition_drums.mp3", np.zeros((8 * 22050, 2)), 22050, "WAV")
        self.write("metrics.json", {"durationSec": 8, "bpmUsed": 120, "beatOffsetSec": 1})
        meta = {"slug": "test", "title": "sample", "durationSec": 8, "bpm": 120, "beatOffsetSec": 1}
        self.project = {"meta": meta, "staffEvents": [
            {"track": "bass", "startSec": 1, "endSec": 1.5, "midi": 40, "pitchName": "E2"}
        ], "drumHits": [{"timeSec": 1.0, "bar": 1, "step16": 0, "lane": "kick", "intensity": 0.8}]}
        self.write("analysis.auto.json", self.project)
        section = {"index": 1, "id": "a", "name": "intro", "startSec": 0, "endSec": 8}
        cue = {"startSec": 1, "endSec": 4, "text": "test"}
        self.cues = {"meta": meta, "sections": [section], "cues": [cue]}
        self.write("style_a_cues.json", self.cues)
        track = {"id": "bass", **self.score["tracks"]["bass"]}
        drum_track = {"id": "drums", **self.score["tracks"]["drums"]}
        self.write("preview.html", "const DATA = " + json.dumps({
            **self.cues, "envelopes": {"durationSec": 8, "tracks": [track, drum_track]},
        }) + ";")
        self.project.update(sections=[section], commentary=[cue])
        self.write("project.json", self.project)

    def write(self, name, data):
        path = self.song / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(data if isinstance(data, str) else json.dumps(data), encoding="utf-8")

    def write_audio(self, name, data, sr, fmt):
        path = self.song / name
        path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(path), data, sr, format=fmt)

    def check(self, stage):
        return CliRunner().invoke(app, ["check", str(self.song), "--stage", str(stage)])

    def test_stages_are_independent_and_read_only(self):
        before = {p: p.read_bytes() for p in self.song.rglob("*") if p.is_file()}
        for stage in (1, 2, 3):
            result = self.check(stage)
            self.assertEqual(result.exit_code, 0, (result.output, result.exception))
        self.assertEqual(before, {p: p.read_bytes() for p in self.song.rglob("*") if p.is_file()})

    def test_stale_preview_and_bad_offset(self):
        self.cues["meta"]["beatOffsetSec"] = 0.5
        self.write("style_a_cues.json", self.cues)
        self.assertEqual(self.check(1).exit_code, 0)
        result = self.check(2)
        self.assertNotEqual(result.exit_code, 0)
        self.assertIn("beatOffsetSec", result.output)
        self.assertIn("preview.html", result.output)

    def test_missing_explainer_is_a_review_only_for_v05_previews(self):
        self.assertNotIn("cue detail", self.check(2).output)
        draft = new_song.ANALYSIS_TEMPLATE.read_text(encoding="utf-8")
        filled = draft.replace("{{title}}", "演示").replace("00:00–TBD", "00:00–00:08")
        self.write("analysis.md", filled.replace("待补充", "重拍没动，指尖先到"))
        result = self.check(2)
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertIn("Review:", result.output)
        self.assertIn("cue detail", result.output)
        self.assertNotIn("cue detail", self.check(1).output)
        page = self.song / "preview.html"
        embedded = json.loads(page.read_text(encoding="utf-8").partition("const DATA = ")[2].rstrip(";"))
        for detail, flag in (("test", True), ("轻点先勾住注意力。", False)):
            self.cues["cues"][0]["detail"] = detail
            self.write("style_a_cues.json", self.cues)
            embedded["cues"] = self.cues["cues"]
            self.write("preview.html", "const DATA = " + json.dumps(embedded) + ";")
            checked = self.check(2)
            self.assertEqual(checked.exit_code, 0, checked.output)
            self.assertEqual("cue detail" in checked.output, flag)

    def test_missing_curated_content_and_bad_tempo(self):
        self.project["meta"]["bpm"] = 143
        self.project["commentary"] = []
        self.write("project.json", self.project)
        self.assertEqual(self.check(2).exit_code, 0)
        result = self.check(3)
        self.assertNotEqual(result.exit_code, 0)
        self.assertIn("bpm", result.output)
        self.assertIn("commentary", result.output)

    def test_missing_audition_and_placeholder(self):
        self.write("analysis.md", "TBD")
        self.write("midi/auditions/audition_bass.mp3", "")
        result = self.check(1)
        self.assertNotEqual(result.exit_code, 0)
        self.assertIn("analysis.md", result.output)
        self.assertIn("audition_bass", result.output)

    def test_malformed_cues_fail_cleanly(self):
        self.write("style_a_cues.json", "{")
        result = self.check(2)
        self.assertNotEqual(result.exit_code, 0)
        self.assertIn("style_a_cues.json", result.output)

    def test_different_note_with_equal_count_is_stale(self):
        self.project["staffEvents"][0]["midi"] = 43
        self.write("analysis.auto.json", self.project)
        result = self.check(1)
        self.assertNotEqual(result.exit_code, 0)
        self.assertIn("analysis.auto.json", result.output)

    def test_audio_headers_and_event_bounds_are_checked(self):
        self.write_audio("stems/guitar.wav", np.zeros((8 * 44100, 2)), 44100, "WAV")
        self.project["staffEvents"][0]["endSec"] = 9
        self.write("analysis.auto.json", self.project)
        result = self.check(1)
        self.assertNotEqual(result.exit_code, 0)
        self.assertIn("48 kHz stereo", result.output)
        self.assertIn("invalid staffEvents", result.output)

    def test_score_and_analysis_drums_compare_after_grid_quantization(self):
        # Nearby onsets collapse to the same lane/16th step under the production rule.
        self.score["tracks"]["drums"]["hits"][0][0] = 1.01
        self.write("midi/score.json", self.score)
        result = self.check(1)
        self.assertEqual(result.exit_code, 0, (result.output, result.exception))
        self.project["drumHits"][0]["lane"] = "snare"
        self.write("analysis.auto.json", self.project)
        result = self.check(1)
        self.assertNotEqual(result.exit_code, 0)
        self.assertIn("drum hits differ", result.output)

    def test_grid_conflict_does_not_imply_different_drum_events(self):
        self.write("metrics.json", {"durationSec": 8, "bpmUsed": 120, "beatOffsetSec": 0.375})
        result = self.check(1)
        self.assertNotEqual(result.exit_code, 0)
        self.assertIn("beatOffsetSec", result.output)
        self.assertNotIn("drum hits differ", result.output)

    def test_changed_project_timestamps_detected_before_render(self):
        self.project["commentary"][0]["startSec"] = 2
        self.write("project.json", self.project)
        result = self.check(3)
        self.assertNotEqual(result.exit_code, 0)
        self.assertIn("commentary", result.output)

    def test_project_missing_one_auto_analysis_track_is_detected(self):
        self.project["staffEvents"].append({
            "track": "guitar", "startSec": 2, "endSec": 2.5,
            "midi": 45, "pitchName": "A2",
        })
        self.write("analysis.auto.json", self.project)
        result = self.check(3)
        self.assertNotEqual(result.exit_code, 0)
        self.assertIn("missing staffEvents tracks", result.output)
        self.assertIn("guitar", result.output)

    def test_new_song_draft_is_not_a_deliverable_and_rerun_preserves_edits(self):
        with patch.object(new_song, "REPO_ROOT", self.song), patch.object(new_song, "SONGS_DIR", self.song):
            draft = new_song.scaffold_song("demo", "Test", "", None, False) / "analysis.md"
            template = draft.read_text(encoding="utf-8")
            self.assertIn("听审", template)
            self.assertIn("技术依据", template)
            self.write("analysis.md", template)
            self.assertNotEqual(self.check(1).exit_code, 0)
            draft.write_text("Reviewed", encoding="utf-8")
            new_song.scaffold_song("demo", "Test", "", None, False)
            self.assertEqual(draft.read_text(encoding="utf-8"), "Reviewed")

    def test_draft_without_a_time_reference_fails(self):
        self.write("analysis.md", "# Sounds great")
        self.assertNotEqual(self.check(1).exit_code, 0)

    def test_malformed_score_event_is_reported_without_a_traceback(self):
        self.score["tracks"]["bass"]["notes"] = [[1]]
        self.write("midi/score.json", self.score)
        result = self.check(1)
        self.assertEqual(result.exit_code, 1)
        self.assertIn("invalid bass event", result.output)

    def test_harmonic_and_timing_hints_require_review_not_automatic_edits(self):
        from music_analyzer.checks import listening_hints
        beats = [float(i) for i in range(1, 14)]
        metrics = {"drumOnsetsSec": beats, "barMetrics": [
            {"startSec": 0, "endSec": 2, "bassRoot": "E2", "topChordPcs": ["E", "G", "C"]},
            {"startSec": 2, "endSec": 4, "bassRoot": "F#2", "topChordPcs": ["F#", "A#", "C#"]},
        ]}
        chords = [{"items": [
            {"startSec": 0, "endSec": 2, "symbol": "C/E"},
            {"startSec": 2, "endSec": 4, "symbol": "Gb"},
        ]}]
        self.assertEqual(listening_hints(metrics, [[t] for t in beats], chords), [])
        chords[0]["items"][0]["symbol"] = "D"
        hints = listening_hints(metrics, [[t + .08] for t in beats], chords)
        self.assertTrue(any("80 ms" in msg for msg in hints))
        self.assertTrue(any("0.00s" in msg and "D" in msg for msg in hints))
        self.assertEqual(chords[0]["items"][0]["symbol"], "D")

    def test_edited_project_kept_and_musical_differences_reported(self):
        self.project["staffEvents"][0]["midi"] = 45
        self.write("project.json", self.project)
        original = (self.song / "project.json").read_bytes()
        result = self.check(3)
        self.assertEqual(result.exit_code, 0)
        self.assertIn("Review", result.output)
        self.assertIn("staffEvents", result.output)
        self.assertEqual(original, (self.song / "project.json").read_bytes())
