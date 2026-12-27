"""Regression tests using a metronome pulse train, no model downloads."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

from music_analyzer.features import analyze_song_directory
from music_analyzer.metrics import compute_song_metrics, refine_bpm_long_range


class TimingTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.song = Path(temp.name)
        stems = self.song / "stems"
        stems.mkdir()
        sr = 22050
        mix = np.zeros(12 * sr, dtype=np.float32)
        for start in range(sr // 2, len(mix), sr // 2):
            mix[start:start + 100] = np.hanning(100)
        sf.write(stems / "mix_48k.wav", mix, sr)
        sf.write(stems / "drums.wav", np.zeros_like(mix), sr)

    def test_silent_drums_fall_back_to_mix(self):
        report = compute_song_metrics(self.song)
        self.assertAlmostEqual(report.bpmRefined, 120, delta=0.5)
        self.assertEqual(report.bpmUsed, report.bpmRefined)
        self.assertEqual(report.bpmCandidates, [report.bpmRefined / 2, report.bpmRefined, report.bpmRefined * 2])
        self.assertEqual(report.drumOnsetsSec, [])
        self.assertTrue(all(b.onsetDensity == 0 for b in report.barMetrics))

    def test_no_tempo_claim_for_silence(self):
        with self.assertRaisesRegex(ValueError, "BPM"):
            refine_bpm_long_range(np.zeros(22050 * 8), 22050)

    def test_manual_grid_survives_analysis(self):
        report = compute_song_metrics(self.song, bpm_override=125.0, beat_offset_override=1.2)
        self.assertAlmostEqual(report.bpmRefined, 120, delta=0.5)
        self.assertEqual(report.bpmUsed, 125)
        self.assertEqual(report.barMetrics[0].startSec, 1.2)
        self.assertAlmostEqual(report.barMetrics[1].startSec, 3.12)
        (self.song / "metrics.json").write_text(report.model_dump_json(), encoding="utf-8")
        with patch("music_analyzer.features.estimate_tempo_and_offset", side_effect=AssertionError):
            project = analyze_song_directory(self.song, "check", "check")
        self.assertEqual(project.meta.bpm, 125)
        self.assertEqual(project.meta.beatOffsetSec, 1.2)
        self.assertEqual(project.stemActivity[0].startSec, 1.2)

    def test_bad_timing_rejected(self):
        for bpm in (0, -1, float("nan")):
            with self.subTest(bpm=bpm), self.assertRaisesRegex(ValueError, "BPM"):
                compute_song_metrics(self.song, bpm_override=bpm)
        for offset in (-1, 12, float("inf")):
            with self.subTest(offset=offset), self.assertRaisesRegex(ValueError, "offset"):
                compute_song_metrics(self.song, beat_offset_override=offset)

    def test_legacy_estimate_does_not_replace_manual_tempo(self):
        (self.song / "metrics.json").write_text(json.dumps({"bpmRefined": 123, "beatOffsetSec": 0.0}))
        project = analyze_song_directory(self.song, "check", "check", bpm_override=126, key_override="C major")
        self.assertEqual(project.meta.bpm, 126)
