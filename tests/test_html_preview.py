import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from music_analyzer import html_preview


class HtmlPreviewRegressionTests(unittest.TestCase):
    def test_score_loader_compatibility_wrapper_uses_shared_loader(self):
        with tempfile.TemporaryDirectory() as tmp:
            song_dir = Path(tmp)
            expected = {"tracks": {"vocals": {"notes": []}}}
            with patch.object(html_preview, "load_current_score", return_value=expected) as loader:
                self.assertIs(html_preview._load_or_build_score(song_dir), expected)
            loader.assert_called_once_with(song_dir)

    def test_short_clip_overview_keeps_all_240_buckets(self):
        with tempfile.TemporaryDirectory() as tmp:
            song_dir = Path(tmp)
            stems = song_dir / "stems"
            stems.mkdir()
            (stems / "mix_48k.wav").touch()
            (song_dir / "midi").mkdir()
            audio = np.ones((2, 22050 * 5), dtype=np.float32) * 0.1
            with (
                patch.object(html_preview, "_load_or_build_score", return_value={"tracks": {}}),
                patch.object(html_preview, "load_audio", return_value=(audio, 22050)),
            ):
                payload = html_preview.extract_preview_payload(song_dir)
        self.assertEqual(len(payload["overviewDb"]), 240)
        self.assertTrue(all(value > -75 for value in payload["overviewDb"]))

    def test_preview_uses_english_lyric_when_chinese_is_absent(self):
        self.assertIn("lyric.zh || lyric.en || lyric.text", html_preview.HTML_TEMPLATE)
        self.assertIn("lyric.jp || (lyric.zh ? lyric.en : \"\")", html_preview.HTML_TEMPLATE)

    def test_build_rejects_missing_or_empty_sections_before_extracting_audio(self):
        invalid_docs = [
            {"meta": {"bpm": 120}, "cues": []},
            {"meta": {"bpm": 120}, "sections": [], "cues": []},
            {"meta": {"bpm": 120}, "sections": [{"startSec": 0, "endSec": 2}]},
        ]
        for doc in invalid_docs:
            with self.subTest(doc=doc), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                cues_path = root / "cues.json"
                cues_path.write_text(json.dumps(doc), encoding="utf-8")
                with patch.object(html_preview, "extract_preview_payload") as extract:
                    with self.assertRaises(ValueError):
                        html_preview.build_html_preview(root, cues_path, root / "out.html")
                    extract.assert_not_called()

    def test_build_accepts_section_without_optional_title_and_timing_gaps(self):
        doc = {
            "meta": {"title": "Short", "artist": "Test", "bpm": 120},
            "sections": [{"startSec": 0, "endSec": 4}, {"startSec": 4.05, "endSec": 9}],
            "cues": [{"startSec": 0, "endSec": 3, "text": "A"}, {"startSec": 3.05, "endSec": 9, "text": "B"}],
            "lyrics": [{"startSec": 1, "endSec": 2, "en": "hello"}],
            "chordGroups": [{"startSec": 0, "endSec": 2, "items": []}],
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cues_path = root / "cues.json"
            cues_path.write_text(json.dumps(doc), encoding="utf-8")
            with patch.object(html_preview, "extract_preview_payload", return_value={"durationSec": 9.02}):
                out = root / "out.html"
                html_preview.build_html_preview(root, cues_path, out)
            self.assertTrue(out.is_file())

    def test_build_rejects_non_positive_bpm_and_out_of_range_or_reversed_times(self):
        cases = [
            ({"meta": {"bpm": 0}, "sections": [{"startSec": 0, "endSec": 2}], "cues": []}, 2),
            ({"meta": {"bpm": 120}, "sections": [{"startSec": 0, "endSec": 2}], "cues": []}, 1),
            ({"meta": {"bpm": 120}, "sections": [{"startSec": 3, "endSec": 2}], "cues": []}, 4),
        ]
        for doc, duration in cases:
            with self.subTest(doc=doc), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                cues_path = root / "cues.json"
                cues_path.write_text(json.dumps(doc), encoding="utf-8")
                with patch.object(html_preview, "extract_preview_payload", return_value={"durationSec": duration}):
                    with self.assertRaises(ValueError):
                        html_preview.build_html_preview(root, cues_path, root / "out.html")

    def test_build_rejects_broken_player_inputs(self):
        base = {"meta": {"bpm": 120}, "sections": [{"startSec": 0, "endSec": 4}], "cues": []}
        cases = [
            ({**base, "meta": {"bpm": 120, "beatOffsetSec": "bad"}}, 4),
            ({**base, "chordGroups": [{"startSec": 0, "endSec": 4, "items": [{"symbol": "C"}]}]}, 4),
            ({**base, "rhythmPatterns": [{"startSec": 0, "endSec": 4}]}, 4),
        ]
        for doc, duration in cases:
            with self.subTest(doc=doc), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                cues_path = root / "cues.json"
                cues_path.write_text(json.dumps(doc), encoding="utf-8")
                with patch.object(html_preview, "extract_preview_payload", return_value={"durationSec": duration}):
                    with self.assertRaises(ValueError):
                        html_preview.build_html_preview(root, cues_path, root / "out.html")


if __name__ == "__main__":
    unittest.main()
