import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from music_analyzer.cli import extract_clips, export_srt_cmd
from music_analyzer.schema import SongProject


class ExportGuardTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.song = self.root / "song"
        self.song.mkdir()

    def write_project(self, *, excerpts=None, lyrics=None, commentary=None):
        project = SongProject.model_validate({
            "meta": {"slug": "test", "title": "Test", "durationSec": 10},
            "audio": {"excerpts": excerpts or []},
            "lyrics": lyrics or [],
            "commentary": commentary or [],
        })
        (self.song / "project.json").write_text(project.model_dump_json(), encoding="utf-8")

    def test_extract_clips_refuses_existing_target_before_writing_any_clip(self):
        self.write_project(excerpts=[
            {"id": "first", "sourceStartSec": 0, "sourceEndSec": 1},
            {"id": "second", "sourceStartSec": 1, "sourceEndSec": 2},
        ])
        out = self.root / "clips"
        out.mkdir()
        protected = out / "second.wav"
        protected.write_bytes(b"approved export")
        with patch("music_analyzer.cli.render_excerpt", side_effect=lambda song, ex, target: (target / f"{ex.id}.wav").write_bytes(b"new")):
            with self.assertRaisesRegex(FileExistsError, "version"):
                extract_clips(self.song, out)
        self.assertEqual(protected.read_bytes(), b"approved export")
        self.assertFalse((out / "first.wav").exists())

    def test_export_srt_refuses_existing_target_without_partial_export(self):
        self.write_project(
            lyrics=[{"startSec": 0, "endSec": 1, "text": "lyric"}],
            commentary=[{"startSec": 0, "endSec": 1, "text": "comment"}],
        )
        out = self.song / "subtitles"
        out.mkdir()
        protected = out / "commentary.srt"
        protected.write_bytes(b"approved export")
        with self.assertRaisesRegex(FileExistsError, "version"):
            export_srt_cmd(self.song, out)
        self.assertEqual(protected.read_bytes(), b"approved export")
        self.assertFalse((out / "lyrics.srt").exists())

    @unittest.skipUnless(shutil.which("node"), "Node.js is required for the render script")
    def test_render_preset_checks_target_before_starting_renderer(self):
        script = Path(__file__).resolve().parents[1] / "renderer/scripts/render-presets.mjs"
        # Run an isolated copy with no renderer installed. Only the refusal path can succeed.
        copy = self.root / "scripts" / script.name
        copy.parent.mkdir()
        shutil.copyfile(script, copy)
        output = self.root / "already approved.mp4"
        output.write_bytes(b"approved")
        result = subprocess.run(["node", str(copy), "--out", str(output)], cwd=self.root,
                                capture_output=True, text=True, encoding="utf-8", timeout=10)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("new version directory", result.stderr)
        self.assertEqual(output.read_bytes(), b"approved")


if __name__ == "__main__":
    unittest.main()
