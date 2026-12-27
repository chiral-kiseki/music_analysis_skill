"""Exercise the v0.5 manuscript format without grading the writer's musical judgement."""
import json
import unittest
from pathlib import Path

from music_analyzer.manuscript import check_script

TEMPLATES = Path(__file__).resolve().parents[1] / ".agents/skills/music_analysis/templates"


class MusicWritingTests(unittest.TestCase):
    def setUp(self):
        draft = (TEMPLATES / "analysis.md").read_text(encoding="utf-8")
        self.assertTrue(check_script(draft, 8))
        self.row = "| 00:00–00:08 | 低音晚到，尾音多悬了一拍 | 上声部收住了，低音还没落稳。 | 钢琴 | 标出收句 |"
        # Fill only the structural placeholders. No prescribed keywords or scores for prose.
        prefix, timeline = draft.split("## 3.", 1)
        placeholder = next(line for line in timeline.splitlines() if line.startswith("| 00:00"))
        filled = prefix + "## 3." + timeline.replace(placeholder, self.row, 1)
        self.script = filled.replace("{{title}}", "独奏").replace("00:00–TBD", "00:00–00:08")
        self.script = self.script.replace("待补充", "已核")

    def test_current_template_enforces_complete_explanations(self):
        self.assertEqual(check_script(self.script, 8), [])
        for missing in ("上声部收住了，低音还没落稳。", "钢琴", "标出收句"):
            with self.subTest(missing=missing):
                self.assertTrue(check_script(self.script.replace(missing, ""), 8))
        headline_only = self.row.split("上声部")[0]
        self.assertTrue(check_script(self.script.replace(self.row, headline_only), 8))

    def test_current_version_keeps_timing_length_and_evidence_checks(self):
        for broken in (
            self.script.replace(self.row, self.row + "\n" + self.row),
            self.script.replace("低音晚到，尾音多悬了一拍", "低音来了"),
            self.script.replace("和声与曲式", "遗漏"),
        ):
            with self.subTest():
                self.assertTrue(check_script(broken, 8))

    def test_preview_example_preserves_distinct_explanations(self):
        example = json.loads((TEMPLATES / "style_a_cues.json").read_text(encoding="utf-8"))
        for cue in example["cues"]:
            self.assertTrue(cue["focus"].strip())
            self.assertTrue(cue["detail"].strip())
            self.assertNotEqual(cue["text"].strip(), cue["detail"].strip())
