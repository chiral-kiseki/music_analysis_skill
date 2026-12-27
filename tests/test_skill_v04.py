"""Exercise the actual templates, scaffold and handoff checks without touching songs/."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from music_analyzer.html_preview import build_html_preview
from scripts import new_song

TEMPLATES = Path(__file__).resolve().parents[1] / ".agents/skills/music_analysis/templates"


class SkillTemplateTests(unittest.TestCase):
    def test_new_song_uses_shared_template_once(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            with patch.multiple(new_song, REPO_ROOT=root, SONGS_DIR=root):
                song = new_song.scaffold_song("test", "试音", "测试", None, False)
                draft = song / "analysis.md"
                expected = (TEMPLATES / "analysis.md").read_text(encoding="utf-8").replace("{{title}}", "试音")
                self.assertEqual(draft.read_text(encoding="utf-8"), expected)
                self.assertFalse((song / "style_a_cues.json").exists())
                draft.write_text("已确认的人工稿", encoding="utf-8")
                new_song.scaffold_song("test", "改名", "", None, False)
                self.assertEqual(draft.read_text(encoding="utf-8"), "已确认的人工稿")

    def test_example_round_trips_through_preview_builder(self):
        source = TEMPLATES / "style_a_cues.json"
        cues = json.loads(source.read_text(encoding="utf-8"))
        with TemporaryDirectory() as tmp, patch(
            "music_analyzer.html_preview.extract_preview_payload", return_value={"durationSec": 8.0}
        ):
            page = build_html_preview(Path(tmp), source, Path(tmp) / "example.html")
            embedded, _ = json.JSONDecoder().raw_decode(page.read_text(encoding="utf-8").partition("const DATA = ")[2])
            for name in ("sections", "cues", "meta", "rhythmPatterns", "chordGroups", "lyrics"):
                self.assertEqual(cues[name], embedded[name])
            self.assertTrue(embedded["cues"])
            self.assertEqual(embedded["sections"][-1]["endSec"], 8)
            for pattern in embedded["rhythmPatterns"]:
                self.assertEqual(len(pattern["pattern"].replace("|", "")), pattern["stepsPerBar"])


class ManuscriptChecks(unittest.TestCase):
    def issues(self, script):
        from music_analyzer.manuscript import check_script
        return check_script(script, 8.0)

    def test_draft_and_legacy(self):
        draft = (TEMPLATES / "analysis.md").read_text(encoding="utf-8")
        self.assertTrue(self.issues(draft))
        self.assertFalse(self.issues("# 旧版文稿\n00:03 低音进入"))
        self.assertTrue(self.issues("# 旧版文稿\n00:09 低音进入"))
        self.assertTrue(self.issues("00:04.5–00:03 低音进入"))

    def test_missing_or_incomplete_coverage(self):
        script = (TEMPLATES / "analysis.md").read_text(encoding="utf-8")
        self.assertTrue(self.issues(script.split("## 2.")[0].replace("待补充", "完成").replace("TBD", "文字")))

    def test_complete_and_broken_manuscripts(self):
        text = """<!-- music_analysis:v0.4 -->
# 试音
## 1. 听感问题
为什么第一遍留空？
## 2. 结构
| 时间 | 内容 |
|---|---|
| 00:00–00:08 | 对照相邻两段 |
## 3. 风格 A
| 时间 | 短评 | 说明 |
|---|---|---|
| 00:00–00:04 | 听听鼓声停下后还剩什么 | 低音仍在 |
| 00:04–00:08 | 鼓回来了，贝斯还在原地 | 对比前段 |
## 4. 五维
| 维度 | 依据 |
|---|---|
| 旋律 | 主旋律缺失，改听低音 |
| 节奏 | 00:04 鼓重新进入 |
| 和声 | 单音参考不足，无法确认 |
| 配器 | 贝斯持续 |
| 综合张力 | 仅比较两轨活动 |
## 5. 试听
| 时间 | 对照 |
|---|---|
| 00:02–00:06 | 对照鼓轨进出 |
短片段只有一处明显变化。
## 6. 记录
核验范围为试听片段 00:00–00:08。
"""
        self.assertEqual(self.issues(text), [])
        for original, invalid in (
            ("00:04–00:08", "00:04–00:18"),
            ("00:00–00:04", "00:00–00:06"),
            ("听听鼓声停下后还剩什么", "好听"),
            ("| 配器 | 贝斯持续 |", ""),
            ("## 6. 记录", ""),
        ):
            with self.subTest(original=original):
                self.assertTrue(self.issues(text.replace(original, invalid)))
