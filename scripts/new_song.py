"""Scaffold a new song workspace under songs/<slug>/ with immutable raw/ layout, LOG.md, and manifest.json."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SONGS_DIR = REPO_ROOT / "songs"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def slugify(name: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", name.strip()).strip("_").lower()
    if not cleaned:
        raise ValueError("Slug must contain at least one ASCII letter or digit.")
    return cleaned


def scaffold_song(slug: str, title: str, artist: str, audio_source: Path | None, copy_audio: bool) -> Path:
    safe_slug = slugify(slug)
    song_dir = SONGS_DIR / safe_slug
    for sub in ["raw", "stems", "clips", "subtitles", "exports/v1"]:
        (song_dir / sub).mkdir(parents=True, exist_ok=True)

    raw_info: dict[str, object] | None = None
    if audio_source is not None:
        src = audio_source.resolve()
        if not src.is_file():
            raise FileNotFoundError(f"Audio source not found: {src}")
        target = song_dir / "raw" / src.name
        if copy_audio and not target.exists():
            shutil.copy2(src, target)
            recorded_path = f"raw/{src.name}"
            hash_target = target
        else:
            recorded_path = f"raw/{src.name}" if target.exists() else src.name
            hash_target = target if target.exists() else src
        raw_info = {
            "filename": src.name,
            "relativePath": recorded_path,
            "sizeBytes": hash_target.stat().st_size,
            "sha256": sha256_file(hash_target),
            "immutable": True,
        }

    manifest_path = song_dir / "manifest.json"
    if not manifest_path.exists():
        manifest = {
            "slug": safe_slug,
            "title": title or safe_slug,
            "artist": artist or "",
            "createdAt": datetime.now(timezone.utc).isoformat(),
            "rawAudio": raw_info,
            "exports": [],
        }
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    log_path = song_dir / "LOG.md"
    if not log_path.exists():
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M")
        log_content = f"""# 单曲工作日志：{title or safe_slug} (`{safe_slug}`)

- **歌手 / 乐队**: {artist or '待补充'}
- **创建时间**: {now_str}
- **原始音频**: `{raw_info['filename'] if raw_info else '待放入 raw/'}`（不可变只读）

---

### [S001] {now_str} | 初始化单曲工作目录
- **状态**: `DONE`
- **目标**: 创建标准目录结构、音频指纹 `manifest.json` 与文稿模板
- **产出**: `songs/{safe_slug}/`
- **下一步**: 放入或确认 `raw/` 原音频 → 运行 `uv run music-analyze separate` 与 `analyze`
"""
        log_path.write_text(log_content, encoding="utf-8")

    analysis_md = song_dir / "analysis.md"
    if not analysis_md.exists():
        analysis_md.write_text(
            f"""# 音乐拆解文稿：{title or safe_slug}

> **核心听感命题**：待确立（例：为什么这首歌越听越急 / 副歌爆发力从何而来？）
> **基础信息**：调号 `TBD` · 拍号 `4/4` · BPM `TBD`

---

## 1. 段落结构总览
| 段落 | 起止时间 | 小节范围 | 核心看点（旋律 / 鼓点 / 配器） | 建议动画组件 |
| :--- | :--- | :--- | :--- | :--- |
| Intro | 00:00 - 00:00 | Bar 1 - ? | 待补充 | TopCommentary |

## 2. 旋律本身拆解
- 动机与音高轮廓：
- 切分 / 抢拍 / 音程张力：

## 3. 鼓点与节奏拆解
- 主体律动型（底鼓 / 军鼓 / 踩镲）：
- 过门加花（Fill）与休止设计：

## 4. 乐器拆分与织体层次
- 分轨进出时机（人声 / 钢琴 / 吉他 / 贝斯 / 鼓 / 其他）：
- 建议单独提出（Solo / 慢放）的亮点片段：

## 5. 视频分镜与顶部短评稿（参考 BV1dsqEBBE8Z）
- `00:00`：待补充
""",
            encoding="utf-8",
        )

    print(f"[new_song] Ready: {song_dir.relative_to(REPO_ROOT).as_posix()}")
    return song_dir


def main() -> int:
    parser = argparse.ArgumentParser(description="Create a new song workspace under songs/<slug>/.")
    parser.add_argument("slug", help="ASCII folder slug (e.g. yorushika_harudorobou).")
    parser.add_argument("--title", default="", help="Display song title.")
    parser.add_argument("--artist", default="", help="Artist or band name.")
    parser.add_argument("--audio", type=Path, default=None, help="Optional path to local audio file.")
    parser.add_argument(
        "--no-copy",
        action="store_true",
        help="Record audio fingerprint without copying the file into raw/.",
    )
    args = parser.parse_args()
    scaffold_song(
        slug=args.slug,
        title=args.title,
        artist=args.artist,
        audio_source=args.audio,
        copy_audio=not args.no_copy,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
