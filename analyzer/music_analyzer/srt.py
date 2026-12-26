"""SRT subtitle export/import for Jianying (剪映) and Premiere Pro."""

from __future__ import annotations

import re
from pathlib import Path

from .schema import CommentaryItem, LyricLine


def format_srt_timestamp(sec: float) -> str:
    ms_total = max(0, int(round(sec * 1000)))
    hours, rem = divmod(ms_total, 3600_000)
    minutes, rem = divmod(rem, 60_000)
    seconds, millis = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{millis:03d}"


def parse_srt_timestamp(ts: str) -> float:
    m = re.match(r"(\d+):(\d+):(\d+)[,.](\d+)", ts.strip())
    if not m:
        raise ValueError(f"Invalid SRT timestamp: {ts}")
    h, mi, s, ms = (int(x) for x in m.groups())
    return h * 3600.0 + mi * 60.0 + s + ms / 1000.0


def export_lyrics_srt(lyrics: list[LyricLine], out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    blocks: list[str] = []
    for idx, line in enumerate(lyrics, start=1):
        body = line.text if not line.translation else f"{line.text}\n{line.translation}"
        blocks.append(f"{idx}\n{format_srt_timestamp(line.startSec)} --> {format_srt_timestamp(line.endSec)}\n{body}\n")
    out_path.write_text("\n".join(blocks), encoding="utf-8-sig")
    return out_path


def export_commentary_srt(items: list[CommentaryItem], out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    blocks: list[str] = []
    for idx, item in enumerate(items, start=1):
        body = item.text if not item.subtext else f"{item.text}\n{item.subtext}"
        blocks.append(f"{idx}\n{format_srt_timestamp(item.startSec)} --> {format_srt_timestamp(item.endSec)}\n{body}\n")
    out_path.write_text("\n".join(blocks), encoding="utf-8-sig")
    return out_path


def import_lyrics_srt(srt_path: Path) -> list[LyricLine]:
    raw = srt_path.read_text(encoding="utf-8-sig").strip()
    if not raw:
        return []
    blocks = re.split(r"\r?\n\r?\n+", raw)
    lines: list[LyricLine] = []
    for block in blocks:
        parts = [p.strip() for p in block.splitlines() if p.strip()]
        if len(parts) < 3:
            continue
        time_line = parts[1] if "-->" in parts[1] else parts[0]
        if "-->" not in time_line:
            continue
        start_s, end_s = [t.strip() for t in time_line.split("-->", 1)]
        text_lines = parts[2:] if "-->" in parts[1] else parts[1:]
        lines.append(
            LyricLine(
                startSec=round(parse_srt_timestamp(start_s), 3),
                endSec=round(parse_srt_timestamp(end_s), 3),
                text=text_lines[0],
                translation=text_lines[1] if len(text_lines) > 1 else "",
            )
        )
    return lines
