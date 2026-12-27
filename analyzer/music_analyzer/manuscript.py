"""Read-only checks for song-time references and the versioned Markdown handoff."""
from __future__ import annotations

import re

V05_MARKER = "<!-- music_analysis:v0.5 -->"
STAMP = r"(?<![\d:])(\d{1,3}):([0-5]\d(?:\.\d+)?)(?![\d:])"
TIME = re.compile(STAMP)
RANGE = re.compile(STAMP + r"\s*(?:[-–—~～]|至|→)\s*" + STAMP)


def _seconds(minutes: str, seconds: str) -> float:
    return 60 * int(minutes) + float(seconds)


def check_script(script: str, duration: float) -> list[str]:
    """Check versioned tables while keeping legacy free-form manuscripts readable."""
    issues: list[str] = []
    if any(marker in script for marker in ("TBD", "待补充", "{{title}}")):
        return ["analysis.md: unfinished draft"]
    stamps = TIME.findall(script)
    if not stamps:
        issues.append("analysis.md: missing mm:ss time references")
    if any(_seconds(m, s) > duration + 0.1 for m, s in stamps):
        issues.append("analysis.md: timestamp beyond the end of the audio")
    for start_m, start_s, end_m, end_s in RANGE.findall(script):
        if _seconds(start_m, start_s) >= _seconds(end_m, end_s):
            issues.append(f"analysis.md: invalid range at {start_m}:{start_s}")

    v05 = V05_MARKER in script
    if not v05 and "<!-- music_analysis:v0.4 -->" not in script:
        return issues

    sections = re.split(r"(?m)^##[ \t]+[^\n]+$", script)[1:]
    if len(sections) != 6 or not all(s.strip() for s in sections):
        return issues + ["analysis.md: expected six nonempty sections"]

    def rows(number: int) -> list[list[str]]:
        lines = [line.strip() for line in sections[number - 1].splitlines() if line.strip().startswith("|")]
        return [[cell.strip().strip("`") for cell in line.strip("|").split("|")] for line in lines[2:]]

    for number in (2, 3, 5):
        timed_rows = rows(number)
        if not timed_rows:
            issues.append(f"analysis.md: section {number} needs a timed row")
        previous_end = 0.0
        for row in timed_rows:
            span = RANGE.fullmatch(row[0])
            if not span or len(row) < 2 or not all(row):
                issues.append(f"analysis.md: incomplete row or invalid time range in section {number}: {row[0]}")
                continue
            if number == 3:
                if v05 and len(row) != 5:
                    issues.append(f"analysis.md: expected time, headline, explanation, focus and visual at {row[0]}")
                start_m, start_s, end_m, end_s = span.groups()
                if _seconds(start_m, start_s) < previous_end:
                    issues.append(f"analysis.md: overlapping or unordered commentary at {row[0]}")
                previous_end = _seconds(end_m, end_s)
                if not 8 <= len(re.sub(r"\s+", "", row[1])) <= 20:
                    issues.append(f"analysis.md: commentary at {row[0]} must be 8–20 characters")

    axes = rows(4)
    for axis in ("旋律", "节奏", "和声", "配器", "综合张力"):
        if not any(axis in row[0] and len(row) >= 2 and all(row) for row in axes):
            issues.append(f"analysis.md: missing finding or limitation for {axis}")
    return issues
