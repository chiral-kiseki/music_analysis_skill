"""Snapshot backup utility for lightweight project metadata, code, logs, and song configs.

Never archives bulky/copyrighted media (raw audio, stems, video renders, .venv, node_modules).
Stores timestamped ZIP snapshots with SHA-256 manifest in `backups/`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
BACKUPS_DIR = REPO_ROOT / "backups"

# Directories/files to always capture (relative to REPO_ROOT)
INCLUDE_ROOTS = [
    "AGENTS.md",
    "README.md",
    "pyproject.toml",
    ".gitignore",
    "docs",
    "worklog",
    "handoffs",
    "scripts",
    "analyzer",
    ".agents",
    "renderer/package.json",
    "renderer/tsconfig.json",
    "renderer/remotion.config.ts",
    "renderer/scripts",
    "renderer/src",
]

# Allowed lightweight file suffixes inside songs/<slug>/
SONG_LIGHT_SUFFIXES = {".json", ".md", ".srt", ".txt", ".mid", ".midi", ".musicxml", ".xml", ".yaml", ".yml"}
SKIP_DIR_NAMES = {"__pycache__", ".venv", "node_modules", ".remotion", "out", "build", "raw", "stems", "clips", "exports", "cache"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def get_git_commit() -> str:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        return res.stdout.strip() if res.returncode == 0 else "uncommitted"
    except Exception:
        return "unknown"


def collect_files() -> list[Path]:
    files: list[Path] = []
    seen: set[Path] = set()

    def add_path(p: Path) -> None:
        if not p.exists():
            return
        if p.is_file():
            if p not in seen:
                seen.add(p)
                files.append(p)
        elif p.is_dir():
            for child in sorted(p.rglob("*")):
                if any(part in SKIP_DIR_NAMES for part in child.relative_to(REPO_ROOT).parts):
                    continue
                if child.is_file() and child not in seen:
                    seen.add(child)
                    files.append(child)

    for rel in INCLUDE_ROOTS:
        add_path(REPO_ROOT / rel)

    songs_dir = REPO_ROOT / "songs"
    if songs_dir.is_dir():
        for child in sorted(songs_dir.rglob("*")):
            rel_parts = child.relative_to(REPO_ROOT).parts
            if any(part in SKIP_DIR_NAMES for part in rel_parts):
                continue
            if child.is_file() and child.suffix.lower() in SONG_LIGHT_SUFFIXES:
                if child not in seen:
                    seen.add(child)
                    files.append(child)

    return sorted(files)


def sanitize_reason(reason: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "-", reason.strip()).strip("-")
    return cleaned[:48] or "snapshot"


def prune_old_backups(keep: int) -> list[str]:
    removed: list[str] = []
    if keep <= 0:
        return removed
    zips = sorted(BACKUPS_DIR.glob("backup_*.zip"), key=lambda p: p.stat().st_mtime, reverse=True)
    for old in zips[keep:]:
        old.unlink()
        removed.append(old.name)
    return removed


def create_backup(reason: str, keep: int) -> Path:
    BACKUPS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_reason = sanitize_reason(reason)
    zip_path = BACKUPS_DIR / f"backup_{ts}_{safe_reason}.zip"

    files = collect_files()
    manifest_entries = []
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for f in files:
            rel = f.relative_to(REPO_ROOT).as_posix()
            zf.write(f, arcname=rel)
            manifest_entries.append(
                {
                    "path": rel,
                    "bytes": f.stat().st_size,
                    "sha256": sha256_file(f),
                }
            )
        manifest = {
            "createdAt": datetime.now(timezone.utc).isoformat(),
            "reason": reason,
            "gitCommit": get_git_commit(),
            "fileCount": len(manifest_entries),
            "files": manifest_entries,
        }
        zf.writestr("BACKUP_MANIFEST.json", json.dumps(manifest, indent=2, ensure_ascii=False))

    removed = prune_old_backups(keep)
    print(f"[backup] Created: {zip_path.relative_to(REPO_ROOT).as_posix()} ({len(files)} files)")
    if removed:
        print(f"[backup] Pruned {len(removed)} old backup(s): {', '.join(removed)}")
    return zip_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Create a lightweight metadata & code backup snapshot.")
    parser.add_argument("--reason", default="manual", help="Short slug describing why this backup was taken.")
    parser.add_argument("--keep", type=int, default=20, help="Maximum number of recent backup ZIPs to keep.")
    args = parser.parse_args()
    create_backup(reason=args.reason, keep=args.keep)
    return 0


if __name__ == "__main__":
    sys.exit(main())
