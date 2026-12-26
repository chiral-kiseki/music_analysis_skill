"""On-demand code-only backup utility (run ONLY when explicitly requested by the user).

Archives ONLY code engineering files and the workspace Skill into a timestamped ZIP
under `backups/`. Excludes all song workspaces, analysis outputs, raw/separated audio,
video renders, logs, handoffs, .venv, and node_modules.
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

# Strictly code engineering & skill files only (NO songs/, NO media, NO logs)
INCLUDE_CODE_ROOTS = [
    "pyproject.toml",
    "scripts",
    "analyzer",
    "renderer/package.json",
    "renderer/tsconfig.json",
    "renderer/remotion.config.ts",
    "renderer/scripts",
    "renderer/src",
    ".agents/skills",
]

CODE_SUFFIXES = {
    ".py",
    ".ts",
    ".tsx",
    ".js",
    ".mjs",
    ".cjs",
    ".json",
    ".toml",
    ".css",
    ".md",
    ".sh",
    ".ps1",
}

SKIP_DIR_NAMES = {
    "__pycache__",
    ".venv",
    "node_modules",
    ".remotion",
    "out",
    "build",
    "songs",
    "backups",
    "worklog",
    "handoffs",
}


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


def collect_code_files() -> list[Path]:
    files: list[Path] = []
    seen: set[Path] = set()

    def add_path(p: Path) -> None:
        if not p.exists():
            return
        if p.is_file():
            if p not in seen and p.suffix.lower() in CODE_SUFFIXES:
                seen.add(p)
                files.append(p)
        elif p.is_dir():
            for child in sorted(p.rglob("*")):
                if any(part in SKIP_DIR_NAMES for part in child.relative_to(REPO_ROOT).parts):
                    continue
                if child.is_file() and child.suffix.lower() in CODE_SUFFIXES and child not in seen:
                    seen.add(child)
                    files.append(child)

    for rel in INCLUDE_CODE_ROOTS:
        add_path(REPO_ROOT / rel)

    return sorted(files)


def sanitize_reason(reason: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "-", reason.strip()).strip("-")
    return cleaned[:48] or "code-backup"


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

    files = collect_code_files()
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
            "scope": "code-and-skill-only",
            "reason": reason,
            "gitCommit": get_git_commit(),
            "fileCount": len(manifest_entries),
            "files": manifest_entries,
        }
        zf.writestr("BACKUP_MANIFEST.json", json.dumps(manifest, indent=2, ensure_ascii=False))

    removed = prune_old_backups(keep)
    print(f"[backup] Created code-only snapshot: {zip_path.relative_to(REPO_ROOT).as_posix()} ({len(files)} files)")
    if removed:
        print(f"[backup] Pruned {len(removed)} old backup(s): {', '.join(removed)}")
    return zip_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Create an on-demand code-only backup snapshot in backups/.")
    parser.add_argument("--reason", default="manual", help="Short slug describing why this backup was requested.")
    parser.add_argument("--keep", type=int, default=20, help="Maximum number of recent backup ZIPs to keep.")
    args = parser.parse_args()
    create_backup(reason=args.reason, keep=args.keep)
    return 0


if __name__ == "__main__":
    sys.exit(main())
