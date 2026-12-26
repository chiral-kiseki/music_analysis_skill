# Project AI Governance Rules (`music_analysis`)

This repository is a long-running, multi-session music analysis and animation project. Every AI agent working in this workspace MUST follow the operational rules defined in `docs/AI_WORKFLOW_RULES.md`.

## Mandatory Session Protocol

1. **Start of Session (Read Before Acting)**:
   - Read `handoffs/LATEST_HANDOFF.md` and the latest entry in `worklog/` before making any code, analysis, or asset edits.
   - Verify whether any active song workspace under `songs/<slug>/` has a `LOG.md` with open items.

2. **Step-by-Step Logging (每步记录规则)**:
   - Every meaningful milestone (environment change, script edit, stem separation, feature extraction, score correction, animation render, export, skill update) MUST append a structured step entry to:
     - `worklog/YYYY-MM-DD.md` (engineering & cross-song actions), AND
     - `songs/<slug>/LOG.md` (when working on a specific song).
   - Never leave silent edits or unrecorded parameter tweaks (BPM, offset, key, solo cues, render preset).

3. **Backup Before Mutating or Re-running (备份规则)**:
   - NEVER overwrite or delete files inside `songs/<slug>/raw/`. Treat raw user audio as immutable.
   - Before modifying an existing `song_project.json`, manually curated score/lyrics, or refactoring renderer templates, run `uv run python scripts/backup.py --reason "<short-reason>"` (or commit a clean Git checkpoint).
   - Keep versioned exports (`exports/v1/`, `exports/v2/`, ...); never silently clobber a previously approved export.
   - Never commit copyrighted raw audio, separated stems, or large rendered video files to Git (`.gitignore` enforces this; verify with `git status` before every commit).

4. **End-of-Session Handoff (交接规则)**:
   - Before ending a session or switching major phases, update `handoffs/LATEST_HANDOFF.md` (and archive a dated copy under `handoffs/`) following `handoffs/TEMPLATE.md`, including exact verified commands, file paths, open decisions, and the exact next action.

5. **GitHub Shareability & Relative Paths**:
   - All scripts, configs, documentation, and `.agents/skills/music_analysis/` MUST use repo-relative paths—never hardcode machine-specific absolute paths (`D:\...`, `C:\Users\...`).

For complete procedures, templates, and recovery steps, read `docs/AI_WORKFLOW_RULES.md`.
