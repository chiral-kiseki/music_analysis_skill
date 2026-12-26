# Project AI Governance Rules (`music_analysis`)

This repository is a long-running music analysis and animation project. Every AI agent working in this workspace MUST follow the operational rules defined in `docs/AI_WORKFLOW_RULES.md`.

## Mandatory Protocol

1. **Start of Session (Read Before Acting)**:
   - When starting a fresh session, read `handoffs/LATEST_HANDOFF.md` and the latest entry in `worklog/` before making code or asset edits.
   - Check `songs/<slug>/LOG.md` when resuming work on a specific song.

2. **Step-by-Step Logging (每步记录规则)**:
   - Every meaningful milestone (environment change, script edit, stem separation, feature extraction, score correction, animation render, export, skill update) MUST append a structured step entry to:
     - `worklog/YYYY-MM-DD.md` (engineering & cross-song actions), AND
     - `songs/<slug>/LOG.md` (when working on a specific song).
   - Never leave silent edits or unrecorded parameter tweaks (BPM, offset, key, solo cues, render preset).

3. **Git Scope & Manual GitHub Upload Only (Git 范围与严禁自动上传)**:
   - Git tracks **ONLY the codebase and the `.agents/skills/music_analysis/` skill** (plus core repo docs/configs).
   - **ALL song analysis outputs and raw audio (`songs/*`) MUST NEVER be committed to Git** (enforced by `.gitignore`; always verify with `git status`).
   - **NEVER push or upload to GitHub automatically** (`git push`, `gh`, remote sync, etc. are strictly performed manually by the user).

4. **Backup Rules (备份规则 — 仅按用户明确要求执行)**:
   - **NEVER run `scripts/backup.py` automatically.** Only create a backup inside `backups/` when the user **explicitly asks for a backup**, and back up **code files only** (no song analysis outputs, no audio/video media).
   - NEVER overwrite or delete files inside `songs/<slug>/raw/`. Treat raw user audio as immutable.
   - Keep versioned exports (`exports/v1/`, `exports/v2/`, ...); never silently clobber a previously approved export.

5. **Handoff Rules (交接规则)**:
   - Do **NOT** suggest or force opening a new conversation just because context is growing.
   - Update `handoffs/LATEST_HANDOFF.md` only at major phase milestones, when the user explicitly requests a handoff, or when stopping on an external blocker.

6. **Analysis & Script First Gate (先分析与文稿，按需再生成动画)**:
   - For every new song, **NEVER start generating or rendering animations on the first pass**.
   - Stage 1 MUST stop after producing the musical breakdown analysis and written script (`songs/<slug>/analysis.md`, plus stem/feature data as needed) and presenting it to the user.
   - Only curate animation timelines or run Remotion rendering when the user **explicitly asks to generate animations**.

7. **GitHub Shareability & Relative Paths**:
   - All scripts, configs, documentation, and `.agents/skills/music_analysis/` MUST use repo-relative paths—never hardcode machine-specific absolute paths (`D:\...`, `C:\Users\...`).

For complete procedures and templates, read `docs/AI_WORKFLOW_RULES.md`.
