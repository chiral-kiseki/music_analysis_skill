# Project AI Governance Rules (`music_analysis`)

This repository is a long-running music analysis and animation project. Every AI agent working in this workspace MUST follow the operational rules defined in `docs/AI_WORKFLOW_RULES.md`.

## Mandatory Protocol

1. **Start of Session (Read Before Acting)**:
   - When starting a fresh session, read `handoffs/LATEST_HANDOFF.md` and the latest entry in `worklog/` before making code or asset edits.
   - Check `songs/<slug>/LOG.md` when resuming work on a specific song.

2. **Step-by-Step Logging (每步记录规则)**:
   - Every meaningful milestone (environment change, script edit, stem separation, MIDI transcription/override, feature extraction, HTML preview, animation render, export, skill update) MUST append a structured step entry to:
     - `worklog/YYYY-MM-DD.md` (engineering & cross-song actions), AND
     - `songs/<slug>/LOG.md` (when working on a specific song).
   - Never leave silent edits or unrecorded parameter tweaks (BPM, offset, key, solo cues, render preset).

3. **Git Scope & Manual GitHub Upload Only (Git 范围与严禁自动上传)**:
   - Git tracks **ONLY the codebase and the `.agents/skills/music_analysis/` skill** (plus core repo docs/configs).
   - **ALL song analysis outputs, MIDI transcriptions, HTML previews, and raw audio (`songs/*`) plus local model weights (`.mt3_checkpoints/`) MUST NEVER be committed to Git** (enforced by `.gitignore`; always verify with `git status`).
   - **NEVER push or upload to GitHub automatically** (`git push`, `gh`, remote sync, etc. are strictly performed manually by the user).

4. **Backup Rules (备份规则 — 仅按用户明确要求执行)**:
   - **NEVER run `scripts/backup.py` automatically.** Only create a backup inside `backups/` when the user **explicitly asks for a backup**, and back up **code files only** (no song analysis outputs, no audio/video media).
   - NEVER overwrite or delete files inside `songs/<slug>/raw/` or user-curated `songs/<slug>/midi/overrides/`. Treat raw user audio and manual MIDI overrides as immutable.
   - Keep versioned exports (`exports/v1/`, `exports/v2/`, ...); never silently clobber a previously approved export.

5. **Handoff Rules (交接规则)**:
   - Do **NOT** suggest or force opening a new conversation just because context is growing.
   - Update `handoffs/LATEST_HANDOFF.md` only at major phase milestones, when the user explicitly requests a handoff, or when stopping on an external blocker.

6. **Three-Stage Execution Gate (三步走门控：先分轨扒谱与文稿 → 按需 HTML 实测 → 按需终稿渲染)**:
   - **Stage 1 (Default First Pass)**: Separate 6 stems + run neural/override MIDI transcription + compute MIR metrics + ears-on listening → deliver `songs/<slug>/analysis.md` (everyday-music-lover Style-A script + technical proof archive) and **STOP** for user review.
   - **Stage 2 (On User Request)**: Generate `songs/<slug>/style_a_cues.json` and the borderless 16:9 interactive `songs/<slug>/preview.html` (driven by real `midi/score.json`) for live audio-synced testing (pure black / green screen).
   - **Stage 3 (On User Request)**: Curate `songs/<slug>/project.json`, export Premiere 48kHz Solo/slow-mo clips & Jianying `.srt` subtitles, and run Remotion rendering (`prores-alpha` / `greenscreen` / `preview`).

7. **GitHub Shareability & Relative Paths**:
   - All scripts, configs, documentation, and `.agents/skills/music_analysis/` MUST use repo-relative paths—never hardcode machine-specific absolute paths (`D:\...`, `C:\Users\...`).

For complete procedures and templates, read `docs/AI_WORKFLOW_RULES.md`.
