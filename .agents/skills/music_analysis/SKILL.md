---
name: music_analysis
description: >-
  End-to-end music breakdown analysis (melody, drums, 6-stem separation, harmony)
  and Premiere Pro / Jianying (剪映) ready Remotion visualization pipeline.
  Use when the user asks to analyze a song's melody, drum groove, or arrangement,
  isolate/slow down stems or sections, write a breakdown script, or generate
  beat-synced alpha/green-screen music animations (scrolling 5-line staff, drum
  16th-note grid, multi-track stem matrix, letterbox commentary & rhythm strips).
---

# `music_analysis` Workspace Skill (v0.1 Scaffold)

> **Status**: v0.1 baseline scaffolded alongside the repository toolchain. Refine this skill and its `references/` after each real song breakdown as patterns stabilize.
> **Governance**: Always obey `AGENTS.md` and `docs/AI_WORKFLOW_RULES.md` (step-by-step logging, analysis-first gate, local-only Git, on-demand code backup).
> **CRITICAL EXECUTION GATE**: **NEVER generate or render animations on Step 1.** Always complete **Stage A (Phases 0–2: audio analysis + written breakdown script `analysis.md`)** and present it to the user first. Only proceed to **Stage B (Phases 3–4: animation timeline curation & Remotion rendering)** when the user explicitly requests generating animations!

---

## Standard End-to-End Workflow

### Phase 0: Session Onboarding & Song Workspace Setup
1. Read `handoffs/LATEST_HANDOFF.md` and the latest `worklog/YYYY-MM-DD.md`.
2. Scaffold a clean song directory (raw audio in `songs/<slug>/raw/` is **strictly immutable**):
   ```powershell
   uv run python scripts/new_song.py <slug> --title "<歌名>" --artist "<歌手>" --audio "<本地音频路径>"
   ```
3. Append Step `S001` in `songs/<slug>/LOG.md` and log the milestone in `worklog/YYYY-MM-DD.md`.

### Phase 1: GPU 6-Stem Separation & Feature Extraction
1. Verify environment once per machine:
   ```powershell
   uv run music-analyze doctor
   ```
2. Separate into 6 Premiere-native 48kHz WAV stems (`vocals`, `drums`, `bass`, `guitar`, `piano`, `other`) + `mix_48k.wav`:
   ```powershell
   uv run music-analyze separate songs/<slug> --model htdemucs_6s
   ```
3. Extract BPM, beat offset, key, 16th-note drum hits, melody notes, and per-bar stem loudness:
   ```powershell
   uv run music-analyze analyze songs/<slug> --title "<歌名>" --artist "<歌手>"
   ```
   - Writes `songs/<slug>/analysis.auto.json` and initializes `songs/<slug>/project.json` (never overwrites an existing curated `project.json` unless `--overwrite-project` is explicitly passed after running `scripts/backup.py`).
   - If the user provides a curated `.mid` for exact textbook 5-line staff accuracy, import it via:
     ```powershell
     uv run music-analyze import-midi songs/<slug> <path/to/file.mid> --track melody
     ```

### Phase 2: Deep Musical Breakdown (Audio Listening + Data Verification)
Consult [references/ANALYSIS_FRAMEWORK.md](./references/ANALYSIS_FRAMEWORK.md):
1. Listen to both the full mix and key separated stems (`vocals`, `drums`, `bass`, `piano`, `guitar`) alongside `analysis.auto.json` to verify BPM, beat offset, key/modulations, and section boundaries.
2. Anchor the breakdown around a clear **perceptual thesis** (e.g. "为什么这首歌越听越急？" / "副歌张力如何层层推高？").
3. Write the structured human-readable script in `songs/<slug>/analysis.md` covering:
   - **旋律本身 (Melody)**: motif, contour, syncopation/anticipation, range expansion.
   - **鼓点与节奏 (Drums & Rhythm)**: kick/snare/hi-hat groove, fills, rests, density shift.
   - **乐器拆分与织体 (Stems & Instrumentation)**: track entries/exits, density contrast, isolated highlights.
   - **顶部短评与分镜 (Top Commentary & Widget Plan)**.
4. **STOP & DELIVER STAGE A**: Present the completed analysis and written script (`songs/<slug>/analysis.md`) to the user, log the milestone in `songs/<slug>/LOG.md` & `worklog/YYYY-MM-DD.md`, and wait for feedback. **Do NOT proceed to Phases 3–4 unless the user explicitly asks to generate animations (or audio clips/SRT).**

---

### Stage B (On-Demand Only): Phase 3 — Curate Timeline, Solo Excerpts & Subtitles
*(Run ONLY after the user explicitly asks to generate animations / clips.)*
1. Populate `songs/<slug>/project.json` (`sections`, `commentary`, `lyrics`, `chords`, `rhythmPatterns`, `audio.audioCues`, `audio.excerpts`) following `docs/DATA_SCHEMA.md` and [references/VISUAL_STYLE_GUIDE.md](./references/VISUAL_STYLE_GUIDE.md).
2. Export isolated / slow-motion 48kHz WAV clips (for Premiere Pro `A2` track):
   ```powershell
   uv run music-analyze extract-clips songs/<slug>
   ```
3. Export UTF-8 `.srt` subtitles (for Jianying 剪映 / Premiere Pro):
   ```powershell
   uv run music-analyze export-srt songs/<slug>
   ```
   *(If the user edits lyrics timing in Jianying, re-import with `uv run music-analyze import-srt songs/<slug> <edited.srt>`.)*

### Phase 4: Preview & Render Premiere-Ready Overlays
1. Interactive audio-synced review in Remotion Studio:
   ```powershell
   npm --prefix renderer run studio -- --public-dir=../songs/<slug>/stems
   ```
2. Render versioned exports under `songs/<slug>/exports/v<N>/` (never overwrite approved exports):
   - **Preview MP4 (with dynamic Solo/Mute audio)**:
     ```powershell
     npm --prefix renderer run render:preset -- --project songs/<slug>/project.json --preset preview --out songs/<slug>/exports/v1/preview.mp4
     ```
   - **Premiere Pro True-Alpha Overlay (`.mov`, ProRes 4444, recommended)**:
     ```powershell
     npm --prefix renderer run render:preset -- --project songs/<slug>/project.json --preset prores-alpha --out songs/<slug>/exports/v1/overlay_alpha.mov
     ```
   - **Green Screen Overlay (`.mp4`, `#00FF00` for Premiere Ultra Key / Jianying)**:
     ```powershell
     npm --prefix renderer run render:preset -- --project songs/<slug>/project.json --preset greenscreen --out songs/<slug>/exports/v1/overlay_greenscreen.mp4
     ```

### Phase 5: Verification & Logging
1. Verify outputs visually (frame inspection on representative sections) and verify audio sync + file existence.
2. Record exact parameters, render paths, and any newly discovered musical/visual lessons in `songs/<slug>/LOG.md` and `worklog/YYYY-MM-DD.md`.
3. Never commit `songs/*` to Git, never auto-push to GitHub, and only run `scripts/backup.py` (code-only) when explicitly requested by the user.
