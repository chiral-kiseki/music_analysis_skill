---
name: music_analysis
description: >-
  Three-stage music breakdown & synchronized visualization pipeline: (1) GPU 6-stem separation +
  neural/override MIDI transcription (Basic Pitch ONNX + ADTOF-pytorch) + MIR musicology analysis
  producing everyday-music-lover Style-A commentary scripts; (2) borderless 16:9 interactive HTML
  audio-synced preview (pure black / green screen, left-half MIDI piano roll, LED beat sequencer,
  loudness/soundbox deck, Chinese lyrics); (3) on-demand Premiere Pro / Jianying Remotion overlays
  & Solo slow-mo clips. Use when analyzing a song, transcribing stems to MIDI, writing Style-A
  breakdown scripts, building 16:9 HTML sync previews, or rendering Premiere overlays.
---

# `music_analysis` Workspace Skill (v0.3 Three-Stage Production Edition)

> **Governance**: Always obey `AGENTS.md` and `docs/AI_WORKFLOW_RULES.md`:
> - **Three-Stage Gated Execution (三步走硬门控)**:
>   - **Stage 1 (Default First Pass — Always Stop After Delivery)**: Separate 6 stems + run neural MIDI transcription + compute MIR metrics + ears-on listening → deliver `songs/<slug>/analysis.md` (everyday-music-lover Style-A script + technical proof archive). **NEVER skip ahead to HTML or Remotion without user approval.**
>   - **Stage 2 (On User Request)**: Generate `songs/<slug>/style_a_cues.json` & borderless 16:9 synchronized `songs/<slug>/preview.html` driven by real MIDI (`midi/score.json`) for live audio testing (pure black / green screen).
>   - **Stage 3 (On User Request)**: Curate `songs/<slug>/project.json`, export Premiere 48kHz Solo/slow-mo clips & Jianying `.srt` subtitles, and render versioned Remotion overlays (`prores-alpha` / `greenscreen` / `preview`).
> - **Git & Backup**: NEVER commit `songs/*` or `.mt3_checkpoints/` to Git; NEVER auto-push to GitHub; ONLY run `scripts/backup.py` (code-only) when explicitly requested by the user.
> - **Step Logging**: Record every milestone, verified parameter, and MIDI override in `songs/<slug>/LOG.md` and `worklog/YYYY-MM-DD.md`.

---

## Core Analytical & Writing Standard (内硬外通)

1. **Rigorous Under the Hood (后台实证绝不糊弄)**:
   - Every claim MUST come from **real 6-stem separation + real neural/override MIDI transcription + measurable MIR metrics + direct ears-on stem listening**.
   - **FORBIDDEN** empty filler: *"这里很燃 / 情绪爆发 / 旋律好听 / 很有层次"*.
   - Analyze every song through the **5 Research-Backed Axes** in [references/ANALYSIS_FRAMEWORK.md](./references/ANALYSIS_FRAMEWORK.md) & [references/THEORY_AND_MIR_TOOLKIT.md](./references/THEORY_AND_MIR_TOOLKIT.md):
     1. Melody & Expectation (Narmour I-R / Huron ITPRA / Temperley Register & Melodic-Harmonic Divorce)
     2. Groove, Syncopation & Microtiming (Longuet-Higgins & Lee / Witek / Temperley Anticipation / Senn)
     3. Form-as-Harmony & Tonal Tension (Nobile Functional Circuits / Chew Tonal Tension / Modal Mixture)
     4. 3D Soundbox & 6-Stem Orchestration (Allan Moore Width/Height/Depth / McAdams Blend vs Segregation)
     5. Parametric Tension Convergence (Farbood multi-parameter alignment vs decoupling)
2. **Everyday Music-Lover Copy On Screen (前台画面通俗好懂)**:
   - Target viewers are **ordinary music fans wanting to know WHY a song feels so good**.
   - Keep academic formulas & raw numbers (`Farbood Z`, `r=0.98`, `Side/Mid dB`, `LHL`, `Spectral Centroid`) inside the technical archive of `analysis.md` and `metrics.json`.
   - On screen (Style-A headlines, top-right explainers, HTML/video readouts), translate them into **vivid, plain Chinese** (e.g. *"贝斯整整消失了 26 秒！声音被收窄到正中间，像挤在早高峰车厢里"* / *"副歌炸开！主唱拔高整整一个八度，声音瞬间铺满双耳"*).
3. **Unified True MIDI Score First (绝不用粗糙频谱糊弄音符)**:
   - NEVER draw piano-roll notes or drum tracks from naive CQT peak-picking or raw frequency bandpass filters (which turn distorted guitar harmonics into messy ghost lines and leak snare/kick into fake tom hits).
   - ALWAYS generate `songs/<slug>/midi/score.json` via `music-analyze transcribe`, audition the L/R stereo MP3s by ear, and support seamless manual/external `.mid` overrides in `songs/<slug>/midi/overrides/`.

---

## Stage 1 (Default First Pass): Stems + Neural MIDI Transcription + Style-A Script

### 1.1 Scaffold Song Workspace (Immutable Raw Audio)
```powershell
.venv\Scripts\python.exe scripts/new_song.py <slug> --title "<歌名>" --artist "<歌手>" --audio "<本地音频路径>"
```

### 1.2 GPU 6-Stem Separation (Premiere 48kHz WAV)
```powershell
.venv\Scripts\python.exe -m music_analyzer.cli separate songs/<slug> --model htdemucs_6s
```

### 1.3 Multi-Track Neural MIDI Transcription & Override Layer
```powershell
# Default proven hybrid engine: Basic Pitch (ONNX) + instrument cleanup + ADTOF-pytorch neural drums
.venv\Scripts\python.exe -m music_analyzer.cli transcribe songs/<slug> --bpm <BPM> --export-auditions
```
- Outputs:
  - `songs/<slug>/midi/auto/{vocals,guitar,bass,drums,piano}.mid`
  - `songs/<slug>/midi/full_band.mid` (drag directly into DAW / MuseScore to inspect)
  - `songs/<slug>/midi/score.json` (single source of truth for HTML preview & Remotion)
  - `songs/<slug>/midi/auditions/audition_*.mp3` (Left = real stem, Right = MIDI synth for ear QA)
- **Manual / External MIDI Override**: Drop any curated `.mid` into `songs/<slug>/midi/overrides/<track>.mid` or run:
  ```powershell
  .venv\Scripts\python.exe -m music_analyzer.cli import-track-midi songs/<slug> guitar path/to/curated_guitar.mid
  ```
  Overrides are never clobbered by `transcribe` and always take priority in `score.json`, HTML, and Remotion.

### 1.4 Quantitative MIR Metrics & Baseline Project Sync
```powershell
.venv\Scripts\python.exe -m music_analyzer.cli metrics songs/<slug> --export-previews
.venv\Scripts\python.exe -m music_analyzer.cli analyze songs/<slug> --title "<歌名>" --artist "<歌手>" --bpm <BPM> --key "<Key>"
```
- Once section boundaries are confirmed, re-run `metrics` with `--sections-json songs/<slug>/sections_windows.json` for exact per-section tables.

### 1.5 Direct Ears-On Verification (Mix + Stems + MIDI Auditions)
- Listen to the full mix (`raw/*`), isolated stem previews (`cache/previews/*_preview.mp3`), AND MIDI L/R auditions (`midi/auditions/audition_*.mp3`) via `read_file` (`AudioOptions`) to verify:
  - Real musical micro-details (breaths, harmony entries, ghost notes, bass slides, guitar solos/voicings, exact lyric timestamps);
  - Zero phantom notes in silent dropouts and accurate note/drum transcription.

### 1.6 Deliver `songs/<slug>/analysis.md` & STOP
Include in `analysis.md`:
1. 核心听感命题 + 实测技术档案（调号、长程校准 BPM、真实编制、动态跨度、音区跃迁）
2. **风格 A：面向普通乐迷的实时短评与画面提示时间轴**（8–20 字通俗金句 + 精准时间戳 + 和弦/节奏型/乐器开关 + 歌词时间点）
3. 全曲段落结构与声箱/张力对比总表
4. 五维技术实证拆解（面向深度读者/乐手的底层原理档案）
5. 黄金「单独提出 / 慢放」Solo 切片清单（4–6 段）

**STOP HERE**: Append logs to `songs/<slug>/LOG.md` & `worklog/YYYY-MM-DD.md`, verify `git status` shows zero `songs/*`, and present `analysis.md` + MIDI audition files to the user. Wait for confirmation before Stage 2.

---

## Stage 2 (On User Request): 16:9 Borderless Interactive HTML Sync Preview

1. Author `songs/<slug>/style_a_cues.json` containing:
   - `meta` (`title`, `artist`, `bpm`, `keySignature`, `beatOffsetSec`)
   - `sections` (accessible music-lover `name`, `tag`, `proofLabel`, `proofBody`, `accentColor`, `tensionZ`, `vocalLabel`, `vocalHeightPct`, `instrumentalHint`)
   - `cues` (punchy 8–20 char everyday-music-lover top commentary lines)
   - `lyrics` (exact beat-synced **Chinese main lyrics `zh`** + optional subtle original-language line `jp`/`en`)
   - `rhythmPatterns` (16-step groove patterns `x / o / + / - / |` with plain-language instrument & feel labels)
   - `chordGroups` (beat-highlighted chord strips with plain emotional role tags)
2. Build standalone `songs/<slug>/preview.html` (auto-reads `midi/score.json` & refreshes any `midi/overrides/*.mid`):
   ```powershell
   .venv\Scripts\python.exe -m music_analyzer.cli export-html songs/<slug>
   ```
3. Follow all layout, palette, and borderless rules in [references/VISUAL_STYLE_GUIDE.md](./references/VISUAL_STYLE_GUIDE.md):
   - 100% borderless modules across 1920×1080;
   - Unified static `#38bdf8` UI palette — **ONLY** the bottom segmented progress bar and active highlighted chord change color per section;
   - Sleek 16-step LED groove sequencer + 4-beat pulse pills (no ugly ASCII);
   - Left-half MIDI timeline (`0–960px`, playhead at `x=290px`, `130px` left history gap, fading to `0%` at exact screen center `50%`, leaving right half `50–100%` 100% unobstructed);
   - Background toggle: Pure Black (`#000000`), Full Green Screen (`#00FF00`), Letterbox + Green Screen, Widescreen Preview; local audio file sync + `Space` / `←→` / `H` / `F` shortcuts.
4. Capture and visually inspect representative 1920×1080 screenshots (black + green screen across quiet/climax/bridge sections) before presenting to the user. Log step & wait for user approval before Stage 3.

---

## Stage 3 (On-Demand Final Delivery): Remotion Overlays, Solo Clips & Jianying SRT

*(Run ONLY after user explicitly requests final Premiere / Jianying render exports.)*

1. Curate `songs/<slug>/project.json` following `docs/DATA_SCHEMA.md` (MIDI notes & drum hits flow automatically from `midi/score.json`).
2. Export Premiere 48kHz WAV Solo/slow-mo clips and Jianying `.srt` subtitles:
   ```powershell
   .venv\Scripts\python.exe -m music_analyzer.cli extract-clips songs/<slug>
   .venv\Scripts\python.exe -m music_analyzer.cli export-srt songs/<slug>
   ```
3. Preview & render versioned overlays (`songs/<slug>/exports/v<N>/`):
   ```powershell
   npm --prefix renderer run studio -- --public-dir=../songs/<slug>/stems
   npm --prefix renderer run render:preset -- --project songs/<slug>/project.json --preset prores-alpha --out songs/<slug>/exports/v1/overlay_alpha.mov
   npm --prefix renderer run render:preset -- --project songs/<slug>/project.json --preset greenscreen --out songs/<slug>/exports/v1/overlay_greenscreen.mp4
   npm --prefix renderer run render:preset -- --project songs/<slug>/project.json --preset preview --out songs/<slug>/exports/v1/preview.mp4
   ```
4. Visually inspect representative rendered frames (`remotion still` + `read_file`) and log exact render parameters to `songs/<slug>/LOG.md` & `worklog/YYYY-MM-DD.md`.
