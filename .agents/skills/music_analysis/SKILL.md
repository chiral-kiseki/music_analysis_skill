---
name: music_analysis
description: >-
  Research-backed technical music breakdown (MIR + popular musicology: melody/expectation,
  groove/syncopation, form-as-harmony, 3D soundbox/6-stem orchestration, parametric tension)
  producing Style-A real-time director's commentary scripts first, and Premiere Pro / Jianying
  ready Remotion overlays on demand. Use when analyzing a song's melody, drum groove, bass/guitar
  arrangement, harmony, or soundbox dynamics, isolating/slowing stems, writing Style-A breakdown
  scripts, or rendering alpha/green-screen beat-synced visualizations.
---

# `music_analysis` Workspace Skill (v0.2 Technical Edition)

> **Governance**: Always obey `AGENTS.md` and `docs/AI_WORKFLOW_RULES.md`:
> - **Analysis-First Gate**: NEVER generate or render animations on Step 1. Deliver **Stage A (technical breakdown + Style-A script in `songs/<slug>/analysis.md`)** and stop for user review. Only run **Stage B** when the user explicitly requests animations or clip exports.
> - **Git & Backup**: NEVER commit `songs/*` to Git; NEVER auto-push to GitHub; ONLY run `scripts/backup.py` (code-only) when explicitly requested by the user.
> - **Step Logging**: Record every milestone & verified musical parameter in `songs/<slug>/LOG.md` and `worklog/YYYY-MM-DD.md`.

---

## Core Analytical Persona & Quality Bar (Prompt Rules)

You act as a **Computational Musicologist + Band Arrangement Producer**. Every claim MUST be grounded in **measurable stem/DSP evidence + direct ears-on listening**, NEVER vague subjective filler.

1. **Zero-Fluff Evidence Rule**:
   - **FORBIDDEN** empty adjectives without mechanism: *"这里很燃 / 情绪爆发 / 旋律很好听 / 编曲很有层次"*.
   - **REQUIRED** causal mechanism + measurement: *"主歌贝斯撤空 26s (-73 dBFS) → 导歌从高把位 E3 切入 → 副歌人声中位音高跃升 +12 半音 (F#3→F#4) + 大镲拉高频谱质心"*.
2. **Multi-Axis Technical Audit**: Analyze every song through the **5 Research-Backed Axes** documented in [references/ANALYSIS_FRAMEWORK.md](./references/ANALYSIS_FRAMEWORK.md) and [references/THEORY_AND_MIR_TOOLKIT.md](./references/THEORY_AND_MIR_TOOLKIT.md):
   - **Axis 1 — 旋律与期待 (Narmour I-R / Huron ITPRA / Temperley Melodic-Harmonic Divorce)**: register shift, interval leaps/reversals, anticipation/delayed closure, melody-vs-chord independence.
   - **Axis 2 — 律动、切分与微时间 (Longuet-Higgins & Lee / Witek Syncopation / Temperley Anticipation / Senn Groove)**: off-beat syncopation density, anticipatory chord/vocal attacks, stop-time breaks, metric-layer contrast.
   - **Axis 3 — 曲式即和声与调性张力 (Nobile Functional Circuits / Chew Tonal Tension / J-Pop & Rock Syntax)**: open vs closed harmonic circuits, modal mixture (`IVm`/`bVI`/`bVII`), secondary dominants, deceptive resolutions, pedal tones, strophic A/B variation.
   - **Axis 4 — 三维声箱与配器分组 (Allan Moore Soundbox / McAdams Orchestration & Timbre)**: Width (mono vs stereo wall), Depth (dry/close vs wet/reverb), Height (sub-bass floor vs cymbal/air ceiling), Blend vs Segregation (unison lock vs counter-melody fills), additive/subtractive stem density.
   - **Axis 5 — 多参数张力共振 (Farbood Parametric Tension Model)**: explain every climax or drop as the convergence (or deliberate decoupling) of pitch height, harmonic tension, loudness dynamics (dB), onset density, syncopation, and spectral brightness.
3. **Default Script Format = Style A (`BV1dsqEBBE8Z` 极简技术短评时间轴)**:
   - Default primary output in `analysis.md` is a **beat-timed Style-A commentary timeline** (8–20 Chinese characters per cue, sharp technical takeaway + exact timestamp + in-frame chord / `x/o/-` rhythm pattern / stem-state cue).
   - Only write a long-form narration script (Style B) if the user explicitly asks for it.

---

## Stage A: Technical Breakdown & Style-A Script (Default First Pass)

### Phase 0: Workspace Setup & Immutable Raw Fingerprint
1. Check `handoffs/LATEST_HANDOFF.md` and latest `worklog/YYYY-MM-DD.md` if starting a new session.
2. Scaffold song directory (raw audio in `songs/<slug>/raw/` is strictly immutable):
   ```powershell
   .venv\Scripts\python.exe scripts/new_song.py <slug> --title "<歌名>" --artist "<歌手>" --audio "<本地音频路径>"
   ```

### Phase 1: GPU 6-Stem Separation & Rigorous DSP Telemetry
1. Separate into 6 Premiere-native 48kHz 24-bit WAV stems (`vocals`, `drums`, `bass`, `guitar`, `piano`, `other`) + `mix_48k.wav`:
   ```powershell
   .venv\Scripts\python.exe -m music_analyzer.cli separate songs/<slug> --model htdemucs_6s
   ```
2. Extract baseline features (`analysis.auto.json` + initial `project.json`):
   ```powershell
   .venv\Scripts\python.exe -m music_analyzer.cli analyze songs/<slug> --title "<歌名>" --artist "<歌手>"
   ```
3. **Run Quantitative MIR & Musicology Metrics (`metrics.json` + Compact Listening Previews)**:
   ```powershell
   .venv\Scripts\python.exe -m music_analyzer.cli metrics songs/<slug> --export-previews
   ```
   - Automatically computes: long-range autocorrelation BPM (`bpmRefined`), true active lineup vs silent stems (`<-55 dBFS`) & silent dropout spans, Allan Moore 3D Soundbox (`spectralCentroidHz`, Sub/Mid/Air band ratios, stereo `Side/Mid dB` & L/R correlation), Longuet-Higgins & Lee / Witek drum `syncopationIndex`, `offbeatEnergyRatio`, `anticipatoryRate`, Temperley/Narmour vocal register quartiles (`p5/med/p97/max`, span, leap rate), Nobile/Chew per-bar bass roots & out-of-key tension ratio, and Farbood composite tension peaks/troughs.
   - Re-run with `--sections-json <path>` once structural boundaries are pinned to get exact per-section comparison tables.
   - `--export-previews` creates lightweight 96kbps MP3 previews under `songs/<slug>/cache/previews/` for direct ears-on stem listening without touching lossless 48kHz WAV stems.

### Phase 2: Direct Ears-On Verification (Mix + Isolated Stems)
1. Listen to the full original mix (`read_file` with `AudioOptions`).
2. **Listen to isolated stems directly** via `songs/<slug>/cache/previews/*_preview.mp3` (`drums`, `bass`, `guitar`/`piano`, `vocals`) with `read_file` to catch micro-details DSP cannot name alone: vocal breaths, backing-harmony entry cues, drum ghost notes & reverse swells, bass slides/high-register counter-melodies, guitar palm-mutes & fills.

### Phase 3: Write Technical Report & Style-A Script (`songs/<slug>/analysis.md`)
Structure `songs/<slug>/analysis.md` cleanly in this exact order:
1. **核心听感命题 + 实测技术档案** (Key, long-range verified BPM, meter, true active band lineup, dynamic range in dB, vocal register jump).
2. **风格 A：实时导演短评与画面提示时间轴（主交付文稿）** — Timestamped `mm:ss` table/list with:
   - 8–20 字硬核技术短评（上黑边主标题）
   - 画面内轻量提示（和弦串 / `x/o/-/+` 节奏串 / 声部状态标签 / 可选深度组件触发建议）
3. **全曲段落结构与多参数张力总表** (Timestamps, bar spans, active stem count, Soundbox Width/Height/Depth state, Farbood tension drivers).
4. **五维技术深度拆解** (Melody/Expectation · Groove/Syncopation · Form-as-Harmony · Soundbox/6-Stem Orchestration · Parametric Tension Convergence — every point backed by exact timestamps & numbers).
5. **黄金「部分音乐单独提出（Solo / 慢放）」切片清单** (4–6 highest-payoff isolated stem excerpts with exact timestamps, stem solo/mute gains, playback speed, and listening focus).

**STOP & DELIVER STAGE A**: Log to `songs/<slug>/LOG.md` and `worklog/YYYY-MM-DD.md`, verify `git status` shows zero `songs/*` files, and present the analysis + Style-A script to the user. **Do NOT proceed to Stage B unless the user explicitly asks to generate animations, audio clips, or SRT files.**

---

## Stage B (On-Demand Only): Clips, SRT & Remotion Overlays

*(Run ONLY after user explicitly requests audio clips, subtitles, or animations.)*

1. Curate `songs/<slug>/project.json` following `docs/DATA_SCHEMA.md` and [references/VISUAL_STYLE_GUIDE.md](./references/VISUAL_STYLE_GUIDE.md) (optionally import exact MIDI via `import-midi` for textbook staff accuracy).
2. Export Premiere 48kHz WAV Solo/slow-mo clips and Jianying `.srt` subtitles:
   ```powershell
   .venv\Scripts\python.exe -m music_analyzer.cli extract-clips songs/<slug>
   .venv\Scripts\python.exe -m music_analyzer.cli export-srt songs/<slug>
   ```
3. Preview & render versioned overlays (`songs/<slug>/exports/v<N>/`):
   ```powershell
   # Interactive studio preview
   npm --prefix renderer run studio -- --public-dir=../songs/<slug>/stems

   # Premiere Pro true-alpha ProRes 4444 .mov (recommended for V2)
   npm --prefix renderer run render:preset -- --project songs/<slug>/project.json --preset prores-alpha --out songs/<slug>/exports/v1/overlay_alpha.mov

   # Green screen #00FF00 .mp4 (Premiere Ultra Key / Jianying)
   npm --prefix renderer run render:preset -- --project songs/<slug>/project.json --preset greenscreen --out songs/<slug>/exports/v1/overlay_greenscreen.mp4

   # Dark preview .mp4 with dynamic Solo/Mute stem mix
   npm --prefix renderer run render:preset -- --project songs/<slug>/project.json --preset preview --out songs/<slug>/exports/v1/preview.mp4
   ```
4. Visually inspect representative rendered frames (`remotion still` + `read_file`) and log exact render parameters to `songs/<slug>/LOG.md` & `worklog/YYYY-MM-DD.md`.
