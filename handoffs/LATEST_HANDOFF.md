# AI 交接单（Handoff）

- **交接时间**: 2026-12-26 21:30 (+08:00)
- **交接主题**: 里程碑完成 —— 多轨神经网络扒谱层 + 16:9 无边框同步 HTML 预览 + `music_analysis` Skill v0.3 三阶段全流程固化
- **对应工作日志**: `worklog/2026-12-26.md`（Steps `S001`–`S018`）
- **实战验证曲目**: `chilldspot — 《your trip》`（本地 `songs/chilldspot_your_trip/`，已由 `.gitignore` 隔离，未入 Git）

---

## 1. 当前阶段与总体进度
- **当前所处阶段**: **v0.3 三阶段完整生产线已跑通并固化**（分轨 + 多轨 AI/外部 MIDI 扒谱 → 乐迷向风格 A 拆解文稿 → 16:9 无边框同步 HTML 实测预览 → 按需 Remotion Premiere Pro 终稿渲染）。
- **总体完成度概述**: 从第一首实战曲目 `chilldspot — 《your trip》` 迭代沉淀出的全部工程能力（6 轨无损分离、Basic Pitch ONNX + ADTOF-pytorch 神经网络扒谱与 `midi/overrides/` 手动覆盖、论文向 MIR 声箱/切分/张力引擎、16:9 无边框左半屏渐隐 MIDI 同步 HTML 预览页、Remotion ProRes 4444 透明通道预设）均已实测验收通过，并正式写入 `.agents/skills/music_analysis/`（v0.3）与全部项目文档。

## 2. 本轮已完成事项（全部实测验证）
- [x] **GPU 6 轨分轨 + MIR 定量指标引擎**（`stems.py` / `metrics.py`）：RTX 4060 `htdemucs_6s` 48kHz WAV、长程自相关 BPM 校准、Beat-locked 16 分切分度、Soundbox 宽/亮度、人声音域分位数、Farbood 张力峰谷、96kbps 分轨预览导出。
- [x] **多轨神经网络扒谱与手动覆盖层**（`transcribe.py` + `cli.py`）：
  - 在 RTX 4060 上横向盲听实测 `YourMT3+` vs `Basic Pitch (ONNX) + ADTOF-pytorch`；
  - 锁定默认 `--engine hybrid`：`Basic Pitch (ONNX)`（零 TensorFlow）+ 分轨 RMS 静音门限 + 单音/失真泛音清洗（吉他 ≤3 声部纯乐谱）+ `ADTOF-pytorch` GPU 神经网络鼓谱（零假嗵鼓 + Crash 大镲识别），保留 `--engine yourmt3` 备选；
  - 建立 `songs/<slug>/midi/` 标准目录（`auto/*.mid`、`overrides/*.mid` 永不覆写优先层、`full_band.mid`、`score.json`、`auditions/audition_*.mp3` 左右声道对照试听）；
  - `html_preview.py` 与 `features.py` 全面接入 `midi/score.json` 作为唯一乐谱真值源。
- [x] **16:9 无边框同步 HTML 预览页**（`html_preview.py` + `export-html`）：
  - 100% 全模块无边框，文字与胶囊带 `.halo`/暗投影，支持纯黑底 / 全绿幕 / 黑边+绿幕 / 暗框切换与本地音频同步；
  - 统一静态全局配色（`#38bdf8` + 响度峰值 `#f59e0b`），**仅最底部分段进度条与当前高亮和弦随段落变色**；
  - 硬件音序器风格 16 步 LED 胶囊节拍器 + `1 2 3 4` 脉冲胶囊；
  - 左半屏（`0–960px`）渐隐真实 MIDI 多轨时间轴（打拍竖线在 `x=290px`、左空位 `130px`、到中线 `50%` 彻底归零透明、右半屏 `50–100%` 100% 留空）；
  - 面向普通乐迷的通俗文案 + 精准卡点中文主歌词（附淡色原语对照）。
- [x] **`music_analysis` Skill v0.3 与项目文档全面同步**：更新 `.agents/skills/music_analysis/SKILL.md`、3 份 `references/` 手册、`AGENTS.md`、`docs/AI_WORKFLOW_RULES.md`、`README.md` 与本交接单。

## 3. 进行中 / 下一步可选方向
- [ ] **继续分析下一首真实曲目**：直接走固化好的 Stage 1 → Stage 2 → Stage 3 标准三步走流程。
- [ ] **若用户需要对《your trip》出最终成片**：触发 Stage 3（同步 `project.json` → `extract-clips` 导出 48kHz Solo/慢放切片 → `export-srt` 导出剪映字幕 → `render:preset` 导出 Premiere `prores-alpha` `.mov` 或绿幕 `.mp4`）。

## 4. 仓库与备份状态
- **Git 分支 / 范围**: `main`（仅包含 Skill 本体、代码工程、治理文档与日志；`songs/*` 与 `.mt3_checkpoints/` 均被 `.gitignore` 严格排除；GitHub 上传始终由用户手动执行）
- **本地备份状态**: `backups/` 保持干净（严格遵守“仅用户明确要求时才备份仅代码文件”规则）

## 5. 关键环境与避坑清单
- **GPU / Python**: RTX 4060 Laptop 8GB (CUDA 12.9 driver)；`.venv` CPython 3.11.4 + `torch 2.7.1+cu126` + `torchaudio 2.7.1+cu126` + `torchvision 0.22.1+cu126` + `demucs 4.1.0` + `adtof-pytorch 0.1.0` + `onnxruntime 1.32.0` + `basic-pitch 0.4.0` (`--no-deps` 纯 ONNX，零 TensorFlow) + `mt3-infer 0.2.0` (`transformers==4.44.2`)。
- **沙箱注意点**:
  - 沙箱内用 `.venv\Scripts\python.exe -m music_analyzer.cli ...` 代替 `uv run`（避免 uv trampoline 路径规范化报错）。
  - Remotion 静态帧 `remotion still`、`tsc`、Demucs 分轨、Basic Pitch + ADTOF 扒谱、`export-html` 均可 100% 离线在沙箱内运行；仅网络下载与 Remotion 编码调用内置 `ffmpeg.exe` 时需放行外部运行。
  - 切勿无约束 `uv pip install basic-pitch`（会拉取 TensorFlow 2.15 并把 PyTorch 替换为 CPU 版），务必按 `README.md` 固定 CUDA PyTorch 并 `--no-deps` 装 `basic-pitch`。
