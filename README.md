# music_analysis

面向 **音乐深度拆解（旋律 / 鼓点 / 6 轨分离 / 多轨神经网络扒谱 / 三维声箱）** 与 **16:9 同步 HTML 预览 + Premiere Pro / 剪映协同制作可视化叠加动画** 的工程脚手架与工作流仓库。

- **音频与扒谱后端**：Python 3.11（`uv` 管理）+ **PyTorch CUDA GPU** + **Demucs `htdemucs_6s`**（6 轨无损 48kHz WAV 分离）+ **混合多轨神经网络扒谱引擎**（**Spotify Basic Pitch ONNX** 零 TensorFlow 有音高分轨扒谱 + 乐器专项泛音/单音清洗 + **ADTOF-pytorch** GPU 神经网络鼓谱，支持 `midi/overrides/` 外部/手工 MIDI 优先覆盖，可选 **YourMT3+** 备选）+ 论文向定量声箱/切分/张力引擎（`metrics.py`）+ 48kHz WAV Solo/慢放切片 + `.srt` 字幕导出/回灌。
- **轻量实时同步预览（Stage 2）**：单文件 **16:9 无边框交互式 HTML 同步预览页**（[html_preview.py](./analyzer/music_analyzer/html_preview.py)），直接读取真实 MIDI 乐谱（`midi/score.json`）+ 10Hz 实时包络，内置硬件音序器风格 LED 节拍器、左半屏渐隐多轨钢琴卷帘（右半屏 100% 留白给视频/绿幕）、统一静态视觉配色（仅底部分段进度条与当前和弦随段落变色）、响度/声箱仪表与精准卡点中文歌词，支持纯黑底 / 全绿幕 / 黑边+绿幕切换与本地原曲同步实测。
- **终稿渲染前端（Stage 3）**：**Remotion 4（React + TypeScript + SVG / VexFlow）**，一键导出 **Premiere Pro 原生 ProRes 4444 透明通道 `.mov`**、**绿幕 `.mp4`** 与 **带动态 Solo/Mute 混音的预览 `.mp4`**。
- **AI 长期协作治理**：内置 [AGENTS.md](./AGENTS.md) 与 [docs/AI_WORKFLOW_RULES.md](./docs/AI_WORKFLOW_RULES.md)，严格规范三步走门控、每步日志、跨对话交接、Git 纯代码隔离（严禁上传原曲与单曲成果）与按需代码快照备份，并配套可直接分享到 GitHub 的工作区专用 Skill（`.agents/skills/music_analysis/`，v0.3）。

---

## 目录结构

```text
music_analysis/
├── AGENTS.md                        # Antigravity 自动加载规则（三步走/日志/Git边界/备份）
├── README.md                        # 项目总览与使用说明
├── pyproject.toml                   # Python uv 基础依赖与 CUDA 12.6 索引配置
├── docs/
│   ├── AI_WORKFLOW_RULES.md         # AI 三步走门控 / 每步记录 / 交接 / 备份完整细则
│   ├── DATA_SCHEMA.md               # Python <-> Remotion 统一 project.json 协议
│   └── PREMIERE_JIANYING_GUIDE.md   # Premiere Pro 透明层与剪映字幕导入指南
├── analyzer/music_analyzer/         # Python CLI (`music-analyze`)：分轨/扒谱/指标/HTML/切片/SRT
│   ├── stems.py                     # Demucs GPU 6 轨 48kHz WAV 分离
│   ├── transcribe.py                # Basic Pitch ONNX + ADTOF-pytorch 多轨扒谱与 overrides 覆盖层
│   ├── metrics.py                   # Soundbox/切分/人声音域/和声张力/Farbood 量化测度
│   ├── html_preview.py              # 16:9 无边框同步 HTML 预览生成器（吃 midi/score.json）
│   ├── features.py                  # project.json / analysis.auto.json 同步（吃 midi/score.json）
│   ├── clips.py / srt.py            # Premiere 48kHz Solo/慢放切片 & 剪映双语 SRT
├── renderer/                        # Remotion 动画工程与 Premiere/绿幕渲染预设
├── scripts/
│   ├── new_song.py                  # 新建单曲工作区（只读 raw/ + 指纹 manifest + LOG.md）
│   └── backup.py                    # 按需手动触发的代码文件快照备份（仅备份代码与 Skill）
├── songs/                           # 本地单曲目录（所有原曲、MIDI、分析、HTML、渲染均已 .gitignore）
├── worklog/                         # 每日 AI 工程工作日志（YYYY-MM-DD.md）
├── handoffs/                        # 跨会话交接单（LATEST_HANDOFF.md + 历史归档）
├── backups/                         # 本地代码快照包目录（不入 Git）
└── .agents/skills/music_analysis/   # 工作区专用 Skill v0.3（纯相对路径，可随仓库开源分享）
```

---

## 环境要求与一键安装

- **Python 3.11 – 3.12** + [`uv`](https://docs.astral.sh/uv/)（推荐配备 NVIDIA CUDA GPU 以加速 Demucs 分轨与 ADTOF 鼓谱；无 GPU 亦可自动回退 CPU）
- **Node.js 20+**（内置 npm；Remotion 与 `imageio-ffmpeg` 均自带 FFmpeg，无需手动配系统 PATH）

```powershell
# 1. 安装基础 Python 音频环境（Windows/Linux 默认拉取 PyTorch CUDA 12.6）
uv sync --python 3.11

# 2. 安装多轨神经网络扒谱引擎（保持 PyTorch CUDA 12.6 不被覆盖，且零 TensorFlow 依赖！）
uv pip install --python .venv\Scripts\python.exe --extra-index-url https://download.pytorch.org/whl/cu126 `
  "torch==2.7.1+cu126" "torchaudio==2.7.1+cu126" "torchvision==0.22.1+cu126" `
  "git+https://github.com/xavriley/ADTOF-pytorch.git" onnxruntime pretty-midi resampy mir-eval
uv pip install --python .venv\Scripts\python.exe --no-deps basic-pitch

# （可选）如需尝试 YourMT3+ 备选引擎（需固定 transformers==4.44.2）：
# uv pip install --python .venv\Scripts\python.exe "git+https://github.com/openmirlab/mt3-infer.git" "transformers==4.44.2"

# 3. 检查 GPU、Demucs、librosa、FFmpeg 状态
.venv\Scripts\python.exe -m music_analyzer.cli doctor

# 4. 安装 Remotion 渲染端依赖
npm install --prefix renderer
```

---

## 快速开始：单曲三阶段工作流（Three-Stage Workflow）

> **默认执行顺序**：每首新歌必须按 **Stage 1（分轨 + 扒谱 + 分析文稿）→ Stage 2（16:9 同步 HTML 实测）→ Stage 3（按需 Remotion 终稿渲染）** 逐步推进；每个阶段做完交付给用户确认后再进入下一阶段。

### 阶段 1（默认必做）：分轨 + 多轨真扒谱 + 乐迷向风格 A 文稿

```powershell
# 1. 初始化单曲目录（保护原音频只读 + SHA-256 指纹）
.venv\Scripts\python.exe scripts/new_song.py <slug> --title "<歌名>" --artist "<歌手>" --audio "<本地音频路径>"

# 2. GPU 6 轨分离（48kHz 24-bit WAV，原生适配 Premiere Pro）
.venv\Scripts\python.exe -m music_analyzer.cli separate songs/<slug> --model htdemucs_6s

# 3. 多轨神经网络扒谱（Basic Pitch ONNX + 乐理清洗 + ADTOF 鼓谱）+ 左右声道对比试听 MP3
.venv\Scripts\python.exe -m music_analyzer.cli transcribe songs/<slug> --bpm <BPM> --export-auditions

# （可选）用外部下载或 DAW 精修的单轨 .mid 覆盖 AI 初稿（绝不被后续重跑覆盖）
.venv\Scripts\python.exe -m music_analyzer.cli import-track-midi songs/<slug> guitar path/to/curated_guitar.mid

# 4. 论文向定量声箱/切分/人声音域/张力指标 + 同步写入 analysis.auto.json
.venv\Scripts\python.exe -m music_analyzer.cli metrics songs/<slug> --export-previews
.venv\Scripts\python.exe -m music_analyzer.cli analyze songs/<slug> --title "<歌名>" --artist "<歌手>" --bpm <BPM> --key "<Key>"
```
完成听审与核谱后，产出面向普通乐迷的风格 A 文稿与五维技术档案 `songs/<slug>/analysis.md`，停下等待用户确认。

---

### 阶段 2（确认文稿后按需触发）：16:9 无边框同步 HTML 实测预览

准备好 `songs/<slug>/style_a_cues.json`（含通俗短评、和弦情绪标签、16 步节奏型与卡点中文歌词）后，一键打包单文件预览页：

```powershell
.venv\Scripts\python.exe -m music_analyzer.cli export-html songs/<slug>
```
用浏览器直接打开 `songs/<slug>/preview.html`，加载本地原曲后按 `Space` 同步测试（`H` 隐藏顶部控件、`F` 全屏、支持**纯黑底 / 全屏绿幕 / 黑边+中间绿幕**一键切换）：
- **全画面无边框** + **统一静态视觉配色**（仅最底部分段进度条与当前高亮和弦随段落变色）；
- **硬件音序器风格 LED 节拍器** + **左半屏（`0–50%`）渐隐真实 MIDI 多轨时间轴**（右半屏 100% 留空给视频背景/绿幕）。

---

### 阶段 3（按需终稿交付）：Remotion 叠加层 + Solo 慢放切片 + 剪映 SRT

```powershell
# 导出 Solo / 0.75x 慢放的 48kHz WAV 切片（放入 Premiere A2 轨道）
.venv\Scripts\python.exe -m music_analyzer.cli extract-clips songs/<slug>

# 导出 UTF-8 双语字幕文件（导入剪映或 Premiere）
.venv\Scripts\python.exe -m music_analyzer.cli export-srt songs/<slug>

# 浏览器 Remotion Studio 实时调试
npm --prefix renderer run studio -- --public-dir=../songs/<slug>/stems

# Premiere Pro 真透明通道 .mov（ProRes 4444，推荐直接叠在 V2 轨道）
npm --prefix renderer run render:preset -- --project songs/<slug>/project.json --preset prores-alpha --out songs/<slug>/exports/v1/overlay_alpha.mov

# 绿幕 .mp4（#00FF00，用于 Premiere Ultra Key 或剪映色度抠图）
npm --prefix renderer run render:preset -- --project songs/<slug>/project.json --preset greenscreen --out songs/<slug>/exports/v1/overlay_greenscreen.mp4
```

---

## 离线端到端冒烟测试（无需准备音频）

```powershell
.venv\Scripts\python.exe -m music_analyzer.cli create-demo
npm --prefix renderer run render:preset -- --project songs/_smoke_demo/project.json --preset prores-alpha --frames=0-120 --out songs/_smoke_demo/exports/v1/smoke_alpha.mov
```

---

## AI 协作与开源安全规范

- **每步记录 / 交接 / 备份细则**：详见 [docs/AI_WORKFLOW_RULES.md](./docs/AI_WORKFLOW_RULES.md)。
- **Git 隔离原则**：Git 仅跟踪代码工程、文档与 `.agents/skills/music_analysis/`；所有 `songs/*` 原曲与本地分析/MIDI/HTML/渲染成果及 `.mt3_checkpoints/` 均由 `.gitignore` 严格屏蔽，且 GitHub 上传始终由用户手动执行。
