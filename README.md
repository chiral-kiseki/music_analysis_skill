# music_analysis

面向 **音乐深度拆解（旋律 / 鼓点 / 6 轨乐器拆分 / 和声）** 与 **Premiere Pro + 剪映协同制作同步可视化叠加动画** 的工程脚手架与工作流仓库。

- **音频后端**：Python 3.11（`uv` 管理）+ **PyTorch CUDA GPU** + **Demucs `htdemucs_6s`**（6 轨无损拆分：人声 / 鼓 / 贝斯 / 吉他 / 钢琴 / 其他）+ `librosa`（BPM/拍点/4 频段鼓点 16 分网格/旋律提取）+ 48kHz WAV 切片与慢放 + `.srt` 字幕导出/回灌。
- **动画前端**：**Remotion 4（React + TypeScript + SVG / VexFlow）**，融合电影宽屏上下黑边轻叠加格局与专业五线谱/鼓点网格/分轨活跃度矩阵，一键导出 **Premiere Pro 原生 ProRes 4444 透明通道 `.mov`**、**绿幕 `.mp4`** 与 **带动态 Solo/Mute 混音的预览 `.mp4`**。
- **AI 长期协作治理**：内置 [AGENTS.md](./AGENTS.md) 与 [docs/AI_WORKFLOW_RULES.md](./docs/AI_WORKFLOW_RULES.md)，严格规范每步工作日志、跨对话交接单与三级备份回滚机制，并配套可随仓库直接分享到 GitHub 的工作区专用 Skill（`.agents/skills/music_analysis/`）。

---

## 目录结构

```text
music_analysis/
├── AGENTS.md                        # Antigravity 自动加载规则（强制日志/交接/备份）
├── README.md                        # 项目总览与使用说明
├── pyproject.toml                   # Python uv 依赖与 CUDA 配置
├── docs/
│   ├── AI_WORKFLOW_RULES.md         # AI 每步记录规则 / 交接规则 / 备份规则完整细则
│   ├── DATA_SCHEMA.md               # Python <-> Remotion 统一 project.json 协议
│   └── PREMIERE_JIANYING_GUIDE.md   # Premiere Pro 透明层与剪映字幕导入指南
├── analyzer/music_analyzer/         # Python CLI (`music-analyze`)：分轨、特征、切片、SRT
├── renderer/                        # Remotion 动画工程与 Premiere/绿幕渲染预设
├── scripts/
│   ├── new_song.py                  # 新建单曲工作区（只读 raw/ + 指纹 manifest + LOG.md）
│   └── backup.py                    # 按需手动触发的代码文件快照备份（仅备份代码与 Skill）
├── songs/                           # 本地单曲目录（所有原曲与分析成果均已 .gitignore，不入 Git）
├── worklog/                         # 每日 AI 工程工作日志（YYYY-MM-DD.md）
├── handoffs/                        # 跨会话交接单（LATEST_HANDOFF.md + 历史归档）
├── backups/                         # 本地快照包存放目录（不入 Git）
└── .agents/skills/music_analysis/   # 工作区专用 Skill（纯相对路径，可直接随仓库开源分享）
```

---

## 环境要求与一键安装

- **Python 3.11 – 3.12** + [`uv`](https://docs.astral.sh/uv/)（推荐配备 NVIDIA CUDA GPU 以加速 Demucs 分轨；无 GPU 亦可自动回退 CPU）
- **Node.js 20+**（内置 npm；Remotion 与 `imageio-ffmpeg` 均自带 FFmpeg，无需手动配系统 PATH）

```powershell
# 1. 安装 Python 音频分析环境（Windows/Linux 默认拉取 PyTorch CUDA 12.6）
uv sync --python 3.11

# 2. 检查 GPU、Demucs、librosa、FFmpeg 状态
uv run music-analyze doctor

# 3. 安装 Remotion 渲染端依赖
npm install --prefix renderer
```

---

## 快速开始：单曲两阶段工作流

> **默认执行顺序**：第一步先完成分轨提取、音乐深度分析与讲解文字稿（`songs/<slug>/analysis.md`）；**只有明确需要生成动画时**，再进入后面的切片与 Remotion 动画渲染步骤。

### 阶段 A：音频拆解与文字稿（第一步默认执行）

#### 1. 初始化一首新歌（自动保护原始音频并计算 SHA-256 指纹）
```powershell
uv run python scripts/new_song.py yorushika_demo --title "曲目名" --artist "ヨルシカ" --audio "path/to/song.flac"
```

#### 2. GPU 6 轨分轨 + 自动音乐特征提取 → 产出分析报告与文字稿（`analysis.md`）
```powershell
# 拆出 vocals / drums / bass / guitar / piano / other + mix_48k.wav（全部 48kHz 适配 Premiere）
uv run music-analyze separate songs/yorushika_demo --model htdemucs_6s

# 提取 BPM、调号、16 分音符鼓点、旋律音符、每小节 6 轨活跃度矩阵
uv run music-analyze analyze songs/yorushika_demo --title "曲目名" --artist "ヨルシカ"

# 运行论文向定量指标（Soundbox 声像宽度/频谱亮度、切分/反拍占比、人声跳进率、Farbood 张力峰谷）+ 分轨试听预览
uv run music-analyze metrics songs/yorushika_demo --export-previews
```
> 若某段需要 100% 精准的教材级五线谱，可直接导入外部 MIDI：`uv run music-analyze import-midi songs/yorushika_demo score.mid --track melody`。

---

### 阶段 B：按需生成动画与音频切片（仅在确认需要做动画时执行）

#### 3. 导出「单独提出 / 慢放」音频切片与剪映 `.srt` 字幕
在 `songs/<slug>/project.json` 中编辑好 `commentary`、`lyrics`、`audio.audioCues`、`audio.excerpts` 后：
```powershell
# 导出 Solo / 0.75x 慢放的 48kHz WAV 切片（放入 Premiere A2 轨道）
uv run music-analyze extract-clips songs/yorushika_demo

# 导出 UTF-8 字幕文件（导入剪映或 Premiere）
uv run music-analyze export-srt songs/yorushika_demo
```

#### 4. Remotion 实时预览与 Premiere 叠加层导出
```powershell
# 浏览器里边听原曲边核对卡点（直接挂载当前歌曲 stems 目录，不复制大 WAV）
npm --prefix renderer run studio -- --public-dir=../songs/yorushika_demo/stems

# 导出预览版 MP4（含动态 Solo/Mute 混音）
npm --prefix renderer run render:preset -- --project songs/yorushika_demo/project.json --preset preview --out songs/yorushika_demo/exports/v1/preview.mp4

# 导出 Premiere Pro 真透明通道 .mov（ProRes 4444，推荐直接叠在 V2 轨道！）
npm --prefix renderer run render:preset -- --project songs/yorushika_demo/project.json --preset prores-alpha --out songs/yorushika_demo/exports/v1/overlay_alpha.mov

# 导出绿幕 .mp4（#00FF00，用于 Premiere Ultra Key 或剪映色度抠图）
npm --prefix renderer run render:preset -- --project songs/yorushika_demo/project.json --preset greenscreen --out songs/yorushika_demo/exports/v1/overlay_greenscreen.mp4
```

---

## 离线端到端冒烟测试（无需准备音频）

```powershell
uv run music-analyze create-demo
npm --prefix renderer run render:preset -- --project songs/_smoke_demo/project.json --preset prores-alpha --frames=0-120 --out songs/_smoke_demo/exports/v1/smoke_alpha.mov
```

---

## AI 协作与开源安全规范

- **每步记录 / 交接 / 备份细则**：详见 [docs/AI_WORKFLOW_RULES.md](./docs/AI_WORKFLOW_RULES.md)。
- **Premiere Pro & 剪映导入指南**：详见 [docs/PREMIERE_JIANYING_GUIDE.md](./docs/PREMIERE_JIANYING_GUIDE.md)。
- **Git 范围与手动上传**：Git 仓库**仅包含代码工程与 `.agents/skills/music_analysis/` Skill 本体**；`.gitignore` 全局排除 `songs/*`（所有原曲音频、分轨、渲染视频及单曲分析成果均仅存本地不入 Git），且上传 GitHub 一律由仓库维护者手动执行，AI 不自动推送。
- **按需代码备份**：仅在明确需要备份代码时手动运行 `scripts/backup.py`，仅打包代码与 Skill 文件至 `backups/`。
