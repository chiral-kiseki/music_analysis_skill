# AI 交接单（Handoff）

- **交接时间**: 2026-12-26 17:08 (+08:00)
- **交接主题**: 工程骨架、Python+CUDA/Remotion 工具链与 AI 协作治理规范搭建完成
- **对应工作日志**: `worklog/2026-12-26.md`
- **关联曲目**: 无（准备迎接第一首实战曲目）

---

## 1. 当前阶段与总体进度
- **当前所处阶段**: 阶段 2（工具链搭建与闭环验证）完成 → 即将进入 **阶段 3（系列真实曲目拆解与动画实战迭代）**。
- **总体完成度概述**: Python 3.11 + PyTorch CUDA 12.6 + Demucs `htdemucs_6s` 后端、Remotion 4 渲染前端、Premiere Pro 透明/绿幕预设、剪映 `.srt` 字幕双向工具、AI 治理文档与 `music_analysis` Skill 初稿（v0.1）均已完成并端到端冒烟验证通过。

## 2. 本轮已完成事项（已验证）
- [x] 参考视频视觉与结构拆解：`BV1M1486MEX1`（深度乐理组件）+ `BV1dsqEBBE8Z`（电影宽屏上下黑边轻叠加格式）。
- [x] AI 协作治理规则体系：`AGENTS.md`、`docs/AI_WORKFLOW_RULES.md`、`handoffs/TEMPLATE.md`、`scripts/backup.py`、`scripts/new_song.py`、`worklog/2026-12-26.md`。
- [x] Python GPU 音频后端：`pyproject.toml` + `uv.lock` + `analyzer/music_analyzer/`（含 RTX 4060 CUDA `htdemucs_6s` 6 轨分轨、长程 BPM 校准、以及全新 `music-analyze metrics` 论文量化指标引擎：Soundbox 宽/亮度、Beat-Locked 切分与反拍占比、人声音域与跳进率、Farbood 张力峰谷自动定位 + 96kbps 分轨预览导出）。
- [x] Remotion 动画前端：`renderer/`（5 大可视化组件 + 多轨 `<Audio>` Solo/Mute 混音器 + `scripts/render-presets.mjs`），已通过 TypeScript 零报错检查、3 张高分静帧目检，以及 `prores-alpha` (`.mov`)、`greenscreen` (`.mp4`)、`preview` (`.mp4`) 三预设实测。
- [x] 工程说明与 Skill 基线：`README.md`、`docs/DATA_SCHEMA.md`、`docs/PREMIERE_JIANYING_GUIDE.md`、`.agents/skills/music_analysis/SKILL.md`（已升级至 **v0.2 Technical Edition**，整合 12 篇流行音乐学/MIR 核心论文五维分析轴，并锁定风格 A 为默认主文稿格式）及 3 份参考手册。

## 3. 进行中 / 未完成事项
- [ ] 等待用户提供第一批实战本地音频路径及分析切入点，进入多曲目实战迭代。
- [ ] 在多首曲目实战后，根据实测调优经验升级 `.agents/skills/music_analysis/` 至成熟版 `v1.0`。

## 4. 仓库与备份状态
- **Git 分支 / 范围**: `main`（仅包含 Skill 本体与代码工程；`songs/*` 全部已由 `.gitignore` 屏蔽；上传 GitHub 一律由用户手动执行，AI 严禁自动推送）
- **工作区是否有未提交变更**: 否
- **本地备份状态**: `backups/` 保持干净（遵循“仅用户明确要求时才备份仅代码文件”原则）

## 5. 关键环境与治理约定
- **GPU**: NVIDIA GeForce RTX 4060 Laptop GPU (8GB VRAM, CUDA 12.9 driver 596.49)
- **Python**: `.venv` (CPython 3.11.4 via `uv`), `torch 2.7.1+cu126`, `demucs 4.1.0`, `librosa 0.11.0`, `imageio-ffmpeg 0.8.2`
- **Node / Remotion**: Node `v24.13.1`, Remotion `4.0.x`, Chrome Headless Shell 已缓存至 `renderer/node_modules/.remotion/`
- **默认导出规格**: 1920×1080, 60fps, 音频 48000Hz 24-bit WAV；Premiere Pro 首选 `prores-alpha` (`ProRes 4444 .mov`)，另支持 `greenscreen` (`#00FF00 .mp4`)、`webm-alpha` 与 `preview`。
- **关键红线**: 无需因上下文增长主动新开对话；每首新歌第一步先产出音乐分析与文字稿（`analysis.md`），仅在用户明确要求时才生成动画；Git 严禁纳入 `songs/*` 任何分析成果与原曲；AI 严禁自动推送 GitHub；仅在用户明确要求时才运行 `scripts/backup.py`（且仅备份代码与 Skill 文件）。
- **已知环境注意点**:
  - 沙箱环境下 `uv run music-analyze` 的 exe trampoline 可能报路径规范化错，此时可用 `.venv\Scripts\python.exe -m music_analyzer.cli`。
  - Remotion 内置 Windows `ffmpeg.exe` 在 AppContainer 沙箱内可能因 DLL 限制退出，实际编码渲染需正常终端或放行执行；静态帧 `remotion still` 与 `tsc` 可完全在沙箱内离线运行。

## 6. 待用户确认 / 阻塞项
- 无工程阻塞；等待用户发来第一首待分析的本地音频路径与重点拆解方向（旋律 / 鼓点 / 乐器拆分 / 特定段落单独提出）。

## 7. 下一任 AI 的第一步操作（Exact Next Step）
1. 读取本交接单与最新 `worklog/`。
2. 收到用户提供的本地音频后，执行：
   ```powershell
   .venv\Scripts\python.exe scripts/new_song.py <slug> --title "<歌名>" --artist "<歌手>" --audio "<本地音频路径>"
   ```
3. 执行 6 轨分轨与特征提取（并在 `songs/<slug>/LOG.md` 与 `worklog/` 记录每步参数）：
   ```powershell
   .venv\Scripts\python.exe -m music_analyzer.cli separate songs/<slug> --model htdemucs_6s
   .venv\Scripts\python.exe -m music_analyzer.cli analyze songs/<slug> --title "<歌名>" --artist "<歌手>"
   ```

## 8. 待沉淀到 `music_analysis` Skill 的经验条目
- Demucs 直接走 Python API + `soundfile` 输出 48kHz WAV，彻底规避 Windows 下 `torchaudio.save` / `torchcodec` 兼容问题。
- SVG 垂直扫描线避免 0 宽 `<line>` 直接套 `feGaussianBlur`（会被 `objectBoundingBox` 裁没），改用带宽度 `<rect>`。
- Remotion 渲染仅在启用音频时挂载 `--public-dir=<songDir>/stems`，避免误拷贝 `exports/` 里数 GB 的历史成品视频。
- 底部全宽面板（鼓点网格 / 6 轨矩阵 / 五线谱）展开时自动收起底缘悬浮和弦条，防止文字叠框。
