# AI 协作治理规范：每步记录、交接与备份规则

本工程（`music_analysis`）围绕「代码工程与工具链建设 → 多首歌曲本地分析与动画制作 → 经验沉淀为 `music_analysis` Skill → 用户手动上传 GitHub 开源」推进。所有在本仓库内工作的 AI Agent 必须严格遵守以下规范。

> 根目录 `AGENTS.md` 为自动加载的常驻规则入口，本文件为完整细则。

---

## 零、执行节奏铁律：三步走硬门控（Three-Stage Execution Gate）

对每一首新歌曲，AI **严禁跳过前面步骤直接渲染动画**，必须严格按三阶段递进：
1. **阶段 1（默认必做，做完即停）**：完成 GPU 6 轨分离（`separate`）、**多轨神经网络扒谱（`transcribe` + 左右声道试听自检，支持外部 `.mid` 覆盖）**、MIR 量化声箱/律动测度（`metrics`）与分轨听审，交付面向普通乐迷的**风格 A 拆解文稿与技术档案**（`songs/<slug>/analysis.md`），停下等待用户确认。
2. **阶段 2（用户确认文稿后按需触发）**：编写 `songs/<slug>/style_a_cues.json`（含通俗文案、和弦/节奏与精准卡点中文歌词），运行 `export-html` 生成**由真实 MIDI 驱动的 16:9 无边框同步测试页**（`songs/<slug>/preview.html`，支持纯黑/绿幕切换与本地音频同步播放），让用户边听原曲边实测节奏与版式。
3. **阶段 3（用户明确要求终稿导出时触发）**：配置 `songs/<slug>/project.json`，导出 Premiere 48kHz Solo/慢放切片、剪映 `.srt` 字幕，并执行 Remotion 透明通道（`prores-alpha`）/ 绿幕视频渲染。

---

## 一、AI 每步记录规则（Step-by-Step Logging Rules）

### 1.1 双层日志定位
- **工程全局日志**：`worklog/YYYY-MM-DD.md`
  - 记录工具链安装、架构变更、公共组件迭代、Skill 演进与验证结果。
- **单曲专属日志**：`songs/<song_slug>/LOG.md`（仅留本地，不入 Git）
  - 记录该曲目的音频指纹、BPM/调号确认、分轨参数、乐理拆解修订、人工精修音符、渲染版本与剪辑反馈。

### 1.2 必须记录的触发点
以下任一操作完成后，必须立刻追加一条日志：
1. 环境或依赖变更（`pyproject.toml`、`package.json`、工具版本）。
2. 新建、重构或修改核心分析脚本、数据 Schema、Remotion 组件或导出预设。
3. 执行音频分轨（Demucs）、特征提取、切片导出、字幕生成或视频渲染。
4. 手动修正音乐参数（BPM、起始偏移 `beatOffsetSec`、调号、拍号、和弦标注、音符微调）。
5. 产生重要设计决策、遇到 Bug/坑点及已验证修复方案（供后续沉淀到 `music_analysis` Skill）。

### 1.3 标准记录格式
每条记录使用递增步骤编号 `S001`, `S002`, ...，统一格式如下：

```markdown
### [S001] HH:MM | <简明动词短语：做了什么>
- **状态**: `DONE` | `IN_PROGRESS` | `BLOCKED` | `ROLLED_BACK`
- **目标**: 这一步要解决什么问题 / 达成什么验收条件
- **输入 / 前置条件**: 依赖的文件、曲目、参数或上一步产出
- **执行操作**:
  - 修改/新建文件：`path/to/file`
  - 关键命令：`...`
  - 关键参数：如 `model=htdemucs_6s`, `bpm=125`, `preset=prores-alpha`
- **产出与验证**:
  - 产出路径：`...`
  - 验证方式与实测结果（必须写明实际跑过的命令或目检结论，严禁臆测通过）
- **问题与经验（供 Skill 沉淀）**: 若踩坑或发现更优做法，简明记 1-2 条
- **回滚点**: 对应 Git commit hash（若已提交）或用户显式触发的备份包名
```

---

## 二、AI 交接规则（Handoff Rules）

### 2.1 触发原则
- **无需因为上下文接近上限而主动新开对话或强行中断当前任务。** 只要当前对话仍可继续推进，就持续在当前会话内完成工作。
- 仅在以下场景更新交接单：
  1. 完成一个大阶段里程碑（例如「骨架搭建完成」「某版本 Skill 打包完成」）。
  2. 用户明确要求整理交接单或准备换新会话继续。
  3. 遇到明确外部阻塞需要暂停等待用户介入。

### 2.2 交接文件机制
1. 维护最新指针文件：`handoffs/LATEST_HANDOFF.md`（覆盖更新）。
2. 重要里程碑可另存历史归档：`handoffs/YYYY-MM-DD_HHMM_<topic>.md`。
3. 模板见 `handoffs/TEMPLATE.md`。

### 2.3 新会话接手（Onboarding）顺序
当确实新开对话接手本仓库时，动手修改前先依次读取：
1. `AGENTS.md`
2. `handoffs/LATEST_HANDOFF.md`
3. 最近一份 `worklog/YYYY-MM-DD.md`
4. 若涉及特定歌曲：读取本地 `songs/<slug>/LOG.md` 与 `songs/<slug>/project.json`

---

## 三、Git 范围、GitHub 上传与备份规则（Git & Backup Rules）

### 3.1 Git 严格边界（仅含 Skill 本体与代码工程）
- **纳入 Git 的内容**：
  - `.agents/skills/music_analysis/`（Skill 本体与参考手册）
  - 代码工程：`analyzer/`、`renderer/`（源码、配置与锁文件）、`scripts/`、`pyproject.toml`、`uv.lock`
  - 工程治理与说明文档：`README.md`、`AGENTS.md`、`docs/`、`worklog/`、`handoffs/`、`.gitignore`
- **严禁纳入 Git 的内容**（已通过 `.gitignore` 的 `songs/*` 全局屏蔽，每次提交前仍须用 `git status` 复核）：
  - **所有原曲音频与全部单曲分析成果**（整个 `songs/` 目录下的 `raw/`、`stems/`、`midi/`、`clips/`、`exports/`、`subtitles/`、`cache/`、`analysis.md`、`style_a_cues.json`、`preview.html`、`metrics.json`、`project.json`、`analysis.auto.json`、`manifest.json`、`LOG.md` 均仅保留在本地，不进入 Git）。
  - 虚拟环境、依赖缓存、模型权重、渲染内核与本地备份包（`.venv/`、`node_modules/`、`.remotion/`、`.mt3_checkpoints/`、`backups/*.zip`）。

### 3.2 严禁 AI 自动上传 GitHub
- **上传 GitHub（`git push`、创建远程仓库/PR/Release 等所有远程同步动作）一律由用户手动执行，AI 严禁自动执行上传或推送命令。**
- AI 仅在本地维护代码与本地 Git 历史。

### 3.3 `backups/` 备份规则（仅按用户明确要求 + 仅备份代码文件）
- **触发铁律**：**仅当用户明确要求备份时**，AI 才运行备份脚本在 `backups/` 中生成快照；**平时严禁擅自自动生成备份包**。
- **备份范围**：`scripts/backup.py` **仅打包代码工程与 Skill 文件**（`analyzer/`、`renderer/src/`、`renderer/scripts/`、`renderer/package.json`、`renderer/tsconfig.json`、`renderer/remotion.config.ts`、`scripts/`、`pyproject.toml`、`.agents/skills/`），不包含任何单曲分析成果、日志或音视频素材。
- **执行命令**（仅在用户明确指示时执行）：
  ```powershell
  .venv\Scripts\python.exe scripts/backup.py --reason "<short-reason>"
  ```
- 备份包存放于 `backups/backup_YYYYMMDD_HHMMSS_<reason>.zip`（含 `BACKUP_MANIFEST.json` SHA-256 校验，默认保留最近 20 份，且不入 Git）。

### 3.4 本地原始素材与分析数据防误删保护
即使不自动打 ZIP 备份，以下本地防误删规则仍然始终生效：
1. **原始音频只读**：`songs/<slug>/raw/` 内的用户本地原音频**永不原地覆盖、永不删除**。
2. **手动精修乐谱只读**：`songs/<slug>/midi/overrides/` 内用户放入的精修/外部 `.mid` 轨**永不被 `transcribe` 自动覆盖**，并始终优先于 `midi/auto/`。
3. **自动与精修分离**：重跑音频特征提取时只写 `analysis.auto.json`，**绝不静默覆盖人工精修过的 `project.json`**（除非用户明确要求覆写）。
4. **版本化导出**：视频与音频切片导出统一按 `exports/v1/`、`exports/v2/` 递增目录存放，不静默覆盖此前已确认的导出文件。
