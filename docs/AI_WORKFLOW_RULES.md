# AI 协作治理规范：每步记录、交接与备份规则

本工程（`music_analysis`）将经历「骨架搭建 → 多首歌曲实战分析与动画制作 → 经验沉淀为 `music_analysis` Skill → GitHub 开源分享」多个长周期阶段。为确保跨对话、跨模型、跨天协作时**零上下文丢失、零误删误覆盖、全程可追溯与可回滚**，所有在本仓库内工作的 AI Agent 必须严格遵守本规范。

> 根目录 `AGENTS.md` 为自动加载的常驻规则入口，本文件为完整细则。

---

## 一、AI 每步记录规则（Step-by-Step Logging Rules）

### 1.1 双层日志定位
- **工程全局日志**：`worklog/YYYY-MM-DD.md`
  - 记录工具链安装、架构变更、公共组件迭代、Skill 演进、跨曲目决策与验证结果。
- **单曲专属日志**：`songs/<song_slug>/LOG.md`
  - 记录该曲目的音频指纹、BPM/调号确认、分轨参数、乐理拆解修订、人工精修音符、渲染版本与剪辑反馈。

### 1.2 必须记录的触发点（Mandatory Triggers）
以下任一操作完成后，必须立刻追加一条日志（不得只在聊天回复里口头总结）：
1. 环境或依赖变更（`pyproject.toml`、`package.json`、工具版本、模型下载）。
2. 新建、重构或修改核心分析脚本、数据 Schema、Remotion 组件或导出预设。
3. 执行音频分轨（Demucs）、特征提取、切片导出、字幕生成或视频渲染。
4. 手动修正音乐参数（BPM、起始偏移 `beatOffsetSec`、调号、拍号、和弦标注、音符微调）。
5. 产生重要设计决策、遇到 Bug/坑点及已验证的修复方案（这些会直接成为后续 `music_analysis` Skill 的避坑清单）。

### 1.3 标准记录格式
每条记录使用递增步骤编号 `S001`, `S002`, ...（当日递增或单曲递增），统一格式如下：

```markdown
### [S001] HH:MM | <简明动词短语：做了什么>
- **状态**: `DONE` | `IN_PROGRESS` | `BLOCKED` | `ROLLED_BACK`
- **目标**: 这一步要解决什么问题 / 达成什么验收条件
- **输入 / 前置条件**: 依赖的文件、曲目、参数或上一步产出
- **执行操作**:
  - 修改/新建文件：`path/to/file`
  - 关键命令：`uv run ...` / `npm run ...`
  - 关键参数：如 `model=htdemucs_6s`, `bpm=125`, `preset=prores-alpha`
- **产出与验证**:
  - 产出路径：`...`
  - 验证方式与实测结果（必须写明实际跑过的命令或目检结论，严禁臆测通过）
- **问题与经验（供 Skill 沉淀）**: 若踩坑或发现更优做法，简明记 1-2 条
- **回滚点**: 对应 Git commit hash 或 `backups/` 快照文件名
```

### 1.4 严禁事项
- 严禁“先干完 10 步最后补写一两句流水账”——每完成一个逻辑里程碑即落盘。
- 严禁省略关键音乐参数（如 `bpm`、`offset`、`key`、慢放倍率、Solo 轨清单），否则下次复现必偏拍。
- 严禁在日志中写入用户隐私路径或受版权保护的完整歌词大段搬运（单曲目录内歌词字幕除外，且单曲大型素材不入 Git）。

---

## 二、AI 交接规则（Session & Agent Handoff Rules）

当发生以下情况时，必须执行正式交接：
- 本轮对话结束 / 上下文接近上限（如准备 `/compact` 或新开对话）。
- 阶段切换（例如「骨架搭建 → 首曲实战」「音频分析 → 动画精修」「实战结束 → 封装 Skill」）。
- 遇到阻塞（如需要用户提供音频、确认乐理分歧、手动在 Premiere 审片后反馈）。

### 2.1 交接文件机制
1. 始终维护最新指针文件：`handoffs/LATEST_HANDOFF.md`（覆盖更新，确保下一任 AI 打开即读最新态）。
2. 同时保留带时间戳的历史归档：`handoffs/YYYY-MM-DD_HHMM_<topic>.md`（只增不改，便于回溯决策链）。
3. 模板见 `handoffs/TEMPLATE.md`。

### 2.2 交接必含 8 项检查清单
每次交接前，必须核对 `LATEST_HANDOFF.md` 已完整填写以下 8 项：
1. **当前阶段与总体进度**（对应路线图第几阶段、当前焦点曲目）。
2. **本轮已完成事项**（精确到文件路径与已验证状态）。
3. **进行中 / 未完成事项**（明确停在哪个子步骤，避免重复造轮子）。
4. **当前工作区与 Git 状态**（所在分支、最新 commit、是否有未提交改动、最新备份包名）。
5. **关键技术参数与环境约定**（如 Python 3.11 + `uv` CUDA 状态、Remotion 导出预设、已知环境注意事项）。
6. **待用户决策 / 阻塞项**（列出需要用户确认的问题，不要让下一任 AI 猜）。
7. **下一任 AI 的第一条可执行指令**（Exact Next Step：打开哪几个文件、跑哪条命令、先做什么）。
8. **待沉淀到 `music_analysis` Skill 的经验条目**（把本轮新摸索出的规律暂存此处，避免后期遗忘）。

### 2.3 接手（Onboarding）铁律
新对话或新 Agent 启动后，**动手改任何文件前必须先按顺序读取**：
1. `AGENTS.md`
2. `handoffs/LATEST_HANDOFF.md`
3. 最近一份 `worklog/YYYY-MM-DD.md`
4. 若涉及特定歌曲：读取 `songs/<slug>/LOG.md` 与 `songs/<slug>/project.json`

---

## 三、备份与版本控制规则（Backup & Checkpoint Rules）

本工程同时包含「**轻量化代码/文稿/配置**」与「**大体积/受版权保护的本地音视频**」，因此采用 **三级分层备份策略**：

### Tier 1：Git 代码与元数据版本控制（面向历史追溯 & GitHub 分享）
- **纳入 Git 的内容**：
  - `analyzer/`、`renderer/src/`、`scripts/`、`docs/`、`worklog/`、`handoffs/`、`.agents/skills/music_analysis/`、`README.md`、`AGENTS.md`、`pyproject.toml`、`uv.lock`、`renderer/package.json`、`renderer/package-lock.json`。
  - 单曲的纯文本/轻量化分析成果（可选，视版权与分享需求决定是否提交）：如分析文稿 `analysis.md`、结构化参数 `project.json`、`LOG.md`、`manifest.json`。
- **严禁纳入 Git 的内容**（已写入 `.gitignore`，每次提交前仍须 `git status` 复核）：
  - 原版商业音频（`songs/*/raw/`、`*.mp3`、`*.wav`、`*.flac`）
  - 分轨音频与切片（`songs/*/stems/`、`songs/*/clips/`）
  - 渲染视频成品（`songs/*/exports/`、`*.mov`、`*.mp4`、`*.webm`）
  - 虚拟环境、依赖目录、模型权重与本地快照包（`.venv/`、`node_modules/`、`backups/*.zip`）
- **Commit 节奏**：
  - 每完成一个可验证的工程节点即做一次原子 commit，使用清晰前缀：`feat:`、`fix:`、`docs:`、`chore:`、`skill:`、`song(<slug>):`。
  - 重大重构或版本里程碑前打 Git tag（如 `v0.1-scaffold`、`v0.2-first-song`、`v1.0-skill-release`）。

### Tier 2：修改前自动快照备份（`scripts/backup.py` → `backups/`）
- **何时必须触发快照**：
  1. 手动精修或批量重写 `songs/<slug>/project.json` / 五线谱音符 / 歌词时间轴前。
  2. 重构 Remotion 公共组件或升级依赖（`pyproject.toml` / `package.json`）前。
  3. 每次准备打包/修订 `.agents/skills/music_analysis/` 前。
- **执行命令**：
  ```powershell
  uv run python scripts/backup.py --reason "before-score-edit"
  ```
- **备份内容与策略**：
  - 将全仓库关键轻量化资产（`docs/`、`worklog/`、`handoffs/`、`songs/*/project.json`、`songs/*/analysis.md`、`songs/*/LOG.md`、`songs/*/subtitles/`、`.agents/skills/`、`analyzer/`、`renderer/src/`、`scripts/`）打包为带时间戳的 `backups/backup_YYYYMMDD_HHMMSS_<reason>.zip`，并附带 `BACKUP_MANIFEST.json`（含 SHA-256 校验与当前 Git commit）。
  - 自动保留策略：默认保留最近 **20 份** 快照（可通过 `--keep` 调整，超限时自动清理最早的旧快照，防止占满磁盘）。

### Tier 3：本地大体积音视频与原素材不可变保护
1. **原始音频只读原则（Immutable Raw Audio）**：
   - 用户提供的本地原曲放入 `songs/<slug>/raw/` 后**永不原地覆盖、永不删除**。
   - 初始化曲目时，`scripts/new_song.py` 或分析 CLI 会计算原音频的 **SHA-256 哈希、时长、采样率、声道数** 写入 `songs/<slug>/manifest.json`，保证任何时候都知道某份动画对应哪一版原音频。
2. **输出成品版本递增原则（Versioned Exports）**：
   - 所有导出的透明通道 `.mov`、绿幕 `.mp4`、预览 `.mp4`、单拎出来的音频切片 `.wav` 和剪映 `.srt` 统一按版本号存放：
     - `songs/<slug>/exports/v1/`
     - `songs/<slug>/exports/v2/`
   - 修改重渲染时优先写新版本目录（或带时间戳文件名），确认新版在 Premiere 无误后，再由用户决定是否清理旧大文件。
3. **人工精修保护原则**：
   - 自动分析脚本输出到 `analysis.auto.json`，手工或 AI 精修后的定稿文件为 `project.json`。重新跑音频分析算法时**默认只覆盖 `analysis.auto.json`，绝不静默覆盖人工精修过的 `project.json`**（除非显式传入 `--overwrite-project` 并先跑 `backup.py`）。

---

## 四、快速回滚指南（Recovery Playbook）

- **代码/组件改坏**：`git status` / `git diff` 核查后，用 `git checkout -- <file>` 或 `git revert <commit>` 恢复。
- **单曲 JSON / 文稿 / Skill 误改**：从 `backups/` 中找到改动前最近的 `backup_*.zip` 解压对应文件，并记录一条 `ROLLED_BACK` 日志到 `worklog/`。
- **分轨/切片音频缺失或损坏**：因 `raw/` 不可变且 `manifest.json` 与 `LOG.md` 记录了完整命令参数，直接重跑对应 `music-analyze` 命令即可无损重建。
