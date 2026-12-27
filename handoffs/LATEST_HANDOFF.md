# AI 交接单 · music_analysis v0.5

2026-12-27 21:41（UTC+8） · [工作日志 S025–S028](../worklog/2026-12-27.md) · [Skill 主入口](../.agents/skills/music_analysis/SKILL.md)

## 1. 本次范围

沿用 v0.4 的五维分析、原混与分轨听审、自动谱和人工覆盖校核、三阶段确认及底层修复。v0.5 重点解决怎样让普通乐迷听懂作品的吸引力。主提示词仍为 104 行，具体方法放在[分析框架](../.agents/skills/music_analysis/references/ANALYSIS_FRAMEWORK.md)。

- 新歌先用 `scripts/new_song.py` 创建六部分文稿，核准起拍、速度与音源后分析。开篇以短乐评解释值得回听的音乐关系，分开事实、个人解读与未做的设想。无法播放时只交注明未听审的草稿。交付后等用户确认再预览。
- v0.5 时间轴五列依次为时间、大字、解释、声部和画面。8–20 字大字可保留有依据的数字和专业细节。小字要让读者多听出一层意思。预览用 `cues[].text`、`detail`、`focus` 带入，缺少或重复解释会提示复核。已有 v0.4 文稿遵循原有六部分检查，旧自由稿保留基本校验。
- 执行 `.venv\Scripts\python.exe -m music_analyzer.cli check songs/<slug> --stage N`。程序只检数据。复听、判断文稿说服力与实测页面仍需单独进行。保留手工工程，确认预览且用户要求终稿后才做阶段 3。详见 [README](../README.md)。

## 2. 验证范围与现有样例

- 49 项单元测试通过。四次独立短稿试写使用构造的听审笔记，覆盖单声部、说唱、手鼓、自由速度人声与弦乐。未以多首录音评估成稿稳定性。通用 `quick_validate.py` 不接受下划线，沿用本项目已注册的 `music_analysis` 名称。
- 此前已在单曲的 `versions/v0.4/` 独立完成分析、对比与 HTML 实测。旧版原稿与预览保留。使用 v0.4 子目录已复核的 142 BPM、首个强拍 1 秒，避免和旧目录参数混用。乐评试稿未合入 HTML。详见同日工作日志 S015–S024。
- 本次回归只读检查了 v0.4 样例的阶段 2 数据，未重新分析或渲染单曲。v0.4 工程修复与此前端到端验证见同日 S007–S014。

## 3. 工程边界

当前工作保留在本地工作区。原曲、手工 MIDI 和既有导出受保护，歌曲数据和模型权重不进 Git。仅按用户明确请求备份代码，GitHub 上传由用户手动执行。

## 4. 既有开发环境记录（v0.3）
- **GPU / Python**: RTX 4060 Laptop 8GB (CUDA 12.9 driver)；`.venv` CPython 3.11.4 + `torch 2.7.1+cu126` + `torchaudio 2.7.1+cu126` + `torchvision 0.22.1+cu126` + `demucs 4.1.0` + `adtof-pytorch 0.1.0` + `onnxruntime 1.32.0` + `basic-pitch 0.4.0` (`--no-deps` 纯 ONNX，零 TensorFlow) + `mt3-infer 0.2.0` (`transformers==4.44.2`)。
- **沙箱注意点**:
  - 沙箱内用 `.venv\Scripts\python.exe -m music_analyzer.cli ...` 代替 `uv run`（避免 uv trampoline 路径规范化报错）。
  - Remotion 静态帧 `remotion still`、`tsc`、Demucs 分轨、Basic Pitch + ADTOF 扒谱、`export-html` 均可 100% 离线在沙箱内运行；仅网络下载与 Remotion 编码调用内置 `ffmpeg.exe` 时需放行外部运行。
  - 切勿无约束 `uv pip install basic-pitch`（会拉取 TensorFlow 2.15 并把 PyTorch 替换为 CPU 版），务必按 `README.md` 固定 CUDA PyTorch 并 `--no-deps` 装 `basic-pitch`。
