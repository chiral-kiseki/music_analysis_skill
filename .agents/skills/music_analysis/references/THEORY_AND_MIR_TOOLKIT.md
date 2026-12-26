# 技术指标实测、多轨扒谱与论文映射工具箱（Theory-to-MIR & AMT Toolkit）

本手册将现代 MIR / 音乐学论文方法与本地 GPU **多轨神经网络扒谱（`transcribe.py`）**、**量化声学测度（`metrics.py`）**直接映射为一键可复现 CLI，确保每一次拆解与可视化都**有真实乐谱、有声学证物、有听觉对照**。

```powershell
# 1. 多轨神经网络扒谱（默认 hybrid = Basic Pitch ONNX + ADTOF 鼓谱）+ 左右声道试听对照
.venv\Scripts\python.exe -m music_analyzer.cli transcribe songs/<slug> --bpm <BPM> --export-auditions

# （可选）导入人工精修或外部现成单轨 MIDI 覆盖 AI 初稿（绝不被后续重跑覆盖）
.venv\Scripts\python.exe -m music_analyzer.cli import-track-midi songs/<slug> guitar path/to/guitar.mid

# 2. 一键输出全曲 Soundbox / 切分度 / 人声音域 / 和声张力 / Farbood 张力曲线 + 轻量化分轨试听 MP3
.venv\Scripts\python.exe -m music_analyzer.cli metrics songs/<slug> --export-previews

# 确定精确段落边界后，传入段落 JSON 生成按乐段分组的精准对比表
.venv\Scripts\python.exe -m music_analyzer.cli metrics songs/<slug> --bpm <BPM> --sections-json songs/<slug>/sections_windows.json
```

---

## 零、多轨神经网络扒谱层（`analyzer/music_analyzer/transcribe.py`）

> **铁律**：严禁绕过扒谱层直接用原始 CQT 频谱找峰画吉他（会把失真 2/3/4 倍频泛音画成满屏假线），也严禁用 4 频段带通滤波画鼓点（军鼓/底鼓中低频会串成假嗵鼓）。

| 声部轨 | 默认引擎 (`--engine hybrid`) | 乐器专项清洗策略 | 产出与覆盖机制 |
| :--- | :--- | :--- | :--- |
| **人声 (`vocals`)** | `Spotify Basic Pitch` (ONNX，零 TensorFlow) | `100–1150 Hz`；分轨 RMS 门限 `-42 dBFS`；单音旋律解码 + 消除抖动微裂 | `midi/auto/vocals.mid`（可被 `midi/overrides/vocals.mid` 覆盖） |
| **电吉他 (`guitar`)** | `Spotify Basic Pitch` (ONNX) | `75–1350 Hz`；RMS 门限 `-46 dBFS`；失真八度/十二度泛音抑制 + 相邻半音去重 + ≤3 声部纯乐谱上限 | `midi/auto/guitar.mid`（可被 `midi/overrides/guitar.mid` 覆盖） |
| **电贝斯 (`bass`)** | `Spotify Basic Pitch` (ONNX) | `32–300 Hz`；RMS 门限 `-44 dBFS`（彻底消灭静音抽空段假音）；严格单音 + 强低八度基音优先 | `midi/auto/bass.mid`（可被 `midi/overrides/bass.mid` 覆盖） |
| **钢琴 (`piano`)** | `Spotify Basic Pitch` (ONNX) | `27.5–4200 Hz`；RMS 门限 `-46 dBFS`；≤4 声部复音清洗 | `midi/auto/piano.mid`（仅在活跃轨 `>-55 dBFS` 时生成） |
| **架子鼓 (`drums`)** | **`ADTOF-pytorch`**（GPU FrameRNN 神经网络鼓谱） | RMS 门限 `-44 dBFS`；标准 GM 鼓映射（`36` 底 / `38` 军 / `47` 嗵 / `42` 踩镲 / `49` Crash 大镲 / `51` 叮叮镲），彻底消除假嗵鼓 | `midi/auto/drums.mid`（可被 `midi/overrides/drums.mid` 覆盖） |

- **可选备选引擎**：支持 `--engine yourmt3`（OpenMIRLab `mt3-infer` YourMT3+ Perceiver-TF MoE，需 `transformers==4.44.2`）。实测在 Demucs 分离后的干净单轨上，`hybrid`（Basic Pitch ONNX + ADTOF）比 `yourmt3` 更准、更快（15×）且无邦戈/康加杂音。
- **左右声道听觉自检**：`--export-auditions` 自动生成 `songs/<slug>/midi/auditions/audition_<stem>.mp3`（左耳原分轨 / 右耳 MIDI 合成音），可直接戴耳机或用 `read_file` 核验扒谱准确度；同时自动合并总谱 `songs/<slug>/midi/full_band.mid` 与统一索引 `songs/<slug>/midi/score.json`。

---

## 一、从理论概念到 Python 实测指标速查表

| 论文 / 理论概念 | 对应可计算指标 | Python 实现要点（基于 6 轨 WAV） | 常见实战避坑 |
| :--- | :--- | :--- | :--- |
| **长程节拍与拍号稳定度** | Multi-bar Autocorrelation BPM & Downbeat Grid | 先用 `drums.wav` 的 `onset_strength` 做 4/8 小节自相关寻峰，再跨 32–96 小节结构边界验证 `(t_end - t_start) / bars` | 单次 `librosa.beat_track` 遇到前奏拍手/大休止极易偏 ±1–3 BPM，**必须做长程小节跨度核验** |
| **Witek / Longuet-Higgins 切分度** | Off-beat / On-beat Energy Ratio & 16th-Step Syncopation Score | 在 16 分网格上，按强弱拍权重（Beat 1=0, Beat 3=-1, Beat 2/4=-2, 8th=-3, 16th=-4）统计非强拍起音紧跟强拍休止的占比 | 区分“鼓组切分”与“旋律/吉他抢拍（Anticipation）”，分别对 `drums.wav` 与 `vocals/guitar.wav` 计算 |
| **Temperley 音域与旋律统计** | Section Vocal Pitch Quartiles (`p5 / median / p97 / max`) & Interval Histogram | 对 `vocals.wav` 跑 `librosa.pyin(fmin=110, fmax=1100)`，按段落过滤 `voiced_prob > 0.35` 后算分位数与相邻音程跳进比 | 用 `p5` 和 `p97` 避开瞬态假音/换气杂点；`median` 差值最能准确量化主副歌音区跃升 |
| **Nobile 功能回路 & Chew 调性张力** | Per-Bar Bass Root (`pyin`) + Harmonic Stem CQT Chroma | 低频根音取 `bass.wav`（`fmin=35, fmax=260`）小节众数，和声色彩取 `guitar+piano+other` 的 `chroma_cqt` 均值，比对主调音阶离调能量（非调内音占比） | 主歌撤贝斯时 `bass.wav` 为静音（<-65 dBFS），此时根音须改由 `guitar/piano` 低频频段读取 |
| **Allan Moore 三维 Soundbox（高度）** | Per-Section Spectral Centroid & Band Energy Ratio (Sub / Mid / Air) | 用 `librosa.feature.spectral_centroid` 与分频带 RMS（`20-120Hz` 低频地板、`120-2kHz` 中频、`5k-16kHz` 高频空气）对比各段落 | 量化“主歌闷/干 → 副歌亮/开”的客观依据 |
| **Allan Moore 三维 Soundbox（宽度）** | Stereo Side-to-Mid Ratio (`RMS(L-R) / RMS(L+R)`) & L/R Correlation | 直接读取立体声 `mix_48k.wav` / `guitar.wav` / `vocals.wav` 计算 `mid=(L+R)/2`, `side=(L-R)/2` 的分贝差 | 瞬间量化单声道聚焦（主歌/桥段）vs 宽立体声双吉他/叠录和声墙（副歌） |
| **McAdams 配器分组与织体密度** | Per-2s / Per-Bar 6-Stem dBFS Matrix & Active Stem Count | 计算 6 条分轨每 2 秒/每小节 RMS dBFS；低于 `-55 dBFS` 判为静默，找出真实乐队编制与隐藏抽空段 | 极易揪出人耳易忽略的编曲杀手锏（如某轨全程静默、主歌贝斯消失 26 秒、鼓手突停 1 小节） |
| **Farbood 综合张力曲线** | Standardized Multi-Parameter Convergence (`z-score` 聚合) | 将每小节 `响度 dB`、`音高高度`、`起音密度`、`频谱质心`、`和声离调度` 归一化对比，标出同步共振峰与刻意错位点 | 用来精准锁定全曲 3–5 个最值得放动画组件或 Solo 切片的高能瞬间 |

---

## 二、逐轨听审防超限实操规范

- `htdemucs_6s` 输出的 48kHz 24-bit 立体声 WAV 面向 Premiere Pro 无损剪辑，单轨约 60–75 MB。
- AI 进行逐轨听审时，**绝不修改原始 48kHz WAV**，而是用 `imageio-ffmpeg` 在临时目录转出 96kbps 预览 MP3（每 2 分钟约 1.4 MB），再通过 `read_file` 逐轨听审 `drums` / `bass` / `guitar` / `piano` / `vocals`：
  - 重点核听算法看不出的微操：**人声吸气声、和声叠录进出点、鼓组鬼音（Ghost Notes）与反镲、贝斯滑音（Slide）/高把位旋律、吉他闷音（Palm Mute）/击勾弦（Hammer-on/Pull-off）**。

---

## 三、核心参考文献索引（供深度拆解引用）

1. **Moore, A. F.** (2012). *Song Means: Analysing and Interpreting Recorded Popular Song*. Ashgate. （三维 Soundbox 与录音即文本）
2. **Temperley, D.** (2018). *The Musical Language of Rock*. Oxford University Press. （摇滚音级统计、抢拍切分 Anticipatory Syncopation、旋律-和声剥离）
3. **Nobile, D.** (2020). *Form as Harmony in Rock Music*. Oxford University Press. （功能回路 Functional Circuits 与曲式-和声一体化）
4. **Witek, M. A. G., Clarke, E. F., Wallentin, M., Kringelbach, M. L., & Vuust, P.** (2014). *Syncopation, Body-Movement and Pleasure in Groove Music*. PLoS ONE. （切分与律动倒 U 型关系）
5. **Longuet-Higgins, H. C., & Lee, C. S.** (1984). *The Rhythmic Interpretation of Monophonic Music*. Music Perception. （切分度量化模型）
6. **Farbood, M. M.** (2012). *A Parametric, Temporal Model of Musical Tension*. Music Perception. （多参数动态音乐张力模型）
7. **Chew, E.** (2014). *Mathematical and Computational Modeling of Tonality: Theory and Applications*. Springer. （Spiral Array 调性张力几何模型）
8. **Huron, D.** (2006). *Sweet Anticipation: Music and the Psychology of Expectation*. MIT Press. （ITPRA 期待心理模型）
9. **Narmour, E.** (1990). *The Analysis and Cognition of Basic Melodic Structures*. University of Chicago Press. （暗示-实现 I-R 旋律模型）
10. **Pearce, M. T.** (2005/2018). *IDyOM: Statistical Learning and Probabilistic Prediction in Music Cognition*. （信息动力学旋律预测）
11. **McAdams, S.** (2019). *Timbre as a Structuring Force in Music* / Orchestration Auditory Grouping. （配器融合与听觉分组）
12. **Senn, O., Kilchenmann, L., et al.** (2016–2023). Groove & Microtiming empirical studies in popular/funk drumming. （微时间与律动感知）
