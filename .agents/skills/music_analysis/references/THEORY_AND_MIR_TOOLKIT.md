# 技术指标实测、多轨扒谱与论文映射工具箱（Theory-to-MIR & AMT Toolkit）

执行命令见 [README 单曲流程](../../../../README.md)。先估拍和听审，再按确认值扒谱。下表记录工程实现，引用的研究用于提出问题。自动谱、曲调和和弦候选都需要结合实际音频核验。

---

## 零、多轨神经网络扒谱层（`analyzer/music_analyzer/transcribe.py`）

> **铁律**：严禁绕过扒谱层直接用原始 CQT 频谱找峰画吉他（会把失真 2/3/4 倍频泛音画成满屏假线），也严禁用 4 频段带通滤波画鼓点（军鼓/底鼓中低频会串成假嗵鼓）。

| 声部轨 | 默认引擎 (`--engine hybrid`) | 乐器专项清洗策略 | 产出与覆盖机制 |
| :--- | :--- | :--- | :--- |
| **人声 (`vocals`)** | `Spotify Basic Pitch` (ONNX，零 TensorFlow) | `100–1150 Hz`；分轨 RMS 门限 `-42 dBFS`；单音旋律解码 + 消除抖动微裂 | `midi/auto/vocals.mid`（可被 `midi/overrides/vocals.mid` 覆盖） |
| **电吉他 (`guitar`)** | `Spotify Basic Pitch` (ONNX) | `75–1350 Hz`；RMS 门限 `-46 dBFS`；失真八度/十二度泛音抑制 + 相邻半音去重 + 目标最多 3 个声部，短尾音可能重叠 | `midi/auto/guitar.mid`（可被 `midi/overrides/guitar.mid` 覆盖） |
| **电贝斯 (`bass`)** | `Spotify Basic Pitch` (ONNX) | `32–300 Hz`；RMS 门限 `-44 dBFS`（抑制弱信号误报）；严格单音 + 强低八度基音优先 | `midi/auto/bass.mid`（可被 `midi/overrides/bass.mid` 覆盖） |
| **钢琴 (`piano`)** | `Spotify Basic Pitch` (ONNX) | `27.5–4200 Hz`；RMS 门限 `-46 dBFS`；≤4 声部复音清洗 | `midi/auto/piano.mid`（仅在活跃轨 `>-55 dBFS` 时生成） |
| **架子鼓 (`drums`)** | **`ADTOF-pytorch`**（GPU FrameRNN 神经网络鼓谱） | RMS 门限 `-44 dBFS`；标准 GM 鼓映射（`36` 底 / `38` 军 / `47` 嗵 / `42` 踩镲 / `49` Crash 大镲 / `51` 叮叮镲），注意核听串音误报 | `midi/auto/drums.mid`（可被 `midi/overrides/drums.mid` 覆盖） |

- **可选备选引擎**：支持 `--engine yourmt3`（OpenMIRLab `mt3-infer` YourMT3+ Perceiver-TF MoE，需 `transformers==4.44.2`）。已有单曲对比记录，换曲后需重新抽听，速度与准确度不作保证。
- **左右声道听觉自检**：`--export-auditions` 自动生成 `songs/<slug>/midi/auditions/audition_<stem>.mp3`（左耳原分轨 / 右耳 MIDI 合成音），可用支持音频的工具或耳机抽查起音、漏音和串音；同时自动合并总谱 `songs/<slug>/midi/full_band.mid` 与统一索引 `songs/<slug>/midi/score.json`。

---

## 一、读懂测量结果

使用 `metrics.json` 时先对齐 `durationSec`、`bpmUsed`、`beatOffsetSec` 和窗口来源。未提供分段且工程无段落时会按固定小节数分块；这类块不能直接命名为主歌或副歌。计算实现见 [metrics.py](../../../../analyzer/music_analyzer/metrics.py)。文献用于解释观测，项目指标仅按以下定义解读。

| 分析对象 | 代码实际测量 | 使用边界与复核 |
|---|---|---|
| 速度与强拍 | `bpmBeatTrack` 是候选初值，`bpmRefined` 在附近用 4 拍和 8 拍的起音自相关优化。`bpmCandidates` 列出半速、原速和倍速供核拍 | 优先活跃鼓轨，静音时改用混音。估计的拍内相位不能确定哪一拍是小节第一拍。没有足够拍点时保留空估计，不能把指定值称为自动识别 |
| 鼓组切分 | `syncopationIndex` 按每小节 16 格强度归一化，阈值 0.28。比较起音格与下一格的节拍权重，遇到更强且空的格累加加权差 | 第 1 拍权重 0，第 3 拍 −1，第 2/4 拍 −2，其他八分位 −3，十六分位 −4。末格回看本小节首格。该简化量不能预测听众的律动感 |
| 反拍与提前 | `offbeatEnergyRatio` 为落在四个正拍格以外的起音能量占比。`anticipatoryRate` 取最后两格的能量占比。`drumOnsetRatePerSec` 是鼓起音峰数除以秒数 | 不等同于 MIDI 击打次数或实际抢拍率。另听声部是否在下一强拍延续，微时间需对未量化起音另测 |
| 旋律与音区 | 人声 pYIN 110–1100 Hz，筛选有声且概率大于 0.35 的帧。分段统计 p5、中位、p97、最大值与 p97−p5 跨度 | `vocalLeapRate` 统计相邻有效帧四舍五入后的非零音高变化中至少 3 半音的比例。休止、颤音、滑音、叠唱和八度误判都会影响结果 |
| 调性与和声 | 全曲 Chroma 与大小调轮廓相关。`bassRoot` 是符合门限的贝斯估计音高中最常出现的音。`topChordPcs` 是小节平均色度前三位；`outOfKeyRatio` 是相对全曲音阶的调外色度比例 | 相关系数不是正确率。手动改调后原估计的相关性不能证明指定调性。低音可能是转位、经过音或踏板，色度排名不能唯一确定和弦。用逐次换和弦位置的持续音和解决核验 |
| 频谱高度与明暗 | 混音降采样至 22.05 kHz 后计算频谱质心和功率占比。低频 20–120 Hz、中频 120–2500 Hz、高频 5 kHz 至约 10.8 kHz | 频带并未覆盖全谱，比例无需合为 1。质心上升可能来自镲片、人声、泛音或编配变化，不能代替音高或混响测量 |
| 声像宽度 | 混音 `mid=(L+R)/2`，`side=(L−R)/2`。`stereoSideMidDb` 是 side 和 mid 的 RMS 分贝差，`stereoCorrelation` 是左右相关系数 | 优先比较同曲相邻段。在静音或相位抵消窗口需另听。要判断某一声部的声像，必须单独核听或测量该声部 |
| 活跃声部 | `trueLineup` 是全曲 RMS 高于 −55 dBFS 的分轨类别。静音区间按 0.5 秒步长查找持续至少 4 秒的弱信号。小节活跃阈值为 −48 dBFS，乐段通常用段内小节电平中位数 | 分离残留、门限和单声道折叠会改变结果。单个短音可能被段落统计忽略，需回查小节及原混音 |
| 动态与综合强度 | `dynamicRangeDb` 为有效小节 RMS 的 p95−p10。`farboodTensionZ` 是曲内各指标标准分加权和，响度 28%、人声音高 18%、鼓起音密度和活跃分轨数各 16%、频谱质心 12%、声像宽度 10% | 缺失人声音高用有效小节中位数填补，全部缺失时为常量。该分数没有直接计入和声或切分，不是 Farbood 时间模型复现。只在同曲内挑选回听片段 |

## 二、逐轨听审与校正

1. **先校准时间**。在前后两个同等位置的强拍之间数完整拍数，以 `60 × 间隔拍数 ÷ 间隔秒数` 核算速度。例：4/4 下从第 1 小节首拍到第 9 小节首拍有 32 拍间隔。起点对但结尾错时查速度漂移；全程固定偏移时查版本、前导静音与起拍；小节错而拍点对时查弱起和拍号。可用 `--beat-offset` 指定首个已确认的小节起点，避免将它缩减为拍内余数。
2. **按来源听**。`metrics --export-previews` 为活跃轨生成 96 kbps 的 `cache/previews/*_preview.mp3`。用实际可播放的接口核听，必要时缩短到同一窗口。漏掉的弱轨查原始 WAV。压缩预览不适合确认高频细节或精确电平。
3. **同窗交叉验证**。左耳原分轨、右耳简化 MIDI 合成。只比起音、音区、持续与漏错音，不能据此还原音色、弯音或踏板。对静音段检查新起音，对密集段检查泛音残留或真音被删。鼓事件进入工程会按声道和十六分格合并，核查原始细节要回到 `score.json` 及音频。
4. **处理冲突**。先核对混音和分轨是否同一版本、试听文件是否在最后一次改谱后生成。检查单音和复音限制、门限、合并间隙及手工谱对齐。冲突未解时，记录具体秒点、候选读法和影响，前台可不显示不可靠的音符或和弦。
5. **区分检查结果**。`check --stage N` 返回非零时修复确定的数据问题。`Review` 是复听提示。鼓谱时差以不同起音时刻对最近的 `drumOnsetsSec` 求中位差，至少 8 个时刻、中位偏移绝对值 ≥50 ms 且绝对中位差 ≤25 ms 时提示。和弦根音在完整覆盖的小节中同时未见于低音及最强三音级时提示。两种比较都可能漏检或误报，不能自动校时或改和弦。人工工程和自动事件有差异时核对编辑意图。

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
