# 技术向音乐深度拆解框架（Research-Backed Analysis Framework）

本框架将**现代流行音乐学（Popular Musicology）**、**音乐信息检索（MIR）**与**音乐认知科学（Music Cognition）**的核心论文方法，系统性地转化为面向 B 站技术向音乐拆解（融合 `BV1dsqEBBE8Z` 风格 A 极简专业短评 + `BV1M1486MEX1` 量化可视化组件）的可执行分析标准。

---

## 一、五维技术分析轴（Five Paper-Backed Axes）

### 轴 1：旋律轮廓与心理期待（Melody & Expectation）
> **理论来源**：Eugene Narmour（1990）*Implication-Realization (I-R)* 模型、David Huron（2006）*ITPRA* 期待理论、Marcus Pearce *IDyOM* 信息动力学、David Temperley *Melodic-Harmonic Divorce*（旋律-和声剥离）。

分析时必须核查并量化：
1. **音域阶梯与中位音高跃迁**：分段实测人声 `p5 / median / p97 / max`（如主歌锁窄胸声念白 → 导歌爬梯拉宽跨度 → 副歌整八度或纯五度跃迁）。
2. **暗示-实现（I-R）机制**：大跳上行（Leap）之后是否反向级进回落（Reversal）完成闭合，还是继续高位悬停制造紧迫感？
3. **期待违背与延迟解决（ITPRA）**：找出**蓄力张力点（Tension）**、**预测命中点（Prediction）**与**打破惯性的意外高潮（Appraisal）**（如突然弱起、休止截断、假声滑音或超长保持音）。
4. **旋律-和声剥离（Melodic-Harmonic Divorce）**：检查主旋律是否刻意停留在五声音阶/持续音上，不跟随底层和弦根音走传统声部进行，从而制造摇滚/流行特有的自由张力。

---

### 轴 2：律动、切分度与微时间（Groove, Syncopation & Microtiming）
> **理论来源**：Longuet-Higgins & Lee（1984）切分指数、Witek et al.（2014, *PLoS ONE*）切分-律动“倒 U 型曲线”、David Temperley *Anticipatory Syncopation*（抢拍切分）、Olivier Senn & Kilchenmann 微时间（Microtiming）研究。

分析时必须核查并量化：
1. **切分度与“身体补拍空隙”（Witek 倒 U 型原理）**：
   - 过于平整无切分显得呆板，过度混乱则丢拍；最上头的律动（Groove）往往落在**中等切分度**——重音避开强拍制造“听觉空缺”，迫使听众身体不自觉去“补拍”。
2. **提前抢拍（Anticipatory Syncopation, Temperley）**：
   - 核查和弦换轨、底鼓、吉他扫弦或人声关键词是否提前 **半拍（8 分）或 1/4 拍（16 分）** 切入，制造“被往前拽着跑”的紧迫推进感。
3. **节拍层级与过门/停顿设计**：
   - 写出关键乐器的 16 分音符步进型（如 `xoo---x-|xoo+----`、`xo--|xx--`）。
   - 识别 **Stop-Time 齐奏切停**、**单轨撤鼓让位**、**反镲吸气休止**等“打断→重启节拍预测”的律动开关。
   - 观察同曲不同段落的鼓点密度（hits/s）与音色干湿转换（如闭镲/鼓边干拍 vs 全开吊镲/Crash 音墙）。

---

### 轴 3：曲式即和声与调性张力（Form-as-Harmony & Tonal Tension）
> **理论来源**：Drew Nobile（2020）*Form as Harmony in Rock Music*（功能回路 Functional Circuit）、Elaine Chew *Spiral Array* 调性张力模型（Cloud Diameter / Tensile Strain）、日系流行/摇滚和声语汇（王道进行 `IV-V-iii-vi`、小室进行 `vi-IV-V-I`、同主音小调借用）。

分析时必须避免“只报和弦名字”，而是阐明**功能轨迹**：
1. **功能回路判定（Nobile）**：
   - **开放悬停回路**（停在 `V` / `ii` / `IV`）：抛出悬念或问句感，推向下一句；
   - **闭合落地回路**（收束到 `I`）：提供情绪落点与笃定回答；
   - **循环悬浮（Loop / Shuttle）**：在无强属主解决的 2–4 个和弦间往复（常见于主歌铺垫或“不回家的结尾”）。
2. **调性张力偏移（Chew / Modal Mixture）**：
   - 标注**副属和弦**（如 `V/vi` 却假终止到 `IV`，制造期待落空惊喜）、**平行小调借用**（`IVm`、`bVI`、`bVII` 带来日系“切ない / 酸涩感”）、**高音持续踏板音**（吉他空弦 `E/B` 或钢琴顶音贯通换和弦）、以及**半音/全音转调**。
3. **重复段落的“拒绝复读机”变奏（Strophic Variation）**：
   - 强制对比 **主歌一 vs 主歌二**、**副歌一 vs 副歌二/终极副歌** 的和声微调、小节扩充（如 16→24 小节）或编配换血。

---

### 轴 4：三维声箱空间与配器分组（3D Soundbox & Orchestration Grouping）
> **理论来源**：Allan Moore *Song Means*「三维声箱（Soundbox）」理论、Stephen McAdams 配器知觉与听觉分组（Auditory Grouping: Blend vs Segregation）、Peeters & McAdams 音色声学描述符（Spectral Centroid / Flux）。

把录音成品当作三维空间来拆解（而非只看乐谱）：
1. **三维声箱（Soundbox）动态**：
   - **高度 Height（频谱占领）**：低频地板（贝斯/底鼓 40–150Hz）何时刻意抽空？高频天花板（开镲/人声空气感/吉他泛音 >5kHz）何时拉亮？
   - **宽度 Width（立体声像）**：单声道窄聚焦（孤立清音吉他 / 干声主唱）如何瞬间撑开为极宽的左右双轨吉他/叠录和声墙？
   - **景深 Depth（干湿前后）**：极干贴耳（Dry & Close，窒息/亲密）vs 混响拉开（Wet & Spacious，宏大/释怀）。
2. **配器听觉分组（McAdams）**：
   - **融合（Blend）**：多件乐器同步齐奏或音色咬死成一股巨流（如底鼓+贝斯+失真吉他同点重击）；
   - **分离（Segregation / Wall of Melodies）**：在主唱留白缝隙中，吉他/贝斯/键盘跳出来做独立复调应答或高把位旋律化跑动。
3. **编曲加减法曲线**：基于 `htdemucs_6s` 实测数据，追踪全曲每一段的真实在响件数与声部进出时间点。

---

### 轴 5：多参数综合张力共振（Parametric Tension Convergence）
> **理论来源**：Morwaread Farbood（2012, *Music Perception*）*A Parametric, Temporal Model of Musical Tension*。

解释任何高潮（Drop/Chorus）或跌落（Breakdown/Bridge）时，检查以下 6 个参数是**同向共振**还是**刻意错位**：
`和声张力` × `音高高度` × `响度动态 (dBFS)` × `起音密度 (Onset Density)` × `切分复杂度` × `频谱亮度 (Spectral Centroid)`。
- **同向共振**（例如副歌瞬间：低频补齐 + 音高跳高八度 + 响度飙升 + 吊镲拉亮频谱）→ 极致释放/爆炸感；
- **刻意错位**（例如终极副歌前 4 小节：音高已跳到最高、但鼓贝暂不进）→ 极强悬空感与二段二次爆破！

---

## 二、内硬外通：把硬核技术翻译给普通乐迷（风格 A 主交付规范）

本项目的核心受众是**喜欢这首歌、想知道“它为什么让我听着这么上头”的普通乐迷**。因此执行严格的**双层表达标准**：
- **底层分析（`analysis.md` 技术档案、`metrics.json`、`midi/score.json`）**：100% 学术严谨、看真乐谱说话、靠分轨与实测数据佐证。
- **前台文案（风格 A 顶部大字、`style_a_cues.json`、HTML/视频界面所有标签）**：**严禁把学术黑话直接甩到屏幕上**（不要在画面写 `Farbood Z`、`r=0.98`、`Side/Mid dB`、`LHL`、`Spectral Centroid`），必须翻译成直白、有画面感的日常语言！

### 撰写四铁律
1. **每条背后必须有真实技术抓手**（声部撤空、音高翻倍、立体声铺开、鼓手停拍、切分抢拍、和弦转向），绝不说空泛废话。
2. **大字严控 8–20 字**：上安全带主标题 1.5 秒内能一眼读完，补充原因放在右上角简短白话卡片（1–2 句）。
3. **因果压缩成“听见的变化 + 身体的感觉”**：直接把编曲动作与情绪体感连起来。
4. **同步配套真实乐谱与中文歌词**：画面同步给出真实 MIDI 轨、节拍器、和弦情绪标签与**精准卡点的中文歌词（附淡色原语）**。

### 三级表达对照示例
| ❌ 空泛废话（禁止） | ⚙️ 底层实证（写进技术档案） | ✅ 乐迷向风格 A 屏幕上大字（标准） |
| :--- | :--- | :--- |
| 这里主歌氛围很压抑 | 贝斯静音 26.5s (`-73 dBFS`) + `Side/Mid=-19.6 dB` (`r=0.98`) | `声音被收窄到正中间，像挤在早高峰车厢里` |
| 副歌一下子爆发太爽了 | 主唱中位音高 `F#3→F#4 (+12st)` + 声场扩 `+10 dB` + Crash 开镲 | `副歌炸开！主唱拔高整整一个八度，声音瞬间铺满双耳` |
| 鼓点这里打得很带感 | 16 分反拍切分留空（Witek 倒 U 律动）+ 1 小节 Stop-Time | `鼓手突然全停一秒！故意让位给贝斯耍个帅` |
| 桥段听着很治愈 | 鼓贝撤空 27s，仅剩宽立体声清音吉他 `-31.4 dBFS` 独白 7s | `连主唱也安静了：留出 7 秒纯吉他呼吸，放空耳朵` |
| 尾奏很有情绪张力 | 和声悬停循环不回主和弦 + 假声滑上 `D5` | `不肯落地收尾：把最后一口气留在半空中慢慢飘散` |
