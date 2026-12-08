# 多模态抑郁倾向评估系统（Multimodal Depression Tendency Assessment）

基于公开中文访谈数据集 **EATD-Corpus**（162 名被试 × 正/中/负三段半结构化访谈）构建的端到端多模态机器学习与深度学习系统。项目针对小样本临床多模态数据中的**数据偏移、预处理泄露、跨模态融合与生产缺失模态退化**等真实工程痛点进行了系统性重构与迭代，提供完整的可复现训练评估管线与可交互 Flask Web 演示界面。

> **免责声明**：本项目为公开科研数据集上的机器学习研究与工程演示原型，评估结果仅供辅助分析参考，**不构成任何临床医疗诊断依据**。

---

## 一、系统架构

```mermaid
flowchart LR
    subgraph Input["三问半结构化访谈输入（正 / 中 / 负）"]
        A["原始语音 (.wav / 麦克风录音)"]
        T["访谈文本 (转写 / 实时输入)"]
    end

    subgraph FE["被试级多模态特征工程（RTX 5060 CUDA）"]
        AF["openSMILE eGeMAPS v02 + 一致能量 VAD\n+ 被试内时长/停顿/韵律对比 (770d)"]
        TF["Erlangshen-RoBERTa 中文情感编码器\n整题与分句极性 + 隐层池化 (3840d)\n+ 心理语言学与正负回答不对称特征 (95d)"]
    end

    subgraph Model["严格折内无泄露建模（5x3 嵌套 CV）"]
        M1["Audio-Only Pipeline\n(SelectKBest / PCA + LR & Ridge)"]
        M2["Text-Only Pipeline\n(PLS / PCA + LR & Ridge)"]
        M3["Early Fusion / Late Fusion\n(分类概率 + SDS 回归双任务融合)"]
        M4["PyTorch 跨模态门控注意力多任务网络\n(BCE + SmoothL1, 输出模态注意力权重)"]
    end

    subgraph Serve["生产推理与 Web 可视化 (Flask)"]
        R["三模式独立路由（无补零偏移）\nmultimodal / text_only / audio_only"]
        UI["Web 交互端：三问访谈 + 浏览器 WAV 录音\n+ 留出验证集一键实测 + 消融报告看板"]
    end

    A --> AF
    T --> TF
    AF --> M1
    TF --> M2
    AF & TF --> M3 & M4
    M1 & M2 & M3 & M4 --> R --> UI
```

---

## 二、核心 ML 工程亮点与问题排查

1. **数据偏移取证与修复（Train/Val VAD 不一致）**
   - 审计发现 EATD-Corpus 原始目录中，`inputs/train/*_out.wav` 有 **0/249** 条经过静音裁剪，而 `inputs/val/*_out.wav` 有 **236/249** 条经过 VAD 裁剪（甚至包含 0.0 秒空文件 `v_79/positive_out.wav`）。
   - 修复方案：在 [src/data_loader.py](src/data_loader.py) 中统一读取原始 `{prompt}.wav`，并在 [src/audio_features.py](src/audio_features.py) 中使用一致的能量 VAD 提取静音/停顿占比特征，彻底消除训练与验证阶段的声学通道偏移。

2. **严格零泄露的嵌套交叉验证与筛查阈值校准**
   - 外层采用 **5 折 × 3 次重复分层交叉验证（Repeated Stratified K-Fold）**，内层采用 **4 折分层 CV**，全部标准化、降维（`PCA` / `SelectKBest(f_regression)` / `PLS`）、SDS 风险混合权重、晚期融合权重及筛查阈值均严格在训练集折内完成，留出集（79 人）完全隔离仅做最终冻结评估。
   - 面向抑郁筛查场景（高漏检代价），在训练集内层 OOF 上于 `Sensitivity >= 0.70` 约束下最大化 **Youden's J** 校准阈值。

3. **特征表征迭代（Iteration 1 → Iteration 2）**
   - **Iter 1 诊断（仅在训练集 `n=83` 分析）**：通用话题检索模型 `BGE-small-zh` 叠加无监督 `PCA(10)` 主要捕捉了访谈话题与说话人性别方差，导致文本单模态 CV ROC-AUC 仅 `0.3980`。
   - **Iter 2 升级**：换用中文情感预训练模型 `IDEA-CCNL/Erlangshen-Roberta-110M-Sentiment` 提取整题/分句极性分布与情感隐层表征；显式构建临床行为不对称特征（训练集中抑郁组积极题平均仅 42.8 字、消极题 83.2 字，正常组为 63.3 vs 69.8；正负字数对数比 $r=-0.325$，语音时长差 $r=-0.327$）；引入折内有监督降维与连续 SDS 回归辅助监督。五种模型的训练集嵌套 CV ROC-AUC 全面提升（文本 `+0.227`，Early Fusion `0.558 → 0.679`，PyTorch 门控融合 `0.583 → 0.682`）。

4. **生产级缺失模态处理（根治补零 Bug）**
   - 旧版 Web 服务在单模态推理时将缺失模态填 0 后送入多模态模型，由于真实音频 MFCC0 中位数约 `-342.5`，填 0 产生极端离群值导致全量偏向单一类别。
   - 新版 [src/predictor.py](src/predictor.py) 为 `multimodal`、`text_only`、`audio_only` 提供独立路由与专用管道，实测低落情绪与健康情绪中文模拟访谈输入能稳定输出明显区分的风险评分与心理语言学指标。

---

## 三、消融实验结果（Iteration 1 → Iteration 2）

数据集划分：训练集 `inputs/train` 83 人（19 名 SDS ≥ 53 阳性，占比 22.9%），留出验证集 `inputs/val` 79 人（11 名阳性，占比 13.9%）。

### 1. 训练集嵌套交叉验证（Repeated 5×3-Fold CV，零泄露）

| 模型方案 | ROC-AUC (Iter1 → Iter2) | PR-AUC / AP | Macro-F1 | 阳性召回 | 平衡准确率 | SDS MAE |
|---|---:|---:|---:|---:|---:|---:|
| 仅音频 (`audio_only`) | 0.5559 → **0.6365** | 0.2691 → **0.3119** | 0.5604 → 0.4636 | 0.4737 → **0.7895** | 0.5806 → 0.5822 | 9.12 → **8.88** |
| 仅文本 (`text_only`) | 0.3980 → **0.6250** | 0.1932 → **0.3714** | 0.4261 → 0.3954 | 0.1053 → **0.7368** | 0.4276 → **0.5169** | 9.19 → **8.92** |
| 早期融合 (`early_fusion`) ★ | 0.5584 → **0.6793** | 0.2802 → **0.4191** | 0.5563 → 0.5473 | 0.3158 → **0.7895** | 0.5563 → **0.6447** | 9.16 → **8.80** |
| 晚期融合 (`late_fusion`) | 0.4202 → **0.6447** | 0.1964 → **0.3470** | 0.5389 → 0.5109 | 0.2632 → **0.6316** | 0.5378 → **0.5736** | 9.22 → **8.96** |
| PyTorch 门控融合 (CUDA) | 0.5831 → **0.6817** | 0.3069 → **0.3717** | 0.5475 → 0.4955 | 0.3158 → **0.7895** | 0.5485 → **0.6057** | 8.88 → **8.59** |

### 2. 留出验证集评估（`inputs/val`, n=79, 11 阳性，严格冻结）

| 模型方案 | ROC-AUC (Iter1 → Iter2) | Macro-F1 | 阳性召回 | SDS MAE |
|---|---:|---:|---:|---:|
| 仅音频 (`audio_only`) | 0.5294 → 0.4291 | 0.4565 | 2/11 → 4/11 | 8.67 → **7.79** |
| 仅文本 (`text_only`) | 0.5989 → **0.5989** | 0.5003 | 4/11 → **7/11** | 8.05 → **7.76** |
| 早期融合 (`early_fusion`) ★ | 0.4612 → **0.5348** | 0.4651 | 4/11 → 2/11 | 9.59 → 9.11 |
| 晚期融合 (`late_fusion`) | 0.5281 → **0.5561** | 0.5011 | 2/11 → 2/11 | 8.41 → **7.70** |
| PyTorch 门控融合 (CUDA) | 0.5829 → 0.5147 | 0.4562 | 1/11 → **5/11** | 7.03 → **7.40** |

> ★ 默认生产多模态模型严格按训练集外层 CV 综合分（`0.6 * ROC-AUC + 0.4 * Balanced Acc`）自动选为 `early_fusion`，未根据留出集结果事后更换模型或调阈值。

### 3. 诊断图表与诚实误差分析

![Modality & Architecture Ablation](artifacts/reports/ablation_comparison.png)
![Validation Diagnostics](artifacts/reports/val_diagnostics.png)

**误差与局限性分析**：
- **小样本高方差与队列漂移**：留出集仅含 11 名阳性样本（占比 13.9%，显著低于训练集的 22.9%），单样本翻转即导致召回波动 9.1%；且音频模态在跨队列留出集上泛化弱于文本模态（Val AUC `0.429` vs `0.599`），PyTorch 门控网络也自发学到了更高的文本注意力权重（约 60%~64%）。
- **单样本声学离群值**：`val_diagnostics.png` 散点图中存在 1 个极端 SDS 回归离群点（由极短音频特征离群值触发 Ridge 线性外推），后续可通过音频特征 Winsorization 截断或引入抗噪语音预训练模型（如 `wav2vec2` / `HuBERT`）及更大规模跨队列语料（如 CMDC）进一步缓解。

---

## 四、目录结构

```text
Depression-main/
├── app.py                        # Flask 后端 API（多模态推理 / 验证集演示 / 评估图表）
├── templates/index.html          # 三标签前端页面（访谈录入 + 浏览器 WAV 录音 + 演示 + 消融看板）
├── src/
│   ├── config.py                 # 全局配置、提示词与 SDS 阈值
│   ├── data_loader.py            # EATD 被试级数据加载（统一原始 .wav 规避 VAD 偏移）
│   ├── audio_features.py         # openSMILE eGeMAPS + 一致能量 VAD + 被试内对比特征
│   ├── text_features.py          # Erlangshen-RoBERTa 情感表征 (CUDA) + 心理语言学特征
│   ├── feature_pipeline.py       # 数据集特征提取与磁盘缓存
│   ├── pytorch_fusion.py         # PyTorch 跨模态门控注意力多任务网络 (CUDA)
│   ├── train.py                  # 严格嵌套 CV 训练、消融、阈值校准与图表导出
│   └── predictor.py              # 三模式生产推理服务与可解释指标生成
├── artifacts/
│   ├── models/                   # 训练产出的生产模型包（.joblib，已 gitignore）
│   ├── cache/                    # 特征缓存（.npz，已 gitignore）
│   └── reports/                  # 迭代评估 JSON 与诊断图表（PNG）
├── inputs/                       # EATD-Corpus 数据目录（train / val，已 gitignore）
├── legacy/                       # 旧版情绪三分类脚本归档（已 gitignore）
└── requirements.txt
```

---

## 五、快速运行

### 1. 环境准备（复用 conda `pytorch` 环境，RTX 5060 CUDA）

```powershell
# 激活环境并安装依赖（若已安装可跳过）
conda activate pytorch
pip install -r requirements.txt
```

### 2. 训练、消融评估与产物生成

```powershell
# 自动使用 RTX 5060 提取/复用特征缓存，执行 5x3 嵌套 CV 与留出集评估
python -m src.train
```

产出文件：
- `artifacts/models/depression_bundle.joblib`
- `artifacts/reports/evaluation_report.json`
- `artifacts/reports/ablation_comparison.png`
- `artifacts/reports/val_diagnostics.png`

### 3. 启动 Web 演示服务

```powershell
python app.py
# 浏览器打开 http://localhost:5000
```

核心 API：
- `GET /api/health` — 服务状态与运行设备检查
- `GET /api/model_info` — 模型配置与消融实验完整指标
- `GET /api/demo_samples` — 获取 12 名留出验证集被试用于一键演示
- `POST /api/assess_demo/<subject_id>` — 对指定验证集被试执行多模态/单模态实时评估并与真实 SDS 对比
- `POST /api/assess` — 接收用户提交的三问文本与/或音频（支持上传或浏览器直接录制 WAV）并返回风险评估与可解释指标
