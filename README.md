# 多模态抑郁倾向评估系统（Multimodal Depression Tendency Assessment）

基于公开中文访谈数据集 **EATD-Corpus**（162 名被试 × 正/中/负三段半结构化访谈）构建的端到端多模态机器学习与深度学习系统。项目针对小样本临床多模态数据中的**数据偏移、预处理泄露、声学离群值外推、跨模态融合与缺失模态退化**等真实工程痛点进行了系统性重构与迭代，集成本地 GPU 语音转文字（Whisper ASR）、可解释风险校准看板、`pytest` 自动化测试与 Docker 一键部署。

> **免责声明**：本项目为公开科研数据集上的机器学习研究与工程演示原型，评估结果仅供辅助分析参考，**不构成任何临床医疗诊断依据**。

---

## 一、系统架构

```mermaid
flowchart LR
    subgraph Input["三问半结构化访谈输入（正 / 中 / 负）"]
        A["语音 (.wav / 浏览器免 ffmpeg 录音)"]
        T["文本 (手动输入 / 本地 GPU Whisper 自动转写)"]
    end

    subgraph ASR["本地 GPU 语音转写 (RTX 5060)"]
        W["faster-whisper / PyTorch Whisper\n仅录音自动转简体中文，触发完整多模态融合"]
    end

    subgraph FE["被试级多模态特征工程（RTX 5060 CUDA）"]
        AF["openSMILE eGeMAPS v02 + 一致能量 VAD\n+ 被试内时长/停顿/韵律对比 (770d)"]
        TF["Erlangshen-RoBERTa 中文情感编码器\n整题与分句极性 + 隐层池化 (3840d)\n+ 心理语言学与正负回答不对称特征 (95d)"]
    end

    subgraph Model["严格折内无泄露建模（Winsorization + 5x3 嵌套 CV）"]
        M1["Audio-Only Pipeline\n(QuantileClipper + SelectKBest/PCA + LR/Ridge)"]
        M2["Text-Only Pipeline\n(QuantileClipper + PLS/PCA + LR/Ridge)"]
        M3["Early / Late Fusion\n(分类概率 + SDS 回归双任务融合)"]
        M4["PyTorch 跨模态门控注意力多任务网络 ★\n(BCE + SmoothL1, 输出模态注意力权重)"]
    end

    subgraph Serve["生产推理与 Web 可视化 (Flask)"]
        R["三模式独立路由（无补零偏移）+ 校准灰区风险分层\nmultimodal / text_only / audio_only"]
        UI["Web 端：录音自动转写 + 灰区进度条与 ±MAE 误差带\n+ 留出验证集一键实测 + 消融报告看板"]
    end

    A --> W --> T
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
   - 审计发现 EATD-Corpus 原始目录中，`inputs/train/*_out.wav` 有 **0/249** 条经过静音裁剪，而 `inputs/val/*_out.wav` 有 **236/249** 条经过 VAD 裁剪（含 0.0 秒空文件 `v_79/positive_out.wav`）。
   - 修复：在 [src/data_loader.py](src/data_loader.py) 中统一读取原始 `{prompt}.wav`，并在 [src/audio_features.py](src/audio_features.py) 中使用一致的能量 VAD 提取停顿占比，消除通道偏移。

2. **严格零泄露的嵌套交叉验证 + 折内 Winsorization 抗离群值**
   - 外层采用 **5 折 × 3 次重复分层 CV**，内层采用 **4 折分层 CV**。所有特征截断（`QuantileClipper(2%, 98%)`）、标准化、降维（`PCA` / `SelectKBest(f_regression)` / `PLS`）、SDS 风险融合权重及 Youden-J 筛查阈值均严格在折内完成，留出集（79 人）全程冻结隔离。
   - **离群值修复收益**：引入折内 Winsorization 后，留出集 SDS 回归中由极短音频触发的 `SDS=95` 极端外推离群点完全消除，5 套模型的留出集 SDS MAE 全部下降（`pytorch_gated_fusion` MAE 降至 `7.37`，留出集 ROC-AUC 从 `0.5147` 升至 `0.5735`；`text_only` 留出集 ROC-AUC 升至 `0.6297`、阳性召回达 `8/11`）。

3. **特征表征迭代（BGE 检索向量 → Erlangshen 情感表征）**
   - 第一轮在仅限训练集分析中定位到通用话题检索模型 `BGE-small-zh` + 无监督 PCA 易受访谈话题与说话人性别干扰（文本 CV AUC 仅 `0.3980`）。
   - 第二轮升级为 `IDEA-CCNL/Erlangshen-Roberta-110M-Sentiment` 分句极性与情感隐层表征 + 临床行为不对称特征（抑郁组积极题平均 42.8 字、消极题 83.2 字，正常组为 63.3 vs 69.8）+ 有监督折内降维，五种架构嵌套 CV ROC-AUC 全面跃升。

4. **本地 GPU 语音自动转写（Whisper ASR）+ 缺失模态独立路由 + 校准灰区**
   - 集成 [src/asr.py](src/asr.py)（优先 `faster-whisper` CUDA / 自动回退 PyTorch CUDA Whisper 或 CPU int8），用户对着麦克风说 3 句话即可自动转写简体中文并触发完整多模态推理。
   - [src/predictor.py](src/predictor.py) 为 `multimodal` / `text_only` / `audio_only` 提供独立路由彻底消除旧版补零 Bug，并引入阈值周围 `±8%` **校准灰区**与 SDS `±MAE` 误差带，减少自由文本擦边误报。

---

## 三、消融实验结果（Winsorization 最终版，严格无泄露）

数据集：训练集 `inputs/train` 83 人（19 阳性，22.9%），留出验证集 `inputs/val` 79 人（11 阳性，13.9%）。

| 模型方案 | 嵌套 CV ROC-AUC | 嵌套 CV Macro-F1 | 留出 Val ROC-AUC | 留出 Val PR-AUC | 留出 Val Macro-F1 | 留出阳性 Recall | 留出 SDS MAE |
|---|---:|---:|---:|---:|---:|---:|---:|
| 仅音频 (`audio_only`) | 0.6324 | 0.4904 | 0.4465 | 0.1584 | 0.4383 | 3/11 (27.3%) | 7.48 |
| 仅文本 (`text_only`) | 0.6266 | 0.3954 | **0.6297** | **0.2116** | 0.5026 | **8/11 (72.7%)** | 7.63 |
| 早期融合 (`early_fusion`) | 0.6612 | 0.4849 | 0.5321 | 0.1893 | **0.5149** | 5/11 (45.5%) | 8.41 |
| 晚期融合 (`late_fusion`) | 0.6390 | 0.5221 | 0.5107 | 0.1596 | 0.5087 | 2/11 (18.2%) | 7.43 |
| PyTorch 门控融合 (CUDA) ★ | **0.6694** | **0.5340** | 0.5735 | 0.1950 | 0.4728 | 5/11 (45.5%) | **7.37** |

> ★ 默认生产多模态模型严格按训练集外层嵌套 CV 综合分自动选为 `pytorch_gated_fusion`，全程未根据留出集调参或换模型。

![Modality & Architecture Ablation](artifacts/reports/ablation_comparison.png)
![Validation Diagnostics](artifacts/reports/val_diagnostics.png)

---

## 四、目录结构

```text
Depression-main/
├── app.py                        # Flask 后端（多模态评估 / 本地 GPU ASR 转写 / 验证集演示 / 图表）
├── templates/index.html          # 前端看板（麦克风 WAV 录音 + 自动转写 + 灰区风险条 + 消融报告）
├── src/
│   ├── config.py                 # 全局路径、模型版本、SDS 阈值与 OpenMP 兼容配置
│   ├── data_loader.py            # EATD 被试级数据加载（统一原始 .wav 规避 VAD 偏移）
│   ├── asr.py                    # 本地 GPU Whisper ASR 服务（faster-whisper / PyTorch Whisper）
│   ├── audio_features.py         # openSMILE eGeMAPS v02 + 一致能量 VAD + 被试内对比特征
│   ├── text_features.py          # Erlangshen-RoBERTa 中文情感编码器 (CUDA) + 心理语言学特征
│   ├── feature_pipeline.py       # 特征提取与磁盘缓存
│   ├── pytorch_fusion.py         # QuantileClipper (Winsorization) + PyTorch 门控注意力多任务网络
│   ├── train.py                  # 严格嵌套 CV 训练、消融、阈值校准与诊断图表导出
│   └── predictor.py              # 三模式独立路由推理 + 4 档校准灰区 + ±MAE 不确定性输出
├── tests/
│   ├── test_features_and_models.py # 特征工程、Winsorization、风险校准与三模式单元测试
│   └── test_api.py               # Flask 接口与本地 GPU ASR 端到端集成测试
├── artifacts/reports/            # 迭代评估 JSON 与诊断图表（PNG）
├── Dockerfile                    # GPU 容器镜像构建文件
├── docker-compose.yml            # 一键容器编排（NVIDIA GPU + 模型/缓存挂载）
├── start.ps1                     # Windows 一键启动脚本（自动复用 conda pytorch 环境）
└── requirements.txt
```

---

## 五、快速启动与测试

### 1. Windows 本地一键启动（复用 conda `pytorch` 环境 + RTX 5060）

```powershell
.\start.ps1
# 或手动运行：
D:\Anaconda\envs\pytorch\python.exe app.py
# 浏览器访问 http://localhost:5000
```

### 2. 重新训练与生成消融报告

```powershell
D:\Anaconda\envs\pytorch\python.exe -m src.train
```

### 3. 运行 `pytest` 自动化测试套件

```powershell
D:\Anaconda\envs\pytorch\python.exe -m pytest -v
```

### 4. Docker GPU 一键部署

```bash
docker compose up --build
```

### 5. 核心 API

- `GET /api/health` — 服务、GPU 与 ASR 状态检查
- `GET /api/model_info` — 模型配置、阈值与完整消融指标
- `POST /api/transcribe` — 上传/录制音频并由本地 GPU Whisper 转写为简体中文
- `POST /api/assess` — 多模态/单模态评估（音频未附文本且 `auto_asr=true` 时自动转写并升级为多模态融合）
- `GET /api/demo_samples` & `POST /api/assess_demo/<subject_id>` — 留出验证集一键实测与真实 SDS 对比

---

## 六、项目局限性与能力边界

1. **尚未达到临床或线上筛查标准**：在 79 人留出集（11 名阳性）上，`text_only` 的 ROC-AUC 为 `0.6297`（召回 `8/11`，误报 `31/68`，精确率 `20.5%`）；默认多模态 `pytorch_gated_fusion` 的留出集 ROC-AUC 为 `0.5735`（召回 `5/11`，误报 `27/68`，精确率 `15.6%`）。高假阳性与漏检率意味着当前模型仅适合科研复现与工程演示，**不可用于真实心理健康筛查或医疗辅助决策**。
2. **小样本与队列先验漂移瓶颈**：训练集仅 83 名被试（阳性 19 人，22.9%），留出集 79 人中阳性仅 11 人（13.9%）。极小阳性样本量导致单样本预测翻转即引起 9.1% 召回波动，且两个子集间存在明显的先验与采集条件差异。
3. **音频单模态跨队列域偏移显著**：`audio_only` 在嵌套 CV 上 ROC-AUC 为 `0.6324`，在留出集上跌至 `0.4465`，说明基于传统声学统计量（openSMILE eGeMAPS）在小样本上容易记忆设备/说话人通道特征，从而部分拖累了多模态融合在留出集上的表现。
4. **连续 SDS 回归向均值收缩**：虽然折内 Winsorization 彻底消除了 `SDS=95` 极端外推离群点并将留出集 MAE 压至 `7.37`（接近训练集中位数基线 `7.18`），但留出集 Pearson 相关系数仅 `0.098`，预测值集中在 `40~50` 均值附近，对高分重度样本（SDS ≥ 70）区分幅度偏弱。
5. **非医疗与隐私边界**：真实场景下的心理访谈语音属于高敏感生物特征与健康数据，上线前还需完整的临床循证、人工危机干预兜底、端到端加密与合规审查。

---

## 七、未来可扩展方向（Roadmap）

### 1. 数据层（提升效果的最高优先级）
- **多中心语料扩充与跨库验证**：申请并接入更大规模的中文抑郁多模态语料（如 **CMDC**）或联合多源中文心理健康数据集，开展跨数据集（Cross-Corpus）泛化评测，突破 83 人单中心样本天花板。
- **跨设备声学增强**：在训练折内引入麦克风频响模拟、背景加噪与音量归一化，缩小不同录音设备带来的声学域偏移。

### 2. 算法与表征层
- **抗通道漂移的自监督语音编码器**：用中文语音自监督预训练表征（如 `TencentGameMate/chinese-hubert-base`、`Emotion2Vec`）替代或融合手工 eGeMAPS 统计特征，并做说话人无关归一化（CMVN / 对抗去说话人表征）。
- **排序/序数回归目标与概率校准**：针对 SDS 回归向均值收缩的问题，在 PyTorch 多任务网络中引入 Pairwise Ranking / Concordance Correlation Coefficient (CCC) 损失；在更大验证队列上结合 Platt Scaling / Temperature Scaling 提升概率校准精度。
- **细粒度多轮对话与视觉模态扩展**：在支持视频访谈的数据集上接入面部动作单元（AU）/ 眼神与头部姿态特征，升级为「语音 + 文本 + 视觉」三模态门控注意力融合。

### 3. 系统与产品层
- **量表 + 多模态混合评估范式**：将标准化心理自评量表（PHQ-9 / SDS 结构化问答）与多模态语音/文本辅助信号结合，并支持同一用户的多次周期性趋势追踪，而非单次短访谈一锤定音。
- **推理服务工程化**：补充模型版本管理与监控日志（推理耗时、ASR 置信度、输入质量拒识）、引入 `gunicorn` / `uvicorn` 生产 WSGI/ASGI 服务以及 GitHub Actions CI 自动执行 `pytest`。
