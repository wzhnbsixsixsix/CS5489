# 成员 D 评估、诊断与交接说明

- 提交人：成员 D
- 更新日期：2026-12-12（阶段 1：统一评分与基线深度诊断完成；阶段 2：待接入 C 的新模型权重/概率图）
- 对应职责：**统一原尺寸评分、小编辑区域诊断、阈值校准、模型选择与独立验证**（见[双模型计划与项目进度](DUAL_MODEL_PLAN.md)）

---

## 1. 官方规则、合规与最终交付核对

### 1.1 官方评分口径（已与 Kaggle Evaluation 页及课程模板 100% 对齐）

- **综合公式**：`Score = 0.7 × mIoU + 0.3 × mRecall`，以 `1` 表示 AI 编辑像素、`0` 表示未编辑像素。
- **逐图原尺寸计算**：每张图片必须在**原始分辨率**下独立计算 `IoU = TP / (TP + FP + FN)` 与 `Recall = TP / (TP + FN)`，再对全部样本取算术平均。
- **空掩码边界规则**：
  - 真实掩码与预测掩码**双空**（`TP + FP + FN = 0`）：`IoU = 1.0`、`Recall = 1.0`。
  - **仅一边为空**（仅预测为空或仅真实为空）：`IoU = 0.0`、`Recall = 0.0`。
- **提交文件与 RLE 规范**：
  - 提交 CSV 表头严格为 `ID,Predicted`，`ID` 保留前导零（如 `000001`）。
  - RLE 按**列优先**（column-major，`order="F"`）展平、**1-based** 索引，成对输出 `(start, length)`；空掩码用空字符串表示；解码后的二维掩码形状必须严格等于对应测试图像 `(height, width)`。

### 1.2 合规与外部权重核对

- **竞赛合规**：Kaggle 规则页采用默认 Foundational Rules，无竞赛专属禁止外部预训练权重的条款；全队须严格遵守第 4.b 条（严禁人工标注或人为干预验证集/测试集）与代码保密要求。本仓库所有调参、诊断与阈值选择仅允许使用 `data_split/val_split.csv`（750 张），严禁提前触碰 `data_split/test_split.csv`（500 张）。
- **候选外部权重来源与版本记录**：
  - **SegFormer-B2**：`nvidia/segformer-b2-finetuned-ade-512-512`（Hugging Face 官方 ADE20K 语义分割预训练检查点）。
  - **FUSED**：上游代码固定于 commit `e8580ebad33decf0787a96133af4fafee640e024`（`AntonNuzhdin/FUSED`）；取证检查点 `fused_opensdi.pth`（SHA-256：`7e527d49080a773641cf96915b4b3fa12d571c5b87f35c527f13ab82f148364c`）与冻结语义骨干 `convnext_xxlarge.clip_laion2b_soup`（SHA-256：`1ddf6dbc7f0753fc4dfec5db5fa474acfd1ac6f67f466d6a976780c30b3a1b23`），详见[FUSED 实验记录](FUSED_EXPERIMENT.md)。
  - **课程口径提醒**：最终选型若包含外部专用取证权重（如 `fused_opensdi.pth`），需经助教/课程口径确认后方可锁定提交。

### 1.3 硬件与最终交付约束提醒（供 C、E 对齐）

- **显存预算**：课程实验室参考硬件为 **NVIDIA RTX A1000 8GB**。最终锁定方案（单模型或双模型融合）必须确保在 **8GB 显存** 下能够顺畅完成 `test.ipynb` 全量推理，不发生 OOM。
- **Canvas 最终提交清单**：最终需打包提交**单一 ZIP 文件**，包含以下内容：
  1. 可复现的**项目报告笔记本（`.ipynb`）**，包含训练/验证代码、运行输出、观察与分析；
  2. 可独立运行的 **`test.ipynb`**（遵循课程 `TestTemplate_2026` 接口，仅改路径即可在无标签测试集上生成 `submission.csv`）；
  3. 最终锁定的 **`model.pth`** 检查点及所需的本地模型结构代码；
  4. 简短的 **Python 环境说明 `.txt`**。

---

## 2. 交付物清单与防泄漏锁设计

### 2.1 交付物清单

| 类别 | 文件 | 说明 |
|---|---|---|
| 评分与校验核心库 | [member_d_metrics.py](../src/member_d_metrics.py) | 列优先 1-based RLE 编解码、原图尺寸指标、边界单元测试、`data_split/` 一致性与归档校验、分桶聚合 |
| 统一评估与融合 CLI | [member_d_eval.py](../src/member_d_eval.py) | 提供 `verify`、`eval-baseline`、`eval-probs`、`compare-fuse` 四个子命令及防泄漏锁 |
| 划分与单元测试报告 | [unit_tests_report.json](../artifacts/member_d/unit_tests_report.json) | 划分数量、重叠、前导零、原图宽高对齐及 8 项评分/RLE 单元测试结果 |
| 基线调参汇总指标 | [baseline_val_summary.json](../artifacts/member_d/baseline_val_summary.json) | `t=0.50` / `t=0.05` / 最佳综合分 / mIoU 峰值工作点、全前景基准、`<1%` 小区域与面积分桶指标 |
| 基线阈值扫描表 | [baseline_val_thresholds.csv](../artifacts/member_d/baseline_val_thresholds.csv) | 21 个阈值（`0.005`–`0.80`）的完整指标与小区域指标表 |
| 基线逐图明细表 | [baseline_val_per_image.csv](../artifacts/member_d/baseline_val_per_image.csv) | `t=0.50` 下 750 张验证图的 `ID`、宽高、真实/预测面积占比、IoU、Recall、Score、`FP` 面积比与 `BG-FPR` |
| 基线阈值扫描曲线 | [baseline_val_threshold_curve.png](../artifacts/member_d/baseline_val_threshold_curve.png) | 可直接用于报告的阈值扫描曲线图（标出全前景基准、最佳综合分与峰值 mIoU） |
| 失败案例元数据与对比图 | [baseline_val_failure_cases.json](../artifacts/member_d/baseline_val_failure_cases.json) | Top-4 小编辑区域漏检与 Top-4 大面积背景误报的定量记录及两张 3 列对比图 |

### 2.2 `test_split.csv` 防泄漏锁设计

为防止调参或诊断过程中误用 500 张独立验证集，`member_d_eval.py` 中的 `load_and_guard_split` 强制执行双开关校验：
- 只要传入的 `--split` 文件名包含 `test`，或 CSV 的 `split` 列包含 `test`，默认直接抛出 `PermissionError` 并终止运行（已实测拦截，退出码 `1`）。
- 仅在阶段 2 锁定最终模型与阈值后，同时显式传入 `--allow-test-split` 与 `--confirm-locked-solution` 方可解锁执行一次独立验证。

---

## 3. 划分核查与评分 / RLE 单元测试结果

通过 `verify` 子命令对 `data_split/` 与课程原始压缩包 `AIGC Detection Dataset 2026.zip` 进行全量核对，结果全部通过（详见 [unit_tests_report.json](../artifacts/member_d/unit_tests_report.json)）：

### 3.1 固定划分完整性核查

| 划分集合 | 样本数 | ID 范围（6 位前导零） | 独立 `group` 数 | 编辑面积 `<1%` 样本数 | 平均编辑面积占比 | 与原图宽高差异数 |
|---|---:|---|---:|---:|---:|---:|
| `train_split.csv` | 3,750 | `000001`–`005000` | 3,750 | 622 | 0.1169 | 0 |
| `val_split.csv` | 750 | `000006`–`004995` | 750 | 131 | 0.1147 | 0 |
| `test_split.csv` | 500 | `000002`–`004984` | 500 | 84 | 0.1150 | 0 |

- **组间防泄漏**：`train vs val`、`train vs test`、`val vs test` 两两之间的 **ID 重叠数 = 0**、**`group` 重叠数 = 0**。
- **原图与 ID 格式**：三个集合合计 `5,000` 张独立图片，所有 `ID` 严格匹配 6 位前导零格式，与 ZIP 内 `train.csv`（5,000 行）宽高逐一核对 **0 差异**。

### 3.2 评分边界用例与 RLE 单元测试

| 测试用例 | 期望 `(IoU, Recall, Score)` / 校验内容 | 实测结果 | 状态 |
|---|---|---|---|
| `perfect_overlap`（完全重合） | `(1.0, 1.0, 1.0)` | `(1.0, 1.0, 1.0)` | PASS |
| `completely_disjoint`（非空完全错开） | `(0.0, 0.0, 0.0)` | `(0.0, 0.0, 0.0)` | PASS |
| `both_empty`（双空） | `(1.0, 1.0, 1.0)` | `(1.0, 1.0, 1.0)` | PASS |
| `only_pred_empty`（仅预测为空） | `(0.0, 0.0, 0.0)` | `(0.0, 0.0, 0.0)` | PASS |
| `only_gt_empty`（仅真值为空） | `(0.0, 0.0, 0.0)` | `(0.0, 0.0, 0.0)` | PASS |
| `template_example`（课程模板校验） | `[[0,0,1,1,1],[0,0,0,0,1]] -> "5 1 7 1 9 2"` 且解码一致 | 完全一致 | PASS |
| `empty_mask_rle`（空掩码 RLE） | 空掩码编码 `""` 且解码全 0 | 完全一致 | PASS |
| `nonsquare_roundtrip`（非正方形往返） | `2×3` 非对称掩码编码再解码还原 | 完全一致 | PASS |

---

## 4. 基线模型深度诊断（750 张 `val_split.csv`）

在 RTX 5060 CUDA 上使用 `artifacts/baseline/model.pth`（ResNet-34 U-Net 第 5 轮，输入长边 384 双线性缩放到原图尺寸）对 750 张 `val_split.csv` 进行 21 档阈值扫描，结果与[成员 B 交接记录](B_BASELINE_HANDOFF.md)一致。

### 4.1 关键工作点与全前景基准（0.3803）对比

在 750 张调参集上，**真实编辑面积均值 = 11.47%**（`0.114706`）。若将每张图整图全部预测为前景 `1`（All-Foreground Reference），则每张图 `IoU = gt_area_ratio`、`Recall = 1.0`，得到全前景参考分 **`0.3803`**（`0.7 × 0.114706 + 0.3 × 1.0 = 0.380295`）。

| 评估工作点 | 总 mIoU | 总 mRecall | 综合分 | vs 全前景 (`0.3803`) | 平均预测覆盖率 | 平均 FP 面积比 | 背景误报率 (`BG-FPR`) | 高误报图数 (`FP>10%`) | `<1%` 小区域 (131 张) mIoU / mRecall / 零召回 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 全前景参考（全图置 1） | 0.1147 | 1.0000 | **0.3803** | `0.0000` | 100.00% | 88.53% | 99.87%* | — | 0.0054 / 1.0000 / 0 |
| 综合分最高 `t = 0.01` | 0.1149 | 0.9999 | **0.3804** | `+0.0001` | 99.65% | 88.18% | 99.49% | 744 (99.20%) | 0.0054 / 1.0000 / 0 |
| 首次提交 `t = 0.05` | 0.1462 | 0.8976 | **0.3716** | `-0.0087` | 63.51% | 53.41% | 59.91% | 742 (98.93%) | 0.0080 / 0.8563 / 10 |
| mIoU 峰值 `t = 0.30` | **0.1938** | 0.5014 | **0.2861** | `-0.0942` | 17.76% | 12.58% | 14.04% | 425 (56.67%) | 0.0260 / 0.4948 / 45 |
| 默认阈值 `t = 0.50` | 0.1801 | 0.3004 | **0.2162** | `-0.1641` | 7.77% | 4.70% | 5.33% | 105 (14.00%) | **0.0693** / 0.2714 / **72** |

> *注：全前景参考中 `val_split.csv` 包含 1 张 `area_ratio = 1.0` 的整幅编辑图（无背景负像素，代码记 `bg_fpr = 0.0`），故 750 张平均为 `749/750 = 99.87%`。

**核心诊断结论**：
1. **低阈值“高分陷阱”**：`t = 0.01`（0.3804）和 `t = 0.05`（0.3716）在综合分上接近或微弱超过全前景基准（0.3803），但代价是平均预测覆盖率高达 **99.65%** 与 **63.51%**、背景误报率高达 **99.49%** 与 **59.91%**。这是利用 `0.3 × mRecall` 权重通过扩大前景预测面积换来的召回增益，而非真实定位精度提升。
2. **定位能力上限偏低**：基线模型最高 `mIoU` 出现在 `t = 0.30`，仅 **0.1938**；默认阈值 `t = 0.50` 时 `mIoU` 降至 **0.1801**，且 750 张中仍有 **105 张（14.00%）** 的假阳性面积超过整图 `10%`。

![基线阈值扫描曲线](../artifacts/member_d/baseline_val_threshold_curve.png)

### 4.2 按真实编辑面积分桶诊断（`t = 0.50`）

| 真实面积分桶 | 样本数 | mIoU | mRecall | 综合分 | 平均预测覆盖率 | 平均 FP 面积比 | 平均 BG-FPR |
|---|---:|---:|---:|---:|---:|---:|---:|
| `< 1%` | 131 | 0.0693 | 0.2714 | 0.1299 | 4.78% | 4.63% | 4.66% |
| `1% – 5%` | 253 | 0.1723 | 0.3404 | 0.2227 | 5.81% | 4.89% | 5.03% |
| `5% – 20%` | 231 | 0.2275 | 0.3051 | 0.2508 | 8.22% | 5.06% | 5.64% |
| `>= 20%` | 135 | 0.2210 | 0.2457 | 0.2284 | 13.61% | 3.76% | 6.03% |

- 在 **131 张 `< 1%` 小编辑区域子集**上（真实平均面积仅 `0.54%`）：
  - `t = 0.50` 时，有 **72 张（54.96%）完全漏检（Recall = 0）**，**97 张（74.05%）IoU < 0.05**；更严重的是，模型在此子集上的平均预测覆盖率达 **4.78%**（约为真实面积的 8.8 倍），说明模型经常“没看准小编辑点，反而在周围大片真实背景上产生高置信度误报”。
  - 随着阈值降低（`t = 0.05`），小区域 `mRecall` 虽升至 `0.8563`，但 `mIoU` 暴跌至 `0.0080`，完全被背景误报淹没。

### 4.3 代表性失败案例分析（`t = 0.50`）

#### （1）小编辑区域（`<1%`）漏检最严重的 4 张样本

| ID | 原图尺寸 (`W×H`) | 真实面积占比 | 预测面积占比 | IoU | Recall | FP 面积比 | 失败模式 |
|---|---:|---:|---:|---:|---:|---:|---|
| `004775` | `2048×1536` | 0.98% | 21.83% | 0.0000 | 0.0000 | 21.83% | 真实小目标漏检，反而高亮整块中心无关物体（蓝色方块） |
| `001580` | `2000×3008` | 0.96% | 5.01% | 0.0000 | 0.0000 | 5.01% | 漏检顶部小区域，误报人物躯干区域 |
| `002680` | `1600×1200` | 0.96% | 0.00% | 0.0000 | 0.0000 | 0.00% | 小目标概率全低于阈值，整图全黑漏检 |
| `003727` | `1200×820` | 0.96% | 4.49% | 0.0000 | 0.0000 | 4.49% | 漏检左侧边缘小编辑区，误报画面中部前景 |

![小编辑区域漏检案例](../artifacts/member_d/baseline_val_failure_small_region_misses.png)

#### （2）大面积背景误报最严重的 4 张样本（`GT < 50%`）

| ID | 原图尺寸 (`W×H`) | 真实面积占比 | 预测面积占比 | IoU | Recall | FP 面积比 | 背景误报率 (`BG-FPR`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `003297` | `1280×853` | 9.01% | 53.27% | 0.0163 | 0.1107 | **52.27%** | 57.45% |
| `002871` | `1200×1600` | 1.75% | 41.72% | 0.0358 | 0.8580 | **40.22%** | 40.93% |
| `001363` | `2276×2276` | 0.44% | 37.59% | 0.0017 | 0.1431 | **37.52%** | 37.69% |
| `002507` | `2592×1944` | 24.18% | 34.78% | 0.0144 | 0.0346 | **33.95%** | 44.77% |

![大面积背景误报案例](../artifacts/member_d/baseline_val_failure_background_fp.png)

> **对后续模型路线（FUSED / SegFormer-B2）的启示**：ResNet-34 基线在 `384px` 缩放 + 随机初始化下缺乏高分辨率取证纹理和强语义边界判别力。后续接入模型重点关注两个提升指标：（1）`t = 0.50` 或最佳工作点下的**真正定位 `mIoU` 必须显著高于 `0.1938`**，且综合分明显突破全前景线 **`0.3803`**；（2）**`<1%` 小区域子集的零召回张数（当前 72/131）与背景误报率（当前 5.33%–59.91%）显著下降**。

---

## 5. 阶段 2 预留：候选模型对比、双模型融合与独立验证（待 C 交接后填充）

> 队友完成 SegFormer-B2 或 FUSED 推理后，请按原图尺寸将 750 张 `val_split.csv` 概率图保存为 `<ID>.npy`（或 `.npz`，数值范围 `[0, 1]`），交由成员 D 通过 `member_d_eval.py` 统一跑表和寻优。

### 5.1 候选单模型对比（750 张 `val_split.csv`，统一原图尺寸）

| 模型路线 | 输入与推理方式 | 最佳阈值 / 默认 0.50 | 总 mIoU | 总 mRecall | 综合分 | vs 全前景 (`0.3803`) | 平均预测覆盖率 | `<1%` 小区域 mIoU / mRecall | 产物目录 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| ResNet-34 U-Net 基线（Epoch 5） | 384 等比缩放整图 | `t = 0.50` | 0.1801 | 0.3004 | 0.2162 | `-0.1641` | 7.77% | 0.0693 / 0.2714 | `artifacts/member_d/` |
| ResNet-34 U-Net 基线（Epoch 5） | 384 等比缩放整图 | `t = 0.30` (mIoU峰) | 0.1938 | 0.5014 | 0.2861 | `-0.0942` | 17.76% | 0.0260 / 0.4948 | `artifacts/member_d/` |
| FUSED 官方权重（零样本） | 待填 | 待填 | 待填 | 待填 | 待填 | 待填 | 待填 | 待填 | 待填 |
| FUSED 课程微调 | 待填 | 待填 | 待填 | 待填 | 待填 | 待填 | 待填 | 待填 | 待填 |
| SegFormer-B2 课程微调 | 待填 | 待填 | 待填 | 待填 | 待填 | 待填 | 待填 | 待填 | 待填 |

### 5.2 双模型概率融合寻优（`w * p_A + (1 - w) * p_B`，750 张 `val_split.csv`）

| 融合组合 | 权重配比 `(w_A, w_B)` | 最优阈值 | 总 mIoU | 总 mRecall | 综合分 | vs 最佳单模型增益 | `<1%` 小区域 mIoU / mRecall | 显存评估（是否 ≤ 8GB） |
|---|---|---:|---:|---:|---:|---:|---:|---|
| 等权融合 | `(0.50, 0.50)` | 待填 | 待填 | 待填 | 待填 | 待填 | 待填 | 待填 |
| 加权寻优最佳 | 待填 | 待填 | 待填 | 待填 | 待填 | 待填 | 待填 | 待填 |

### 5.3 最终锁定方案与 500 张 `test_split.csv` 独立验证（仅锁定后单次执行）

- **锁定模型与权重 SHA-256**：待锁定
- **锁定推理配置（输入尺寸 / 滑窗步长 / 融合权重 / 最终阈值）**：待锁定
- **课程合规确认（若含外部专用权重，助教/课程口头或书面确认）**：待确认
- **500 张 `test_split.csv` 单次独立验证成绩**：

| 验证集合 | 样本数 | 锁定阈值 | 总 mIoU | 总 mRecall | 综合分 | 全前景参考分 | `<1%` 小区域 mIoU / mRecall | 平均预测覆盖率 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `test_split.csv` | 500 | 待填 | 待填 | 待填 | 待填 | 待填 | 待填 | 待填 |

---

## 6. 复现与后续接入命令

```powershell
# 1) 划分校验与边界评分/RLE 单元测试
.\.venv\Scripts\python.exe src/member_d_eval.py verify `
  --split-dir data_split `
  --archive "D:\datasets\AIGC Detection Dataset 2026.zip" `
  --output artifacts/member_d

# 2) 重现 ResNet-34 基线在 750 张 val_split.csv 上的深度诊断
.\.venv\Scripts\python.exe src/member_d_eval.py eval-baseline `
  --archive "D:\datasets\AIGC Detection Dataset 2026.zip" `
  --split data_split/val_split.csv `
  --weights artifacts/baseline/model.pth `
  --output artifacts/member_d `
  --device auto

# 3) 接入队友新模型的 750 张原图概率图（<ID>.npy 或 <ID>.npz）
.\.venv\Scripts\python.exe src/member_d_eval.py eval-probs `
  --archive "D:\datasets\AIGC Detection Dataset 2026.zip" `
  --split data_split/val_split.csv `
  --probs-dir <模型val概率图目录> `
  --model-name "<模型名称>" `
  --prefix <输出前缀> `
  --output artifacts/member_d

# 4) 双模型对比与等权/加权融合寻优
.\.venv\Scripts\python.exe src/member_d_eval.py compare-fuse `
  --models fused=<FUSED概率图目录> segformer=<SegFormer概率图目录> `
  --archive "D:\datasets\AIGC Detection Dataset 2026.zip" `
  --split data_split/val_split.csv `
  --output artifacts/member_d/fusion

# 5) 锁定最终方案后，显式双开关解锁 500 张独立验证集（仅执行一次）
.\.venv\Scripts\python.exe src/member_d_eval.py eval-probs `
  --archive "D:\datasets\AIGC Detection Dataset 2026.zip" `
  --split data_split/test_split.csv `
  --allow-test-split --confirm-locked-solution `
  --probs-dir <锁定模型test概率图目录> `
  --model-name "Final-Locked-Model" `
  --prefix final_test `
  --output artifacts/member_d/final_test
```
