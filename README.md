# CS5489 — AI 编辑区域定位（图像分割）

> 任务：为每张照片输出**原图尺寸**的二值掩码，`1` 表示 AI 编辑像素，`0` 表示未编辑。

## Group 32 · V10 交付与评估

Canvas 交付目录为 [sub_canvas](sub_canvas/)。请将三个文件保存在同一目录。仅评估新图片时，运行测试 notebook 即可，无需训练数据、历史缓存或仓库源码。

| 文件 | 用途 |
|---|---|
| [test.ipynb](sub_canvas/test.ipynb) | 按课程模板加载模型，对无标签图片推理并导出 CSV |
| [model.pth](sub_canvas/model.pth) | 约 15 MiB，包含推理所需的 16 个网络模块的权重 |
| [project_report.ipynb](sub_canvas/project_report.ipynb) | 英文报告、已执行的实验分析、参数对照、误差图和完整训练代码 |

### 在新图片上运行

使用 Python 3.10 或更新版本、Jupyter、PyTorch 2.6、NumPy、pandas 和支持 WebP 的 Pillow。报告另需 Matplotlib。推荐使用 CUDA。测试 notebook 可回退到 CPU 单精度推理，阈值附近的像素可能略有差异。

1. 在 `sub_canvas` 目录启动 Jupyter，打开 `test.ipynb`。
2. 在第一个代码单元设置 `test_dir`、`model_path` 和 `output_csv`，默认分别为 `test_images/`、`model.pth` 和 `submission.csv`。将原图直接放入输入目录，保留文件名前导零，避免缩放或重新压缩。
3. 运行全部单元。程序检查掩码尺寸及二值性，输出 `ID,Predicted` 两列。ID 取文件名去掉扩展名后的部分。RLE 按列展开，从 1 开始记录每段的起点和长度。

### 复现实验

打开 `project_report.ipynb`，在第一个代码单元选择运行方式。默认使用内嵌实验记录重算统计量并加载交付权重。报告已保存图表和案例输出。

| 目标 | 设置 |
|---|---|
| 复核三个困难样本 | 将 `ARCHIVE` 指向原始 `AIGC Detection Dataset 2026.zip` |
| 用交付权重重新评估 750 张验证图 | 设置 `ARCHIVE` 和 `FULL_VALIDATION=True`，保持 `RETRAIN=False` |
| 从头训练 | 设置 `ARCHIVE`、`RETRAIN=True`，并将 `WORK` 指向尚不存在的目录。新权重保存到 `WORK/model.pth` |

训练需要 CUDA 和数十 GB 临时空间。固定种子控制采样，GPU 数值差异仍可能影响重训结果。

### 方法与本地结果

V10 从 JPEG 解码器无法生成的颜色提取编辑证据，对证据稀疏的区域做补全。纠错网络结合五折折外纹理预测和色度插值残差，在轮廓附近判断每个像素应保留、删除还是补回。它只修改三像素范围内符合条件的像素。若整张图没有任何解码证据，模型会返回空掩码。

训练集有 3,750 张图。开发验证集的前 250 张用于选择阈值，锁定为 112/255 后，用其余 500 张复核。评分为逐图计算后取平均的 `0.7 × IoU + 0.3 × Recall`。

| 本地验证范围 | V9 | V10 | 提升 / 退步张数 |
|---|---:|---:|---:|
| 规则锁定后复核（500 张） | 0.991251 | **0.992222** | 458 / 42 |
| 全部验证图（750 张） | 0.991338 | **0.992265** | 682 / 68 |
| 编辑面积小于 1%（131 张） | 0.981814 | **0.983537** | 111 / 20 |

这些是本地验证分数。早期版本曾使用同一验证集，另留的 500 张带标签测试图未用于本轮选型。小目标整体改善，但样本 `000384` 的误报从 866 增至 944 个像素。详见 [V10 实验记录](docs/V10.md)。

---

## 早期基线与团队开发记录

以下内容保留固定数据划分、ResNet-34 U-Net 基线、FUSED 零样本实验和团队交接说明。早期方案见[双模型计划与项目进度](docs/DUAL_MODEL_PLAN.md)。

分工与里程碑见团队计划《CS5489_TEAM_PLAN.pdf》。

成员 B 的复现步骤、基线模型和推理接口见[基线训练与交接](docs/B_BASELINE_HANDOFF.md)。

FUSED 实验的权重、运行方法和评分见[实验记录](docs/FUSED_EXPERIMENT.md)。

---

## 一、目录结构

```
CS5489/
├── README.md                     # 使用指南（本文件）
├── sub_canvas/                   # V10 报告、测试 notebook 和推理权重
├── src/
│   └── data_processing.py        # 成员 A 的数据处理完整代码（Step 1–5）
├── data_split/
│   ├── train_split.csv           # 训练集清单（3750 张）
│   ├── val_split.csv             # 调参集清单（750 张）
│   ├── test_split.csv            # 独立验证集清单（500 张）
│   └── sample_check.png          # 20 张人工复核抽查图（原图 + 掩码叠加）
└── docs/
    └── A_DATA_HANDOFF.md         # 成员 A 的提交说明 / 交接说明
```

---

## 二、数据划分清单（成员 B / C / D 使用）

### 2.1 文件与列

三个 `*_split.csv` 结构完全一致，列如下：

| 列 | 类型 | 说明 |
|---|---|---|
| `ID` | 字符串 | 图像 ID，带前导零（如 `000001`） |
| `split` | 字符串 | `train` / `val` / `test` |
| `group` | 字符串 | 防泄漏分组。本数据集每个 ID 自成一组，因此 `group == ID` |
| `height` | 整数 | 原图高度（像素） |
| `width` | 整数 | 原图宽度（像素） |
| `area_ratio` | 浮点 | 编辑面积占比 = 编辑像素数 / (height×width) |
| `is_nonsquare` | 0/1 | 1 表示非正方形（height≠width） |

> 划分是**确定性**的（`SEED=42`），重跑结果一致；三份集合互不重叠、且按编辑面积占比分层，分布一致。

### 2.2 读取方式（务必保留 ID 前导零）

```python
import pandas as pd

train = pd.read_csv("data_split/train_split.csv", dtype={"ID": str})
val   = pd.read_csv("data_split/val_split.csv",   dtype={"ID": str})
test  = pd.read_csv("data_split/test_split.csv",  dtype={"ID": str})

print(len(train), len(val), len(test))   # 3750 750 500
```

⚠️ **必须 `dtype={"ID": str}`**，否则 `000001` 会被读成整数 `1` 而丢失前导零。读原始 `train.csv` 时同理。

### 2.3 拿到“对齐的 RGB + 掩码”

```python
import re
import numpy as np
import pandas as pd
from PIL import Image

# 1) 读划分清单 + 原始标注，按 ID 合并
split = pd.read_csv("data_split/train_split.csv", dtype={"ID": str})
ann   = pd.read_csv(r"D:\AIGC Detection Dataset 2026\AIGC Detection Dataset 2026\train.csv",
                    dtype={"ID": str}, keep_default_na=False)
df = split.merge(ann[["ID", "annotation", "height", "width"]], on="ID", how="left")

# 2) RLE 解码（列优先 + 1-based）
def decode_rle(rle_str, height, width):
    total = height * width
    mask = np.zeros(total, dtype=np.uint8)
    s = "" if rle_str is None else str(rle_str).strip()
    if s == "" or s.lower() in ("nan", "none", "null", "na"):
        return mask.reshape((height, width), order="F")
    nums = [int(t) for t in re.split(r"[\s,;]+", s) if t != ""]
    for start, length in zip(nums[0::2], nums[1::2]):
        mask[start - 1 : start - 1 + length] = 1
    return mask.reshape((height, width), order="F")

# 3) 读取某一张图 + 掩码
row  = df.iloc[0]
img  = np.array(Image.open(rf"D:\AIGC Detection Dataset 2026\AIGC Detection Dataset 2026\train\images\{row['ID']}.webp").convert("RGB"))
mask = decode_rle(row["annotation"], int(row["height"]), int(row["width"]))
assert mask.shape == (row["height"], row["width"])
```

### 2.4 RLE 约定（务必保持一致）

- 按**列优先**（Column-major，numpy `order="F"`）扫描。
- **1-based** 索引。
- 相邻两个数组成一对 `(start, length)`：从第 `start` 个像素开始，连续 `length` 个 `1`。
- 例：`3 4 10 2` = 从第 3 个像素起连续 4 个 1；从第 10 个像素起连续 2 个 1。
- 空掩码 = 空字符串（本数据集目前没有空掩码，见 §三）。

完整实现见 `src/data_processing.py` 的 `decode_rle` / `mask_to_rle`（含边界检查与往返验证）。

---

## 三、关键数据事实（成员 A 统计）

| 项 | 值 |
|---|---|
| 训练图总数 | 5,000（ID `000001`–`005000`，`.webp`） |
| ID 重复 / 缺图 | 0 / 0 |
| 空掩码图 | **0 张**（全部 5,000 张都有编辑区域） |
| 非正方形图 | 4,338 张（**86.76%**） |
| 面积占比 min / max | 0.00015（ID `001877`）/ 1.00000（ID `000486`） |
| 面积占比 mean / median | 0.1164 / 0.0480 |
| 面积占比 q90 / q99 | 0.3152 / 0.8507 |

要点：**没有空掩码**、**非正方形占绝大多数**、**面积占比强右偏**（少数图几乎整幅被编辑）。因此训练/推理不要默认把所有图 resize 成正方形，需按 §2.3 用原图尺寸、并做好缩放回填还原。

---

## 四、复现数据处理（可选）

成员 A 的完整流程（读取校验 → 解码 → 编码往返 → 分层划分 → 抽查图）在 `src/data_processing.py`，直接运行即可复现上面三份清单与抽查图。

```bash
python src/data_processing.py
```

运行前修改文件顶部 CONFIG 中的三个路径（数据集与图片**未入库**，见 §六）：

```python
CSV_PATH    = Path(r"D:\AIGC Detection Dataset 2026\AIGC Detection Dataset 2026\train.csv")
IMAGES_DIR  = Path(r"D:\AIGC Detection Dataset 2026\AIGC Detection Dataset 2026\train\images")
OUTPUT_DIR  = Path(r"E:\deepseek\output")
```

自检结果：RLE 往返 163 个用例 100% 还原（含全 0 / 全 1 / 跨列 / 非正方形）；全量 5,000 条 RLE 边界检查 0 错误。

---

## 五、交接与验收清单（A → B / C / D）

接收方请确认以下各项（对应团队计划“交接清单”）：

- [ ] 划分版本、`ID`、原图尺寸、掩码坐标三者一致（`split` 清单按 `ID` join `train.csv` 后，`height`/`width` 与 RLE 解码结果一致）。
- [ ] 三份集合无重叠、数量为 3750 / 750 / 500。
- [ ] 用固定清单能取出一批**对齐的 RGB 与掩码**（见 §2.3 示例）。

成员 D 额外核对：组间无重叠（已用脚本断言通过）。

---

## 六、本地数据路径说明

数据集与图片体积较大、且为本地课程数据，**不纳入 git**。本地路径：

```
D:\AIGC Detection Dataset 2026\AIGC Detection Dataset 2026\
├── train.csv
├── test.csv                 # 500 张公开测试（无标注，供 E 推理）
├── sample_submission.csv
├── train\images\            # 5000 张 .webp
└── test\images\             # 500 张 .webp
```

公开测试图（`test.csv` 的 500 张）与助教保管的最终评估图，分别走对应的评估渠道，不参与本次训练/调参/独立验证划分。
