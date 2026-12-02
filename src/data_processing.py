# =====================================================================
#  任务 A：数据处理与划分（完整版）
#  Step 1 读取校验 + Step 2 RLE 解码 + Step 3 RLE 编码/往返验证
#  + Step 4 防泄漏分层划分 + Step 5 可视化抽查
# =====================================================================
#  用法：
#    1) 修改下方 CONFIG 中的 CSV_PATH / IMAGES_DIR / OUTPUT_DIR 为实际路径。
#    2) 直接运行整段脚本（或按 cell 逐个运行）。
#    3) 产物：OUTPUT_DIR 下的 train_split.csv / val_split.csv / test_split.csv
#             以及 sample_check.png。
# =====================================================================

import os
import re
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")          # 无显示器环境下也能保存图片
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.model_selection import train_test_split

# Windows 控制台默认 GBK 编码会导致中文打印乱码，这里统一强制 UTF-8 输出
if sys.stdout is not None and sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass


# 尝试配置中文字体（找不到则 Step 5 标题自动回退英文，避免出现方框乱码）
def _pick_chinese_font():
    import matplotlib.font_manager as fm
    available = {f.name for f in fm.fontManager.ttflist}
    for name in ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Noto Sans CJK JP",
                 "WenQuanYi Zen Hei", "PingFang SC", "Source Han Sans SC", "Arial Unicode MS"]:
        if name in available:
            plt.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
            plt.rcParams["axes.unicode_minus"] = False
            return name
    for key in ["YaHei", "SimHei", "Noto Sans CJK", "WenQuanYi", "PingFang", "Source Han"]:
        for name in available:
            if key.lower() in name.lower():
                plt.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
                plt.rcParams["axes.unicode_minus"] = False
                return name
    return None

CJK_FONT = _pick_chinese_font()


# ---------------------------------------------------------------------
# 0. 全局配置（请按实际路径修改）
# ---------------------------------------------------------------------
CSV_PATH    = Path(r"D:\AIGC Detection Dataset 2026\AIGC Detection Dataset 2026\train.csv")
IMAGES_DIR  = Path(r"D:\AIGC Detection Dataset 2026\AIGC Detection Dataset 2026\train\images")
OUTPUT_DIR  = Path(r"E:\deepseek\output")   # 划分结果与抽查图输出目录
IMAGE_EXTS  = [".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp"]

# ---- 划分相关配置 ----
N_TRAIN, N_VAL, N_TEST = 3750, 750, 500   # 训练 / 调参 / 独立验证
GROUP_COL = None          # 若 CSV 存在明确的“原图 ID”列，填列名，如 "source_id"
ID_GROUP_PATTERN = None   # 若 ID 形如 "原图ID_版本"（如 "0001_a"），填提取原图的正则，如 r"^(.*?)[_-].*$"
SAMPLE_N = 20             # Step 5 抽查张数
SEED = 42                 # 全局随机种子，保证划分可复现


# =====================================================================
# Step 1: 安全读取 CSV 与数据校验
# =====================================================================

def load_annotation_csv(csv_path: Path) -> pd.DataFrame:
    """
    安全读取标注 CSV。
    - ID 强制按字符串读取，防止前导零丢失（'00012' -> '00012' 而非 12）。
    - annotation 用 keep_default_na=False，让“空单元格”保持为 ''，
      从而统一处理“空字符串 / 缺失”两种情况。
    - height/width 转成 int，并对缺失/非法值给出警告。
    """
    if not csv_path.exists():
        raise FileNotFoundError(f"标注文件不存在：{csv_path}")

    df = pd.read_csv(csv_path, dtype={"ID": str}, keep_default_na=False)

    # ---- 1.1 ID：字符串化 + 去首尾空白 ----
    df["ID"] = df["ID"].astype(str).str.strip()
    df["ID"] = df["ID"].str.replace(r"^(\d+)\.0$", r"\1", regex=True)

    if (df["ID"] == "").any():
        print(f"[ERROR] 存在 {int((df['ID'] == '').sum())} 个空 ID，请检查原始 CSV。")

    # ---- 1.2 annotation：统一空值表示 ----
    def _normalize_annotation(v):
        s = "" if v is None else str(v).strip()
        return "" if s.lower() in ("nan", "none", "null", "na") else s

    df["annotation"] = df["annotation"].map(_normalize_annotation)

    # ---- 1.3 height / width：转 int 并校验 ----
    for col in ("height", "width"):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    bad_shape = df["height"].isna() | df["width"].isna()
    if bad_shape.any():
        print(f"[WARN] {int(bad_shape.sum())} 行的 height/width 缺失或非法，"
              f"示例 ID：{df.loc[bad_shape, 'ID'].head(5).tolist()}")
    df = df.dropna(subset=["height", "width"]).copy()
    df["height"] = df["height"].astype(int)
    df["width"]  = df["width"].astype(int)

    return df


def check_duplicate_ids(df: pd.DataFrame) -> int:
    """检查 ID 是否重复。返回重复行数。"""
    dup = df[df.duplicated(subset="ID", keep=False)]
    if len(dup):
        print(f"[ERROR] 发现重复 ID {len(dup)} 行，涉及的 ID："
              f"{dup['ID'].drop_duplicates().tolist()}")
    else:
        print("[OK] ID 无重复。")
    return len(dup)


def find_image_file(image_id: str, images_dir: Path, exts) -> Optional[Path]:
    """按 ID + 常见后缀查找图片文件，找不到返回 None。"""
    for ext in exts:
        p = Path(images_dir) / f"{image_id}{ext}"
        if p.exists():
            return p
    return None


def check_missing_images(df: pd.DataFrame, images_dir: Path, exts) -> None:
    """检查“缺图”以及目录里的“孤儿图片”。"""
    if not Path(images_dir).exists():
        print(f"[WARN] 图片目录不存在：{images_dir}，跳过缺图检查。")
        return

    missing = [iid for iid in df["ID"] if find_image_file(iid, images_dir, exts) is None]
    if missing:
        print(f"[ERROR] 缺图 {len(missing)} 张，示例：{missing[:5]}")
    else:
        print("[OK] 所有 ID 都能在图片目录找到对应文件。")

    csv_ids = set(df["ID"])
    on_disk = {p.stem for p in Path(images_dir).iterdir()
               if p.is_file() and p.suffix.lower() in exts}
    orphan = on_disk - csv_ids
    if orphan:
        print(f"[WARN] 图片目录中有 {len(orphan)} 张“孤儿图片”（不在 CSV 中），"
              f"示例：{sorted(orphan)[:5]}")


def _rle_area_ratio(rle_str, h: int, w: int) -> float:
    """由 RLE 直接计算编辑面积占比（= 所有 run 长度之和 / 总像素）。非法返回 np.nan。"""
    if rle_str is None:
        return 0.0
    s = str(rle_str).strip()
    if s == "" or s.lower() in ("nan", "none", "null", "na"):
        return 0.0
    try:
        tokens = s.split()
        if len(tokens) % 2 != 0:
            return np.nan
        return float(sum(map(int, tokens[1::2]))) / float(h * w)
    except (ValueError, TypeError):
        return np.nan


def add_area_features(df: pd.DataFrame) -> pd.DataFrame:
    """计算面积占比、非正方形标记、面积分位数桶（供划分分层与抽查使用）。"""
    df = df.copy()
    if "area_ratio" not in df.columns:
        df["area_ratio"] = df.apply(
            lambda r: _rle_area_ratio(r["annotation"], r["height"], r["width"]), axis=1)
    df["is_nonsquare"] = (df["height"] != df["width"]).astype(int)
    df["area_decile"] = pd.qcut(df["area_ratio"], q=10, labels=False, duplicates="drop")
    df["area_decile"] = df["area_decile"].fillna(-1).astype(int)
    return df


def print_summary(df: pd.DataFrame) -> None:
    """打印数据统计汇总（依赖 df 已含 area_ratio 列）。"""
    n = len(df)
    print("\n" + "=" * 70)
    print("数据统计汇总")
    print("=" * 70)

    n_empty = int((df["annotation"] == "").sum())
    print(f"总图数              : {n}")
    print(f"空掩码图            : {n_empty}  ({n_empty / n:.2%})")

    n_nonsq = int((df["height"] != df["width"]).sum())
    print(f"非正方形图          : {n_nonsq}  ({n_nonsq / n:.2%})")

    valid = df["area_ratio"].dropna()
    if len(valid):
        print("-" * 70)
        print("编辑区域面积占比分布（仅统计能解析的掩码）：")
        print(f"  min    : {valid.min():.5f}")
        print(f"  max    : {valid.max():.5f}")
        print(f"  mean   : {valid.mean():.5f}")
        print(f"  median : {valid.median():.5f}")
        print(f"  std    : {valid.std():.5f}")
        for q in (0.25, 0.50, 0.75, 0.90, 0.99):
            print(f"  q{q:.2f}   : {valid.quantile(q):.5f}")
        print(f"  面积>0 的图      : {int((valid > 0).sum())} 张")
    print("=" * 70)


# =====================================================================
# Step 2: RLE 解码函数
# =====================================================================

def decode_rle(rle_str, height: int, width: int) -> np.ndarray:
    """
    把 RLE 字符串解码为 (height, width) 的 0/1 uint8 掩码。
    - 列优先（Column-major，numpy order='F'）扫描，1-based 索引。
    - '3 4 10 2' 表示从第 3 个像素开始连续 4 个 1，从第 10 个像素开始连续 2 个 1。
    - 空字符串 / None / 'nan' -> 全 0 掩码；自带边界检查。
    """
    if not isinstance(height, (int, np.integer)) or not isinstance(width, (int, np.integer)):
        raise ValueError(f"height/width 必须为整数，收到 height={height}, width={width}")
    height, width = int(height), int(width)
    if height <= 0 or width <= 0:
        raise ValueError(f"height/width 必须为正数，收到 height={height}, width={width}")

    total = height * width
    mask = np.zeros(total, dtype=np.uint8)

    if rle_str is None:
        return mask.reshape((height, width), order="F")
    s = str(rle_str).strip()
    if s == "" or s.lower() in ("nan", "none", "null", "na"):
        return mask.reshape((height, width), order="F")

    tokens = [t for t in re.split(r"[\s,;]+", s) if t != ""]
    if len(tokens) % 2 != 0:
        raise ValueError(f"RLE 数字个数为奇数({len(tokens)})，无法两两配对：'{s[:60]}'")

    nums = []
    for t in tokens:
        try:
            v = int(t)
        except ValueError:
            raise ValueError(f"RLE 含非整数字符：'{t}'")
        if v < 0:
            raise ValueError(f"RLE 含负数：{v}")
        nums.append(v)

    for start, length in zip(nums[0::2], nums[1::2]):
        if start < 1:
            raise ValueError(f"RLE 起始索引必须 >= 1（1-based），收到 {start}")
        if length == 0:
            continue
        end = start - 1 + length
        if end > total:
            raise ValueError(f"RLE 越界：start={start}, length={length} 超过像素总数 {total} "
                             f"(height={height}, width={width})")
        mask[start - 1 : end] = 1

    return mask.reshape((height, width), order="F")


def decode_from_row(row) -> np.ndarray:
    """便捷函数：从 DataFrame 的一行直接解码出掩码。"""
    return decode_rle(row["annotation"], int(row["height"]), int(row["width"]))


def run_step2_selftest() -> None:
    """Step 2 自测：已知答案的小例子验证列优先顺序。"""
    # height=2, width=3，列优先 1-based 像素顺序：
    #   1=(r0,c0) 2=(r1,c0) 3=(r0,c1) 4=(r1,c1) 5=(r0,c2) 6=(r1,c2)
    # RLE "2 3" => 从第 2 个像素起连续 3 个 1 => 索引 2,3,4 为 1
    demo_mask = decode_rle("2 3", height=2, width=3)
    print("decode_rle('2 3', height=2, width=3) 结果：")
    print(demo_mask)
    expected = np.array([[0, 1, 0],
                         [1, 1, 0]], dtype=np.uint8)
    assert np.array_equal(demo_mask, expected), "解码结果与预期不符！"
    assert decode_rle("", 2, 3).sum() == 0
    assert decode_rle(None, 2, 3).sum() == 0
    assert decode_rle("nan", 2, 3).sum() == 0
    print("=> 列优先解码正确；空掩码（''/None/'nan'）解码为全 0。")


# =====================================================================
# Step 3: RLE 编码函数 + 往返验证
# =====================================================================

def mask_to_rle(mask: np.ndarray) -> str:
    """
    把 (height, width) 的 0/1 掩码编码为 RLE 字符串。
    规则：列优先(order='F')、1-based、(start, length) 对；空掩码返回空字符串。
    """
    if not isinstance(mask, np.ndarray):
        mask = np.asarray(mask)
    if mask.ndim != 2:
        raise ValueError(f"mask 必须是 2 维数组，收到 ndim={mask.ndim}")

    flat = mask.flatten(order="F").astype(np.uint8)
    if flat.sum() == 0:
        return ""

    # 前后补 0 找 0/1 跳变点，得到所有 1-run 的 [start, end)
    padded = np.concatenate(([0], flat, [0])).astype(np.int8)
    changes = np.where(np.diff(padded) != 0)[0]
    starts = changes[0::2]
    ends   = changes[1::2]
    lengths = ends - starts

    tokens = []
    for s, l in zip(starts, lengths):
        tokens.append(int(s + 1))   # 1-based
        tokens.append(int(l))
    return " ".join(map(str, tokens))


def test_roundtrip() -> None:
    """Step 3 自测：全0/全1/跨列连续区间/随机非正方形 的 decode->encode 往返。"""
    n_tests = 0

    # 1) 全 0 -> 空字符串
    m = np.zeros((5, 6), dtype=np.uint8)
    assert mask_to_rle(m) == ""
    assert np.array_equal(decode_rle(mask_to_rle(m), 5, 6), m)
    n_tests += 1

    # 2) 全 1
    m = np.ones((4, 7), dtype=np.uint8)
    assert np.array_equal(decode_rle(mask_to_rle(m), 4, 7), m)
    n_tests += 1

    # 3) 跨列连续区间（手工构造 + 断言 RLE 字符串）
    #    h=3,w=2，第 0 列整列 + 第 1 列第 0 行 = [[1,1],[1,0],[1,0]]
    #    列优先展开 = [1,1,1,1,0,0] => 从第 1 个像素起连续 4 个 1 => "1 4"
    m = np.zeros((3, 2), dtype=np.uint8)
    m[:, 0] = 1
    m[0, 1] = 1
    rle = mask_to_rle(m)
    assert rle == "1 4", f"跨列区间编码错误：{rle}"
    assert np.array_equal(decode_rle(rle, 3, 2), m)
    n_tests += 1

    # 4) 随机往返（多种形状，非正方形为主）
    rng = np.random.default_rng(2026)
    shapes = [(2, 3), (3, 2), (5, 7), (7, 5), (16, 16), (100, 137), (137, 100), (2448, 2448)]
    for shape in shapes:
        for _ in range(20):
            m = (rng.random(shape) > 0.5).astype(np.uint8)
            r = mask_to_rle(m)
            assert np.array_equal(decode_rle(r, shape[0], shape[1]), m), (shape, r)
            n_tests += 1

    print(f"Step 3 往返测试通过：{n_tests} 个用例 100% 还原（含全0/全1/跨列/非正方形）。")


# =====================================================================
# Step 4: 固定数据划分（防泄漏）
# =====================================================================

def assign_group_ids(df: pd.DataFrame, group_col=None, id_group_pattern=None) -> pd.Series:
    """
    确定每张图所属的“原图分组”，用于防止同一原图的多个编辑版本泄漏到不同集合。
    - group_col:        若 CSV 里存在明确的“原图 ID”列，直接用该列。
    - id_group_pattern: 若 ID 形如 "原图ID_编辑版本"（如 "0001_a"），用正则提取原图部分。
    - 默认:             group = ID（每张图自成一个分组）。
    """
    if group_col is not None and group_col in df.columns:
        return df[group_col].astype(str).str.strip()
    if id_group_pattern is not None:
        return df["ID"].astype(str).str.replace(id_group_pattern, r"\1", regex=True)
    return df["ID"].astype(str)


def make_split(df: pd.DataFrame, n_train=N_TRAIN, n_val=N_VAL, n_test=N_TEST, seed=SEED):
    """
    分组防泄漏 + 分层划分。
    - 以 'group' 列为分组单位：同一 group 的所有行只会进入同一个集合。
    - 分层键 = 面积分位数桶(area_decile)，保证各集合的面积分布一致。
    - 返回 (train, val, test) 三个 DataFrame，各含 'split' 列。
    """
    if "group" not in df.columns:
        raise ValueError("df 缺少 'group' 列，请先调用 assign_group_ids 并赋值。")
    if "area_decile" not in df.columns:
        df = add_area_features(df)

    # 每个 group 一条记录：行数 + 代表分层标签（取该 group 第一行的面积桶）
    gdf = (df.groupby("group", sort=False)
             .agg(__n=("ID", "size"), __strat=("area_decile", "first"))
             .reset_index())

    n_multi = int((gdf["__n"] > 1).sum())
    print(f"唯一分组数：{len(gdf)}；其中含 >1 张图的分组：{n_multi} 个"
          + ("（本数据集每个 ID 自成一个分组，无多版本分组）" if n_multi == 0 else ""))

    # 第一次：train vs (val+test)
    train_g, rest_g = train_test_split(
        gdf, test_size=n_val + n_test, stratify=gdf["__strat"], random_state=seed)
    # 第二次：val vs test
    val_g, test_g = train_test_split(
        rest_g, test_size=n_test, stratify=rest_g["__strat"], random_state=seed)

    def take(g):
        return df[df["group"].isin(g["group"])]

    train = take(train_g).assign(split="train")
    val   = take(val_g).assign(split="val")
    test  = take(test_g).assign(split="test")

    # 防泄漏校验：任意分组不得跨集合
    assert set(train["group"]).isdisjoint(val["group"]), "train/val 分组重叠！"
    assert set(train["group"]).isdisjoint(test["group"]), "train/test 分组重叠！"
    assert set(val["group"]).isdisjoint(test["group"]), "val/test 分组重叠！"
    print("[OK] 分组无跨集合泄漏。")
    print(f"样本数：train={len(train)}, val={len(val)}, test={len(test)}")
    return train, val, test


def report_splits(splits: dict) -> None:
    """打印 Train/Val/Test 的分布对比。"""
    print("\n" + "-" * 70)
    print(f"{'指标':<22}{'Train':>12}{'Val':>12}{'Test':>12}")
    print("-" * 70)

    def show(label, fn, is_pct=False):
        vals = [fn(splits[k]) for k in ("train", "val", "test")]
        if is_pct:
            print(f"{label:<22}{vals[0]:>11.2%}{vals[1]:>11.2%}{vals[2]:>11.2%}")
        elif label == "数量":
            print(f"{label:<22}{vals[0]:>12}{vals[1]:>12}{vals[2]:>12}")
        else:
            print(f"{label:<22}{vals[0]:>12.4f}{vals[1]:>12.4f}{vals[2]:>12.4f}")

    show("数量", len)
    show("空掩码占比", lambda s: (s["annotation"] == "").mean(), is_pct=True)
    show("非正方形占比", lambda s: (s["height"] != s["width"]).mean(), is_pct=True)
    show("面积占比 min", lambda s: s["area_ratio"].min())
    show("面积占比 mean", lambda s: s["area_ratio"].mean())
    show("面积占比 median", lambda s: s["area_ratio"].median())
    show("面积占比 max", lambda s: s["area_ratio"].max())
    print("-" * 70)


# =====================================================================
# Step 5: 可视化抽查
# =====================================================================

def sample_for_check(df: pd.DataFrame, n=SAMPLE_N, seed=SEED) -> pd.DataFrame:
    """
    按面积三分层 + 保证非正方形，抽取 n 张图做人工复核。
    额外强制包含最小/最大编辑面积两张极值样本。
    """
    df = df.copy()
    if "area_ratio" not in df.columns:
        df = add_area_features(df)

    # 极值两张（统一用“索引标签”，避免 ID 字符串与位置索引混用）
    min_idx = df["area_ratio"].idxmin()
    max_idx = df["area_ratio"].idxmax()
    forced = [min_idx, max_idx]

    pool = df[~df.index.isin(forced)].copy()
    pool["area_bin"] = pd.qcut(pool["area_ratio"], q=3,
                               labels=["small", "mid", "large"], duplicates="drop")

    rng = np.random.default_rng(seed)
    chosen = []
    # 剩余名额在 small/mid/large 三个面积桶中均匀分配（使总张数 = n）
    bins = ["small", "mid", "large"]
    rest_n = n - len(forced)
    base, extra = divmod(rest_n, len(bins))
    quotas = [(b, base + (1 if i < extra else 0)) for i, b in enumerate(bins)]
    for bin_name, cnt in quotas:
        sub = pool[pool["area_bin"] == bin_name]
        nsq = sub[sub["is_nonsquare"] == 1]
        sel = sub.sample(n=min(cnt, len(sub)), random_state=seed)
        # 若该桶抽到的全是正方形，则强制换入 1 张非正方形
        if len(sel) > 0 and (sel["is_nonsquare"] == 0).all() and len(nsq) > 0:
            sel = pd.concat([sel.iloc[:-1], nsq.sample(n=1, random_state=seed)])
        chosen += sel.index.tolist()

    chosen = list(dict.fromkeys(forced + chosen))
    if len(chosen) < n:
        extra = pool[~pool.index.isin(chosen)].sample(n=n - len(chosen), random_state=seed).index.tolist()
        chosen += extra

    return df.loc[chosen].reset_index(drop=True)


def render_sample_check(df_sample: pd.DataFrame, images_dir: Path, exts, out_path: Path) -> None:
    """把抽样结果渲染成一张大图：每个样本 = [原图 | 掩码半透明叠加]。"""
    n = len(df_sample)
    samples_per_row = 5
    ncols = samples_per_row * 2
    nrows = int(np.ceil(n / samples_per_row))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.0 * samples_per_row, 3.0 * nrows))
    axes = np.atleast_1d(axes).reshape(-1)

    for j, (_, row) in enumerate(df_sample.iterrows()):
        img_path = find_image_file(row["ID"], images_dir, exts)
        if img_path is None:
            print(f"[WARN] 找不到图片 {row['ID']}，跳过。")
            continue
        img = np.array(Image.open(img_path).convert("RGB"))
        mask = decode_rle(row["annotation"], int(row["height"]), int(row["width"]))

        ax0 = axes[2 * j]
        ax1 = axes[2 * j + 1]
        ax0.imshow(img)
        ax1.imshow(img)
        ax1.imshow(mask, cmap="Reds", alpha=0.5)          # 半透明红色叠加掩码
        if CJK_FONT:
            ax0.set_title(f"{row['ID']} 原图\n{row['height']}x{row['width']}", fontsize=8)
            ax1.set_title(f"{row['ID']} 掩码叠加\n面积占比 {row['area_ratio']:.2%}", fontsize=8)
        else:
            ax0.set_title(f"{row['ID']} image\n{row['height']}x{row['width']}", fontsize=8)
            ax1.set_title(f"{row['ID']} mask overlay\narea {row['area_ratio']:.2%}", fontsize=8)
        for ax in (ax0, ax1):
            ax.set_xticks([])
            ax.set_yticks([])

    for k in range(2 * n, len(axes)):
        axes[k].axis("off")

    plt.tight_layout()
    plt.savefig(out_path, dpi=110, bbox_inches="tight")
    plt.close(fig)
    print(f"已保存抽查图：{out_path}（共 {n} 张）")


# =====================================================================
# 主流程
# =====================================================================

def main() -> None:
    print("=" * 70)
    print("Step 1：安全读取 CSV 与数据校验")
    print("=" * 70)
    df = load_annotation_csv(CSV_PATH)
    print(f"读取成功，共 {len(df)} 行。\n")
    check_duplicate_ids(df)
    check_missing_images(df, IMAGES_DIR, IMAGE_EXTS)
    df = add_area_features(df)
    print_summary(df)

    print("\n" + "=" * 70)
    print("Step 2：RLE 解码自测")
    print("=" * 70)
    run_step2_selftest()

    print("\n" + "=" * 70)
    print("Step 3：RLE 编码 + 往返验证")
    print("=" * 70)
    test_roundtrip()

    print("\n" + "=" * 70)
    print("Step 4：固定数据划分（防泄漏）")
    print("=" * 70)
    df["group"] = assign_group_ids(df, GROUP_COL, ID_GROUP_PATTERN)
    train, val, test = make_split(df)
    report_splits({"train": train, "val": val, "test": test})

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    keep_cols = ["ID", "split", "group", "height", "width", "area_ratio", "is_nonsquare"]
    for name, sub in (("train", train), ("val", val), ("test", test)):
        out = OUTPUT_DIR / f"{name}_split.csv"
        sub[keep_cols].to_csv(out, index=False)
        print(f"已保存 {out}（{len(sub)} 行）")

    print("\n" + "=" * 70)
    print("Step 5：可视化抽查")
    print("=" * 70)
    sample = sample_for_check(df, n=SAMPLE_N, seed=SEED)
    render_sample_check(sample, IMAGES_DIR, IMAGE_EXTS, OUTPUT_DIR / "sample_check.png")

    print("\n全部步骤完成。")


if __name__ == "__main__":
    main()
