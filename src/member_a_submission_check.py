#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
成员 A：终版公开测试提交 CSV 抽查脚本（提交前门禁）

用途：在最终提交前，校验提交 CSV 的 ID 与 RLE 掩码是否合规，防止错位 / 前导零丢失 / 越界。

检查项：
  1. 列结构：存在 ID 列 + 预测列（Predicted 或 annotation）
  2. 行数 == test.csv 的行数（默认 500）
  3. ID：唯一、6 位前导零、与 test.csv 完全一致（集合 + 顺序）
  4. 每条 RLE 解码：形状 == (height, width)、值只含 0/1、不越界、面积自洽
  5. decode -> encode 往返一致（RLE 规范化检查，不一致仅告警）

退出码：全部通过返回 0；任何错误返回 1（方便 E 做提交前门禁 / 脚本化接入）。

用法：
    python src/member_a_submission_check.py --submission <提交CSV路径> [--test <test.csv路径>]
    python src/member_a_submission_check.py -s submission.csv -t "D:/.../test.csv"
"""

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# 复用成员 A 的 RLE 编解码（单一事实来源，避免两套实现漂移）
sys.path.insert(0, str(Path(__file__).resolve().parent))
from data_processing import decode_rle, mask_to_rle  # noqa: E402

DEFAULT_TEST_CSV = Path(r"D:\AIGC Detection Dataset 2026\AIGC Detection Dataset 2026\test.csv")


def parse_args():
    p = argparse.ArgumentParser(description="终版公开测试提交 CSV 抽查")
    p.add_argument("-s", "--submission", required=True, help="提交 CSV 路径（ID,Predicted 或 ID,annotation,...）")
    p.add_argument("-t", "--test", default=str(DEFAULT_TEST_CSV), help="公开测试 test.csv 路径（含 ID/height/width）")
    return p.parse_args()


def load_submission(path: Path):
    if not Path(path).exists():
        raise FileNotFoundError(f"提交 CSV 不存在：{path}")
    df = pd.read_csv(path, dtype={"ID": str}, keep_default_na=False)
    if "ID" not in df.columns:
        raise ValueError("提交 CSV 缺少 ID 列")

    # 预测列名兼容：优先 Predicted，其次 annotation
    pred_col = None
    for cand in ("Predicted", "annotation"):
        if cand in df.columns:
            pred_col = cand
            break
    if pred_col is None:
        raise ValueError("提交 CSV 缺少预测列（应为 Predicted 或 annotation）")

    df["ID"] = df["ID"].astype(str).str.strip()
    df[pred_col] = df[pred_col].astype(str).str.strip()
    return df, pred_col


def main():
    args = parse_args()
    sub, pred_col = load_submission(args.submission)
    ref = pd.read_csv(args.test, dtype={"ID": str}, keep_default_na=False)
    ref["ID"] = ref["ID"].astype(str).str.strip()
    ref["height"] = pd.to_numeric(ref["height"], errors="coerce").astype(int)
    ref["width"] = pd.to_numeric(ref["width"], errors="coerce").astype(int)

    errors, warns = [], []
    n_ref = len(ref)

    print("=" * 70)
    print("成员 A：终版提交 CSV 抽查")
    print("=" * 70)
    print(f"提交文件 : {args.submission}（预测列 = {pred_col}）")
    print(f"参考文件 : {args.test}（{n_ref} 行）")

    # ---- 1. 行数 ----
    if len(sub) != n_ref:
        errors.append(f"行数 {len(sub)} != 参考 {n_ref}")
    else:
        print(f"[OK] 行数 = {n_ref}")

    # ---- 2. ID 唯一性 ----
    dup = sub[sub["ID"].duplicated(keep=False)]
    if len(dup):
        errors.append(f"存在重复 ID：{dup['ID'].unique().tolist()[:5]}")
    else:
        print("[OK] ID 无重复")

    # ---- 3. ID 格式（6 位前导零）----
    bad_fmt = sub[~sub["ID"].str.fullmatch(r"\d{6}", na=False)]
    if len(bad_fmt):
        errors.append(f"{len(bad_fmt)} 个 ID 不是 6 位数字（前导零丢失？）示例：{bad_fmt['ID'].head(5).tolist()}")
    else:
        print("[OK] 所有 ID 均为 6 位数字（前导零正常）")

    # ---- 4. ID 集合与顺序一致 ----
    if set(sub["ID"]) != set(ref["ID"]):
        miss = set(ref["ID"]) - set(sub["ID"])
        extra = set(sub["ID"]) - set(ref["ID"])
        errors.append(f"ID 集合不一致：缺失 {len(miss)}，多出 {len(extra)}")
    else:
        print("[OK] ID 集合与 test.csv 完全一致")
    if sub["ID"].tolist() != ref["ID"].tolist():
        warns.append("ID 顺序与 test.csv 不一致（若 Kaggle 不要求顺序可忽略）")
    else:
        print("[OK] ID 顺序与 test.csv 一致")

    # ---- 5. 逐条解码还原 ----
    ref_map = ref.set_index("ID")[["height", "width"]]
    areas = []
    n_empty = 0
    shape_err = n_errors = 0
    roundtrip_noncanon = 0
    for _, row in sub.iterrows():
        iid, rle = row["ID"], row[pred_col]
        if iid not in ref_map.index:
            errors.append(f"{iid}: ID 不在 test.csv 中，无法取到原图尺寸")
            n_errors += 1
            continue
        h, w = int(ref_map.loc[iid, "height"]), int(ref_map.loc[iid, "width"])
        total = h * w
        try:
            mask = decode_rle(rle, h, w)
        except Exception as e:  # 越界/奇数 token 等
            errors.append(f"{iid}: RLE 解码失败 - {e}")
            n_errors += 1
            continue

        if mask.shape != (h, w):
            errors.append(f"{iid}: 掩码形状 {mask.shape} != {(h, w)}")
            shape_err += 1
        if not np.isin(mask, [0, 1]).all():
            errors.append(f"{iid}: 掩码含 0/1 以外的值")

        # 面积自洽：掩码像素数 == RLE run 长度之和（可发现重叠 run）
        # 注意 RLE 是 (start, length) 对，只累加偶数位（length）
        tokens = [t for t in re.split(r"[\s,;]+", rle) if t != ""]
        lens = sum(int(t) for t in tokens[1::2])
        if int(mask.sum()) != lens:
            errors.append(f"{iid}: 掩码面积 {int(mask.sum())} != RLE 长度和 {lens}（存在重叠/异常 run）")

        # 往返一致性（非规范化仅告警，不影响正确性）
        if mask_to_rle(mask) != rle and rle not in ("", "nan", "none"):
            roundtrip_noncanon += 1

        if rle == "" or rle.lower() in ("nan", "none", "null", "na"):
            n_empty += 1
        else:
            areas.append(int(mask.sum()) / total)

    if n_errors == 0 and shape_err == 0:
        print("[OK] 全部 RLE 解码还原成功（形状/值/面积自洽均通过）")
    else:
        print(f"[X] 解码错误 {n_errors} 条，形状错误 {shape_err} 条")
    if roundtrip_noncanon:
        warns.append(f"{roundtrip_noncanon} 条 RLE 非规范化（decode 后 encode 与原串不同，但不影响结果）")

    # ---- 6. 汇总 ----
    if areas:
        a = np.array(areas)
        print("-" * 70)
        print("预测掩码面积占比分布（仅非空掩码）：")
        print(f"  空掩码数   : {n_empty}")
        print(f"  min/mean/median/max : {a.min():.5f} / {a.mean():.5f} / {np.median(a):.5f} / {a.max():.5f}")
    else:
        print(f"  空掩码数   : {n_empty}")

    print("-" * 70)
    for w in warns:
        print(f"[WARN] {w}")
    if errors:
        print(f"[FAIL] 共 {len(errors)} 处错误：")
        for e in errors[:50]:
            print("  -", e)
        if len(errors) > 50:
            print(f"  ... 其余 {len(errors) - 50} 处略")
        print("结论：抽查未通过，请修正后重新提交。")
        sys.exit(1)
    else:
        print("结论：抽查全部通过，ID 与掩码均合规。")
        sys.exit(0)


if __name__ == "__main__":
    main()
