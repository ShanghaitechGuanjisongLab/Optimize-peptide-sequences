#!/usr/bin/env python3
"""导出乘积榜首序列在各靶标下的 AF3 顶层 CIF；只读结果库，不运行结构预测。

默认导出前五名到运行命令时的当前工作目录：
    python 导出榜首CIF.py
自定义输出目录或条数：
    python 导出榜首CIF.py --输出目录 /路径/榜首结构 --条数 5
"""

import argparse
import csv
import math
import os
from pathlib import Path
import re
import shutil

import 小肽数据库 as db
import 查看前五 as 排名


def 源模型路径(tag, target):
    """只取任务规范目录中的顶层模型，不误取某个非榜首采样模型。"""
    directory = Path(db.canonical_dir(tag, target))
    expected = directory / f"{tag}_{target.lower()}_model.cif"
    if expected.is_file():
        return expected
    candidates = sorted(directory.glob("*_model.cif"))
    if len(candidates) == 1:
        return candidates[0]
    raise FileNotFoundError(f"{tag} × {target} 缺少唯一的顶层 CIF：{directory}")


def 导出文件名(rank, tag, variable, values, target):
    if not re.fullmatch(r"[A-Za-z]+", variable):
        raise ValueError(f"{tag} 的可变区不能安全用于文件名：{variable!r}")
    score_text = "_".join(f"{name}-ipTM{value:.4f}" for name, value in zip(db.PRODUCT_TARGETS, values))
    return f"排名{rank:02d}_{variable}_{score_text}_{tag}_{target}.cif"


def 导出榜首(output_dir, records):
    """先核验全部来源，再复制文件并生成清单；返回导出记录。"""
    output_dir = Path(output_dir).expanduser().resolve()
    exports = []
    for rank, (_, tag, row, values) in enumerate(records, 1):
        variable = row.get("var") or row.get("var_region")
        if not variable:
            raise ValueError(f"{tag} 缺少可变区，无法生成 CIF 文件名")
        if len(values) != len(db.PRODUCT_TARGETS) or any(value is None or not math.isfinite(value) for value in values):
            raise ValueError(f"{tag} 的靶标 ipTM 不完整，不能作为乘积榜首导出")
        for target in db.PRODUCT_TARGETS:
            source = 源模型路径(tag, target)
            filename = 导出文件名(rank, tag, variable, values, target)
            exports.append({"排名": rank, "可变区": variable, "完整序列": row.get("peptide") or "", "标签": tag, "靶标": target, "ipTM": values[db.PRODUCT_TARGETS.index(target)], "源文件": str(source), "文件名": filename})

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    for item in exports:
        temporary = output_dir / (item["文件名"] + f".tmp.{os.getpid()}")
        shutil.copy2(item["源文件"], temporary)
        temporary.replace(output_dir / item["文件名"])
    manifest = output_dir / "导出清单.csv"
    temporary_manifest = output_dir / f".导出清单.csv.tmp.{os.getpid()}"
    with temporary_manifest.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(exports[0]) if exports else ["排名", "可变区", "完整序列", "标签", "靶标", "ipTM", "源文件", "文件名"])
        writer.writeheader()
        writer.writerows(exports)
    temporary_manifest.replace(manifest)
    return exports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--输出目录", type=Path, default=Path.cwd(), help="CIF 与导出清单的保存目录，默认为当前工作目录")
    parser.add_argument("--条数", type=int, default=5, help="按当前靶标 ipTM 乘积导出前 N 条，默认 5")
    args = parser.parse_args()
    if args.条数 < 1:
        parser.error("--条数必须为正整数")
    records = 排名.读取排名()
    if len(records) < args.条数:
        parser.error(f"靶标齐全的乘积记录只有 {len(records)} 条，不足要求的 {args.条数} 条")
    exports = 导出榜首(args.输出目录, records[:args.条数])
    for item in exports:
        print(f"排名 {item['排名']}｜{item['可变区']}｜{item['靶标']}｜ipTM={item['ipTM']:.4f}｜{args.输出目录.expanduser().resolve() / item['文件名']}")
    print(f"已导出 {args.条数} 条序列、{len(exports)} 个 CIF；清单：{args.输出目录.expanduser().resolve() / '导出清单.csv'}")


if __name__ == "__main__":
    main()
