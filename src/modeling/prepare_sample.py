"""建模样本准备：从 core 随机抽取 N 个新闻-股票对，统一特征/标签格式。
（对齐论文主实验 ~4.2 万条的量级；过滤 |日收益|>50% 的极端离群数据）

用法:
    python models/prepare_sample.py --n 50000
"""
import argparse
from pathlib import Path

import pandas as pd

OUT_DIR = Path(__file__).resolve().parents[2] / "data"
CORE = OUT_DIR / "core.parquet"
OUT = OUT_DIR / "model_sample.parquet"

COLS = ["Stock_symbol", "Url", "Article_title", "news_date", "ret1", "ret3", "ret5", "label"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50000, help="样本条数")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    df = pd.read_parquet(CORE, columns=COLS)
    df = df[df["ret1"].abs() < 0.5]  # 过滤极端离群值（数据质量问题）
    print(f"[sample] core 共 {len(df):,} 条 (过滤离群后)")

    sample = df.sample(n=min(args.n, len(df)), random_state=args.seed)
    sample = sample.sort_values("news_date").reset_index(drop=True)
    sample.to_parquet(OUT, index=False)
    print(f"[sample] 建模样本 {len(sample):,} 条已保存: {OUT}")
    print(f"[sample] 股票 {sample.Stock_symbol.nunique()} 只, "
          f"label 分布 {sample.label.value_counts().to_dict()}")


if __name__ == "__main__":
    main()
