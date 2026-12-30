"""按论文配方构建建模样本（对齐 Beyond Sentiment, arXiv 2607.28496 §3.2）：
  1. NASDAQ 新闻子集 + 2019–2023（core.parquet 已按此范围构建）
  2. 选报道最频繁的 100 只股票
  3. 每只股票按日期均匀抽样，最多 500 篇 → ~5 万候选
  4. 保留前向收益与标签（股价对齐已在 core 完成）

用法:
    python preprocess/build_paper_sample.py
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

OUT_DIR = Path(__file__).resolve().parents[2] / "data"
CORE = OUT_DIR / "core.parquet"
OUT = OUT_DIR / "paper_sample.parquet"

TOP_K = 100
MAX_PER_STOCK = 500
COLS = ["Stock_symbol", "Url", "Article_title", "news_date",
        "ret1", "ret3", "ret5", "label"]


def even_sample(g: pd.DataFrame, k: int = MAX_PER_STOCK) -> pd.DataFrame:
    """按日期均匀抽取最多 k 条（每年配额 ~k/5，避免偏重新闻密集的年份）。

    按日期均匀分布抽样。对 2019-2023 五年，每年最多抽
    k/5 ≈ 100 条（年内按日期等间隔），5 年合计最多 500 条。
    """
    g = g.sort_values("news_date")
    if len(g) <= k:
        return g
    per_year = max(1, k // 5)
    parts = []
    for _, sub in g.groupby(g["news_date"].dt.year):
        n = len(sub)
        if n <= per_year:
            parts.append(sub)
        else:
            pos = np.linspace(0, n - 1, per_year).astype(int)
            parts.append(sub.iloc[pos])
    out = pd.concat(parts).sort_values("news_date")
    return out.head(k)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--topk", type=int, default=TOP_K)
    args = ap.parse_args()

    df = pd.read_parquet(CORE, columns=COLS)
    nasdaq = df[df.Url.str.contains("nasdaq.com", na=False)].copy()
    print(f"[sample] NASDAQ 子集: {len(nasdaq):,} 条, {nasdaq.Stock_symbol.nunique()} 只股票")

    freq = nasdaq.Stock_symbol.value_counts()
    top = freq.head(args.topk)
    print(f"[sample] Top {args.topk} 股票报道量范围: {top.min()} ~ {top.max()} 条")

    sub = nasdaq[nasdaq.Stock_symbol.isin(top.index)]
    sampled = pd.concat(
        [even_sample(g, MAX_PER_STOCK) for _, g in sub.groupby("Stock_symbol")],
        ignore_index=True)

    sampled.to_parquet(OUT, index=False)
    print(f"[sample] 论文配方样本: {len(sampled):,} 条, {sampled.Stock_symbol.nunique()} 只股票")
    print(f"[sample] label 分布: {sampled.label.value_counts().to_dict()}")


if __name__ == "__main__":
    main()
