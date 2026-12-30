"""预处理补充：为论文样本补全新闻正文与摘要文本。

只对样本内 URL 回查 nasdaq 新闻 CSV（内存友好），按 URL 去重保留最长正文，
并应用论文的质量过滤（文本长度 >= 200 字符）。产出 paper_sample_text.parquet。

用法:
    python preprocess/enrich_text.py                 # 全量 paper_sample
    python preprocess/enrich_text.py --limit 500     # 测试
"""
import argparse
import os
from pathlib import Path

import duckdb
import pandas as pd
from dotenv import load_dotenv

load_dotenv()

DATA_DIR = Path(os.getenv("FNSPID_DATA_DIR", "D:/FNSPID"))
OUT_DIR = Path(__file__).resolve().parents[2] / "data"
TMP_DIR = OUT_DIR / "tmp"
TMP_DIR.mkdir(parents=True, exist_ok=True)

NEWS_CSV = DATA_DIR / "Stock_news" / "nasdaq_exteral_data.csv"
SRC = OUT_DIR / "paper_sample.parquet"          # preprocess/build_paper_sample.py 产物
OUT = OUT_DIR / "paper_sample_text.parquet"

MIN_TEXT_LEN = 200


def enrich(limit: int | None = None) -> Path:
    if OUT.exists():
        print(f"[skip] {OUT} 已存在")
        return OUT
    con = duckdb.connect()
    con.execute("SET memory_limit='4GB'")
    con.execute("SET preserve_insertion_order=false")
    con.execute("SET threads=4")
    con.execute(f"SET temp_directory='{TMP_DIR.as_posix()}'")
    limit_sql = f" LIMIT {int(limit)}" if limit else ""
    con.execute(f"""
        CREATE TEMP TABLE keys AS
        SELECT * FROM read_parquet('{SRC.as_posix()}')
        {limit_sql}
    """)
    # 从 CSV 抓取正文/摘要（仅匹配样本 URL），按 URL 去重保留最长正文
    con.execute(f"""
        CREATE TEMP TABLE fetched AS
        SELECT Url, Article, Lsa_summary,
               ROW_NUMBER() OVER (PARTITION BY Url ORDER BY LENGTH(Article) DESC) AS rn
        FROM read_csv_auto('{NEWS_CSV.as_posix()}',
            header=true, sample_size=100000, ignore_errors=true) c
        WHERE c.Url IN (SELECT Url FROM keys)
    """)
    df = con.execute("""
        SELECT k.Stock_symbol, k.Article_title, k.Url, k.news_date,
               k.ret1, k.ret3, k.ret5, k.label,
               f.Article, f.Lsa_summary
        FROM keys k
        LEFT JOIN fetched f ON k.Url = f.Url AND f.rn = 1
    """).df()
    con.close()

    # 质量过滤：文本长度 >= 200 字符（论文 §3.2）
    df["text_len"] = df["Article"].fillna("").str.len()
    before = len(df)
    df = df[df["text_len"] >= MIN_TEXT_LEN].reset_index(drop=True)
    print(f"[enrich] 补全 {before} 条, 质量过滤后 {len(df)} 条")

    df.to_parquet(OUT, index=False)
    print(f"[save] {OUT} ({len(df)} 条)")
    return OUT


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="只补前 N 条（测试用）")
    args = ap.parse_args()
    enrich(limit=args.limit)
