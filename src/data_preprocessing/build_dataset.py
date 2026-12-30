"""① 数据预处理模块
分阶段构建「新闻-股票对 + 前向收益标签」数据集（16GB 内存友好版）。

  Stage 1  流式扫描新闻 CSV → 日期过滤 → 窄列 → news_narrow.parquet
  Stage 2  DuckDB ASOF JOIN 股价 → 前向收益 → core.parquet

用法:
  python preprocess/build_dataset.py --limit 500   # 测试（只取前 500 条）
  python preprocess/build_dataset.py               # 完整流程
"""
import argparse
import os
import zipfile
from pathlib import Path

import duckdb
import pandas as pd
from dotenv import load_dotenv

load_dotenv()

DATA_DIR = Path(os.getenv("FNSPID_DATA_DIR", "D:/FNSPID"))
OUT_DIR = Path(__file__).resolve().parents[2] / "data"
OUT_DIR.mkdir(parents=True, exist_ok=True)
TMP_DIR = OUT_DIR / "tmp"
TMP_DIR.mkdir(parents=True, exist_ok=True)

NEWS_CSVS = [
    DATA_DIR / "Stock_news" / "nasdaq_exteral_data.csv",
    DATA_DIR / "Stock_news" / "All_external.csv",
]
PRICE_ZIP = DATA_DIR / "Stock_price" / "full_history.zip"
PRICE_DIR = DATA_DIR / "Stock_price" / "full_history"

START_DATE, END_DATE = "2019-01-01", "2023-12-31"
RAW_PARQUET = OUT_DIR / "news_narrow.parquet"
CORE_PARQUET = OUT_DIR / "core.parquet"

TICKER_RE = r'([^/\\]+)\.csv$'  # 从文件名提取股票代码


def new_con() -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    con.execute("SET memory_limit='4GB'")
    con.execute("SET preserve_insertion_order=false")
    con.execute(f"SET temp_directory='{TMP_DIR.as_posix()}'")
    return con


def unzip_prices() -> Path:
    if any(PRICE_DIR.glob("*.csv")):
        print(f"[skip] 股价已解压: {PRICE_DIR}")
        return PRICE_DIR
    PRICE_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[unzip] {PRICE_ZIP} -> {PRICE_DIR}")
    with zipfile.ZipFile(PRICE_ZIP) as z:
        names = [n for n in z.namelist()
                 if n.startswith("full_history/") and n.endswith(".csv")
                 and "__MACOSX" not in n]
        for n in names:
            z.extract(n, DATA_DIR / "Stock_price")
    print(f"[done] 解压 {len(list(PRICE_DIR.glob('*.csv')))} 个股价文件")
    return PRICE_DIR


def stage1_scan_news(limit: int | None = None) -> Path:
    """流式扫描新闻 CSV：日期过滤 + 窄列投影，写出 parquet。"""
    if RAW_PARQUET.exists():
        print(f"[skip] {RAW_PARQUET} 已存在")
        return RAW_PARQUET
    con = new_con()
    csv_args = ", ".join(f"'{p.as_posix()}'" for p in NEWS_CSVS)
    limit_sql = f" LIMIT {int(limit)}" if limit else ""
    con.execute(f"""
        COPY (
            SELECT Date, Article_title, Stock_symbol, Url, Publisher
            FROM read_csv_auto([{csv_args}],
                header = true, sample_size = 100000, union_by_name = true)
            WHERE Date IS NOT NULL AND Stock_symbol IS NOT NULL
              AND Date::DATE BETWEEN DATE '{START_DATE}' AND DATE '{END_DATE}'
            {limit_sql}
        ) TO '{RAW_PARQUET.as_posix()}' (FORMAT PARQUET)
    """)
    con.close()
    n = len(pd.read_parquet(RAW_PARQUET, columns=["Date"]))
    print(f"[stage1] 窄列新闻已写出: {RAW_PARQUET} ({n} 行)")
    return RAW_PARQUET


def stage2_build_core(limit: int | None = None) -> pd.DataFrame:
    """DuckDB 内完成：解析日期 → 去重 → 股价 ASOF JOIN 前向收益 → core.parquet。"""
    limit_sql = f" LIMIT {int(limit)}" if limit else ""
    con = new_con()
    # 新闻侧
    con.execute(f"""
        CREATE TABLE news AS
        SELECT Stock_symbol, Url, Article_title, Publisher,
               CAST(Date AS TIMESTAMP) AS news_date
        FROM read_parquet('{RAW_PARQUET.as_posix()}')
        WHERE CAST(Date AS TIMESTAMP) IS NOT NULL
        {limit_sql}
    """)
    # 去重：同股票+标题+URL 保留最早一条
    con.execute("""
        CREATE TABLE news_dedup AS
        SELECT Stock_symbol, Url, Article_title, Publisher, news_date FROM (
            SELECT *, ROW_NUMBER() OVER (
                PARTITION BY Stock_symbol, Article_title, Url ORDER BY news_date) AS rn
            FROM news
        ) WHERE rn = 1
    """)
    # 股价侧：按交易日计算 1/3/5 日前向收益
    con.execute(f"""
        CREATE TABLE prices AS
        SELECT regexp_extract(filename, '{TICKER_RE}', 1) AS ticker,
               date,
               LEAD("adj close", 1) OVER w / "adj close" - 1 AS ret1,
               LEAD("adj close", 3) OVER w / "adj close" - 1 AS ret3,
               LEAD("adj close", 5) OVER w / "adj close" - 1 AS ret5
        FROM read_csv('{PRICE_DIR.as_posix()}/*.csv', header = true, filename = true)
        WINDOW w AS (PARTITION BY regexp_extract(filename, '{TICKER_RE}', 1) ORDER BY date)
    """)
    # ASOF JOIN：新闻日期当天或之前最近一个交易日的前向收益
    con.execute("""
        CREATE TABLE merged AS
        SELECT n.*, p.ticker, p.ret1, p.ret3, p.ret5
        FROM news_dedup n
        ASOF JOIN prices p
          ON n.Stock_symbol = p.ticker AND n.news_date >= p.date
        WHERE p.ret1 IS NOT NULL
    """)
    df = con.execute(
        "SELECT *, (ret1 > 0)::INT AS label FROM merged"
    ).df()
    con.close()
    print(f"[stage2] 核心数据集 {len(df)} 条, 股票 {df.Stock_symbol.nunique()} 只, "
          f"时间 {df.news_date.min()} ~ {df.news_date.max()}")
    df.to_parquet(CORE_PARQUET, index=False)
    print(f"[save] {CORE_PARQUET}")
    return df


def main(limit: int | None = None):
    unzip_prices()
    stage1_scan_news(limit=limit)
    stage2_build_core(limit=limit)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="只处理前 N 条新闻（测试用）")
    args = ap.parse_args()
    main(limit=args.limit)
