"""模块四辅助 · 从 SEC EDGAR companyfacts 免费接口抓取企业财务数据（替代 WRDS）

对建模样本中的公司，按季度提取营收、总资产、负债，构造公司-季度面板：
  y_rev_growth = 季度营收增速 | log_assets = log(1+总资产) | leverage = 负债/资产

数据来源说明：使用 SEC EDGAR 公开数据（无需机构账号），
并在报告"数据与局限"中如实说明与 Compustat 的差异。

用法:
    python src/data_preprocessing/fetch_company_data.py
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
PROCESSED = DATA / "processed"
PROCESSED.mkdir(parents=True, exist_ok=True)

HEADERS = {"User-Agent": "Research project contact@example.com"}  # SEC 要求 UA
CIK_URL = "https://www.sec.gov/files/company_tickers.json"
FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"


def load_stocks():
    sample = pd.read_parquet(DATA / "paper_sample_text.parquet",
                             columns=["Stock_symbol"])
    return sorted(sample.Stock_symbol.unique())


def get_cik_map() -> dict:
    r = requests.get(CIK_URL, headers=HEADERS, timeout=30)
    r.raise_for_status()
    return {v["ticker"]: v["cik_str"] for v in r.json().values()}


REV_CONCEPTS = [
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "Revenues", "SalesRevenueNet",
    "RevenueFromContractWithCustomerIncludingAssessedTax",
]


def quarterly_series(facts_json: dict, concept: str,
                     quarter_only: bool = True) -> pd.DataFrame:
    """提取指定会计概念的季度值（按 frame 字段 CYyyyyQn 识别季度）。"""
    import re
    try:
        units = facts_json["facts"]["us-gaap"][concept]["units"]
        vals = next(iter(units.values()))
    except (KeyError, StopIteration):
        return pd.DataFrame()
    qpat = re.compile(r"^CY\d{4}Q[1-4]$")
    rows = [v for v in vals
            if (not quarter_only or bool(qpat.match(v.get("frame") or "")))]
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    df["end"] = pd.to_datetime(df["end"])
    df = df.drop_duplicates("end", keep="last").set_index("end")
    return df["val"]


def main():
    stocks = load_stocks()
    print(f"[edgar] 待抓取 {len(stocks)} 家公司")
    cik_map = get_cik_map()
    print(f"[edgar] 已加载 ticker->CIK 映射 ({len(cik_map)} 条)")

    frames = []
    for i, sym in enumerate(stocks):
        cik = cik_map.get(sym)
        if not cik:
            print(f"[warn] {sym}: 无 CIK，跳过")
            continue
        try:
            r = requests.get(FACTS_URL.format(cik=cik), headers=HEADERS, timeout=30)
            if r.status_code != 200:
                print(f"[warn] {sym}: HTTP {r.status_code}")
                time.sleep(0.15)
                continue
            facts = r.json()
            rev = pd.DataFrame()
            for c in REV_CONCEPTS:
                s = quarterly_series(facts, c)
                if not s.empty:
                    rev = s
                    break
            asset = quarterly_series(facts, "Assets")
            liab = quarterly_series(facts, "Liabilities")
            if rev.empty:
                time.sleep(0.15)
                continue
            df = pd.DataFrame({"revenue": rev})
            if not asset.empty:
                df = df.join(asset.rename("assets"), how="left")
            if not liab.empty:
                df = df.join(liab.rename("liabilities"), how="left")
            df["Stock_symbol"] = sym
            frames.append(df)
        except Exception as e:
            print(f"[warn] {sym}: {e}")
        time.sleep(0.15)  # SEC 限速 10 req/s

    if not frames:
        raise SystemExit("[edgar] 未抓到任何数据")
    panel = pd.concat(frames).reset_index().rename(columns={"end": "quarter_end"})
    panel["quarter"] = panel["quarter_end"].dt.to_period("Q").astype(str)
    panel = panel.sort_values(["Stock_symbol", "quarter_end"])
    panel["y_rev_growth"] = panel.groupby("Stock_symbol")["revenue"].pct_change()
    cols = ["Stock_symbol", "quarter", "revenue", "y_rev_growth"]
    if "assets" in panel.columns:      # 资产/负债为可选控制变量
        panel["log_assets"] = np.log1p(panel["assets"].fillna(0))
        panel["leverage"] = panel["liabilities"] / panel["assets"]
        cols += ["log_assets", "leverage"]
    out = panel.dropna(subset=["revenue"])[cols]
    out.to_parquet(PROCESSED / "company_financials.parquet", index=False)
    print(f"[edgar] 公司-季度面板 {len(out)} 条, {out.Stock_symbol.nunique()} 家公司 "
          f"-> {PROCESSED / 'company_financials.parquet'}")


if __name__ == "__main__":
    main()
