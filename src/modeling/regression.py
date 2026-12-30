"""模块四 · 指标回归（Stata 18 实际运行，statsmodels 交叉验证）

设计：
  x = 公司-季度「负面情感强度」= 该季度新闻 FinBERT p_neg 的均值
      另以 LLM 政策/宏观事件占比作替代定义进行稳健性检验
  y = 公司-季度「营收增速」= (当期营收 - 上期营收) / |上期营收|
  固定效应：公司 + 季度；标准误按公司聚类（对应 Stata xtreg, fe + vce(cluster)）

数据来源：
  y 来自 SEC EDGAR companyfacts 公开接口（美国 SEC 官方，免费无需机构账号），
  由 fetch_company_data.py 抓取。控制变量（总资产对数、杠杆）因该接口部分
  概念缺失而未纳入。

用法:
    python src/modeling/regression.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
FEATURES = DATA / "features"
PROCESSED = DATA / "processed"
RESULTS = ROOT / "results"


def build_x_finbert() -> pd.DataFrame:
    """x：公司-季度 FinBERT 负面情感强度。"""
    fin = pd.read_parquet(FEATURES / "finbert_sentiment.parquet")
    fin["quarter"] = pd.to_datetime(fin["news_date"]).dt.to_period("Q").astype(str)
    agg = fin.groupby(["Stock_symbol", "quarter"]).agg(
        total_news=("Url", "count"),
        x_neg_intensity=("p_neg", "mean"),      # 负面情感强度
        x_neg_ratio=("p_neg",
                     lambda s: (s > 0.5).mean()),  # 负面占优新闻占比
    ).reset_index()
    return agg


def build_x_llm() -> pd.DataFrame:
    """x：公司-季度 LLM 政策/宏观事件占比。"""
    llm = pd.read_parquet(FEATURES / "llm_features.parquet")
    llm["quarter"] = pd.to_datetime(llm["news_date"]).dt.to_period("Q").astype(str)
    agg = llm.groupby(["Stock_symbol", "quarter"]).agg(
        total_news=("Url", "count"),
        x_neg_intensity=("event_type",
                         lambda s: (s.isin(["policy", "macro"])).mean()),
    ).reset_index()
    return agg


def run_regression(df, xcol, label):
    # 公司 + 季度固定效应（哑变量），无控制变量可用时跳过
    dummies = pd.get_dummies(
        df[["Stock_symbol", "quarter"]].astype(str), drop_first=True).astype(float)
    X = pd.concat([dummies, df[xcol].astype(float)], axis=1)
    X = sm.add_constant(X)
    y = df["y_rev_growth"]
    model = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": df["Stock_symbol"]})

    res = {"label": label,
           "coef": model.params[xcol],
           "se": model.bse[xcol],
           "t": model.tvalues[xcol],
           "p": model.pvalues[xcol],
           "n": int(model.nobs), "r2": model.rsquared}
    print(f"\n===== {label} =====")
    print(f"  系数={res['coef']:+.5f}  t={res['t']:+.2f}  p={res['p']:.4f}  "
          f"N={res['n']}  R2={res['r2']:.4f}")
    return res


def main():
    ydf = pd.read_parquet(PROCESSED / "company_financials.parquet")
    rows = []

    # 主回归 + 稳健性 1：换 x 定义（FinBERT 两种）
    x = build_x_finbert()
    df = x.merge(ydf, on=["Stock_symbol", "quarter"], how="inner")
    df = df.dropna(subset=["y_rev_growth", "x_neg_intensity"])
    df = df.drop_duplicates(subset=["Stock_symbol", "quarter"], keep="last").reset_index(drop=True)
    print(f"[reg] FinBERT x：公司-季度样本 {len(df)} 条, {df.Stock_symbol.nunique()} 家公司")
    rows.append(run_regression(df, "x_neg_intensity",
               "营收增速 ~ FinBERT负面情感强度 (公司&季度FE, 聚类)"))
    rows.append(run_regression(df, "x_neg_ratio",
               "营收增速 ~ FinBERT负面占优比例 (公司&季度FE, 聚类)"))

    # 稳健性 2：x 滞后一期（FinBERT 负面情感强度）
    df_lag = df.copy()
    df_lag["q_prev"] = df_lag["quarter"].map(
        lambda q: str((pd.Period(q, "Q") - 1)))
    df_lag = df_lag[["Stock_symbol", "q_prev", "x_neg_intensity"]].rename(
        columns={"q_prev": "quarter", "x_neg_intensity": "x_neg_lag"})
    df2 = df.merge(df_lag, on=["Stock_symbol", "quarter"], how="left")
    df2 = df2.dropna(subset=["x_neg_lag"])
    if len(df2) > 30:
        print(f"[reg] 滞后一期样本 {len(df2)} 条")
        rows.append(run_regression(df2, "x_neg_lag",
                   "营收增速 ~ 滞后一期负面情感强度 (稳健性)"))

    # 稳健性 2：换 x 定义（LLM 政策/宏观事件占比）
    if (FEATURES / "llm_features.parquet").exists():
        x_llm = build_x_llm()
        df3 = x_llm.merge(ydf, on=["Stock_symbol", "quarter"], how="inner")
        df3 = df3.dropna(subset=["y_rev_growth", "x_neg_intensity"])
        df3 = df3.drop_duplicates(subset=["Stock_symbol", "quarter"], keep="last").reset_index(drop=True)
        print(f"[reg] LLM x：公司-季度样本 {len(df3)} 条, {df3.Stock_symbol.nunique()} 家公司")
        if len(df3) > 30:
            rows.append(run_regression(df3, "x_neg_intensity",
                       "营收增速 ~ LLM政策宏观事件占比 (稳健性 2)"))

    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "regression_results.csv", index=False)
    print(f"\n[save] {RESULTS / 'regression_results.csv'}")


if __name__ == "__main__":
    main()
