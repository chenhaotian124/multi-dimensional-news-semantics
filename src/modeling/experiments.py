"""模块三 · 建模与验证

全部实验：
  实验 (i)    FinBERT 情感在线性(LR) vs 非线性(XGBoost) 的差异化预测能力
              + 单特征 p+−p− 对照 + 多项式 LR + 部分依赖图
  实验 (ii)   LLM 结构化特征 vs 情感：对比 + 分歧率 + 残差/消融正交性检验
  实验 (iii)  每个结构化维度分别与情感结合
  逐维消融    8 维逐一删除的贡献排序
  评估协议    时间切分为主（训练在前、测试在后），随机切分作对照

用法:
    python src/modeling/experiments.py            # 全部实验
    python src/modeling/experiments.py --exp i    # 只跑实验 (i)
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
# 中文字体（避免标签显示为方块）
matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS"]
matplotlib.rcParams["axes.unicode_minus"] = False
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.inspection import partial_dependence
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.preprocessing import LabelEncoder, PolynomialFeatures
import xgboost as xgb

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
FEATURES = DATA / "features"
RESULTS = ROOT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

# ---- 特征定义（8 维 + FinBERT 3 维）----
SENT_FEATS = ["p_pos", "p_neg", "p_neu"]           # FinBERT 三概率
CAT_DIMS = ["sentiment_polarity", "event_type", "impact_subject",
            "time_horizon", "confidence", "quantitative", "novelty"]
NUM_DIMS = ["sentiment_intensity"]
LLM_DIMS = CAT_DIMS + NUM_DIMS                     # 8 维
STRUCTURAL_DIMS = ["event_type", "impact_subject", "time_horizon",
                   "confidence", "quantitative", "novelty"]   # 非情感结构维度（6 维）

SEED = 42
np.random.seed(SEED)

# 事件类型的中文映射（报告用）
EVENT_CN = {"earnings": "盈利", "merger": "并购", "policy": "政策",
            "product": "产品", "mgmt": "管理层", "macro": "宏观", "other": "其他"}


# ---------- 数据装载 ----------
def load_features() -> pd.DataFrame:
    sample = pd.read_parquet(DATA / "paper_sample_text.parquet")
    fin = pd.read_parquet(FEATURES / "finbert_sentiment.parquet")
    df = sample.merge(fin[["Stock_symbol", "Url", "p_pos", "p_neg", "p_neu"]],
                      on=["Stock_symbol", "Url"], how="left")
    llm_path = FEATURES / "llm_features.parquet"
    CANONICAL_EVENTS = {"earnings", "merger", "policy", "product",
                        "mgmt", "macro", "other"}
    if llm_path.exists():
        llm = pd.read_parquet(llm_path)
        # 归一化 schema 外的 event_type（deepseek 偶尔返回 ipo/strategy 等）
        llm["event_type"] = llm["event_type"].where(
            llm["event_type"].isin(CANONICAL_EVENTS), "other")
        df = df.merge(llm[["Stock_symbol", "Url"] + LLM_DIMS],
                      on=["Stock_symbol", "Url"], how="left")
    else:
        for c in LLM_DIMS:
            df[c] = np.nan   # LLM 特征缺失时置空
    df = df.dropna(subset=["p_pos"]).reset_index(drop=True)
    # 标签：y_1d = 1[ret1 > 0]，另含 3/5 日标签
    df["y_1d"] = (df["ret1"] > 0).astype(int)
    df["y_3d"] = (df["ret3"] > 0).astype(int)
    df["y_5d"] = (df["ret5"] > 0).astype(int)
    return df


def build_encoders(df, feats, mode: str) -> dict:
    """在训练集上拟合编码器（LR 用 one-hot，XGBoost 用整数编码）。"""
    encoders = {}
    for c in feats:
        if c in CAT_DIMS:
            if mode == "oh":
                encoders[c] = OneHotEncoder(handle_unknown="ignore",
                                            sparse_output=False).fit(
                    df[c].astype(str).to_frame())
            else:
                encoders[c] = LabelEncoder().fit(df[c].astype(str))
    return encoders


def apply_encoders(df, feats, mode: str, encoders: dict) -> pd.DataFrame:
    X = pd.DataFrame(index=df.index)
    for c in feats:
        if c in CAT_DIMS:
            if mode == "oh":
                m = encoders[c].transform(df[c].astype(str).to_frame())
                names = [f"{c}={v}" for v in encoders[c].categories_[0]]
                Xc = pd.DataFrame(m, columns=names, index=df.index)
                X = pd.concat([X, Xc], axis=1)
            else:
                X[c] = encoders[c].transform(df[c].astype(str))
        else:
            X[c] = df[c].astype(float)
    return X


def split_time(df, train_end="2023-01-01", val_end="2023-09-30"):
    d = df["news_date"]
    tr = df[d < train_end]
    va = df[(d >= train_end) & (d < val_end)]
    te = df[d >= val_end]
    return tr, va, te


def split_random(df, train=0.7, val=0.15):
    idx = np.random.permutation(len(df))
    n_tr = int(len(df) * train)
    n_va = int(len(df) * (train + val))
    return (df.iloc[idx[:n_tr]].copy(), df.iloc[idx[n_tr:n_va]].copy(),
            df.iloc[idx[n_va:]].copy())


# ---------- 评估 ----------
def best_threshold(y_val, prob_val):
    """在验证集上搜索使 F1 最大的分类阈值（在验证集上调参）。"""
    best_t, best_f1 = 0.5, -1.0
    for t in np.arange(0.05, 0.96, 0.01):
        f = f1_score(y_val, (prob_val >= t).astype(int))
        if f > best_f1:
            best_f1, best_t = f, t
    return best_t


def metrics(y, prob, thresh=0.5):
    pred = (prob >= thresh).astype(int)
    ic = np.corrcoef(prob, y)[0, 1] if prob.std() > 0 else np.nan
    rank_ic, _ = (spearmanr(prob, y) if prob.std() > 0 else (np.nan, np.nan))
    return {
        "acc": accuracy_score(y, pred),
        "f1": f1_score(y, pred),
        "auroc": roc_auc_score(y, prob),
        "ic": ic, "rank_ic": rank_ic,
    }


def make_lr():
    return LogisticRegression(max_iter=2000, random_state=SEED)


def make_xgb():
    return xgb.XGBClassifier(n_estimators=200, eval_metric="logloss",
                             random_state=SEED, n_jobs=-1)


def run_pipeline(train, val, test, feats, model_name, label_col="y_1d"):
    """训练(验证集早停/调参)/测试。返回 (测试指标, 测试概率)。"""
    mode = "oh" if model_name == "LR" else "int"
    enc = build_encoders(train, feats, mode)
    X_tr = apply_encoders(train, feats, mode, enc)
    X_va = apply_encoders(val, feats, mode, enc)
    X_te = apply_encoders(test, feats, mode, enc)
    if model_name == "XGB":
        model = make_xgb()
        model.set_params(early_stopping_rounds=20)
        model.fit(X_tr, train[label_col], eval_set=[(X_va, val[label_col])],
                  verbose=False)
    else:
        model = make_lr()
        model.fit(X_tr, train[label_col])
    prob = model.predict_proba(X_te)[:, 1]
    return metrics(test[label_col].values, prob, 0.5), prob


# ---------- 实验 (i)：FinBERT 线性 vs 非线性 ----------
def exp1(df):
    tr, va, te = split_time(df)
    rows = []
    for feats, model in [(["p_pos","p_neg","p_neu"], "LR"),
                         (["p_pos","p_neg","p_neu"], "XGB"),
                         (["sentiment"], "LR"),
                         (["sentiment"], "XGB")]:
        m, _ = run_pipeline(tr, va, te, feats, model)
        rows.append({"features": "+".join(feats), "model": model, **m})

    # 多项式 LR（加入二阶项/交互项）
    X_tr = tr[["p_pos","p_neg","p_neu"]].values
    X_te = te[["p_pos","p_neg","p_neu"]].values
    poly = PolynomialFeatures(degree=2, include_bias=False)
    lr_poly = make_lr().fit(poly.fit_transform(X_tr), tr["y_1d"])
    prob_poly = lr_poly.predict_proba(poly.transform(X_te))[:, 1]
    rows.append({"features": "FinBERT+poly2", "model": "LR", **metrics(te["y_1d"].values, prob_poly)})

    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "exp1_linear_vs_nonlinear.csv", index=False)
    print("\n===== 实验 (i) FinBERT 线性 vs 非线性 =====")
    print(out.round(4).to_string(index=False))
    return out, (tr, va, te)


# ---------- 实验 (ii)：结构化特征 vs 情感 + 正交性 ----------
def exp2(df, split):
    tr, va, te = split
    rows = []
    for feats, name in [(SENT_FEATS, "FinBERT情感"),
                        (LLM_DIMS, "LLM 8维"),
                        (SENT_FEATS + LLM_DIMS, "组合(3+8)")]:
        m, _ = run_pipeline(tr, va, te, feats, "XGB")
        rows.append({"features": name, **m})
    # FinBERT + 非情感结构维度（消融 LLM 的情感维度，检验正交信息）
    m, _ = run_pipeline(tr, va, te, SENT_FEATS + STRUCTURAL_DIMS, "XGB")
    rows.append({"features": "FinBERT+非情感6维", **m})

    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "exp2_struct_vs_sentiment.csv", index=False)
    print("\n===== 实验 (ii) 结构化 vs 情感 (XGBoost) =====")
    print(out.round(4).to_string(index=False))

    # 分歧率：FinBERT vs LLM 情感方向
    disag = disagreement_rate(df)
    disag.to_csv(RESULTS / "exp2_disagreement.csv", index=False)
    print("\n----- FinBERT vs LLM 情感分歧率 -----")
    print(disag.round(4).to_string(index=False))
    return out, disag


def disagreement_rate(df):
    """FinBERT 情感二值化(正/非正) vs LLM sentiment_polarity，按事件类型分层。"""
    sub = df.dropna(subset=["event_type"])
    fin_pos = (sub["p_pos"] > sub["p_neg"]).astype(int)
    llm_pos = (sub["sentiment_polarity"] == "pos").astype(int)
    sub = sub.assign(fin_pos=fin_pos, llm_pos=llm_pos,
                     disagree=(fin_pos != llm_pos).astype(int))
    rows = []
    for ev, g in sub.groupby("event_type"):
        rows.append({"event_type": EVENT_CN.get(ev, ev), "n": len(g),
                     "disagreement": g["disagree"].mean()})
    total = {"event_type": "总体", "n": len(sub),
             "disagreement": sub["disagree"].mean()}
    return pd.DataFrame(rows + [total])


# ---------- 实验 (iii)：情感 + 每个结构维度组合 ----------
def exp3(df, split):
    tr, va, te = split
    base, _ = run_pipeline(tr, va, te, SENT_FEATS, "XGB")
    rows = []
    for dim in LLM_DIMS:
        m, _ = run_pipeline(tr, va, te, SENT_FEATS + [dim], "XGB")
        rows.append({"dimension": dim, "combined_f1": m["f1"],
                     "combined_auroc": m["auroc"],
                     "delta_f1_vs_sentiment": m["f1"] - base["f1"]})
    out = pd.DataFrame(rows).sort_values("delta_f1_vs_sentiment", ascending=False)
    out["sentiment_only_f1"] = base["f1"]
    out.to_csv(RESULTS / "exp3_each_dim_with_sentiment.csv", index=False)
    print("\n===== 实验 (iii) 情感 + 每个结构维度 =====")
    print(out.round(4).to_string(index=False))
    return out


# ---------- 逐维消融----------
def ablation(df, split):
    tr, va, te = split
    full, _ = run_pipeline(tr, va, te, SENT_FEATS + LLM_DIMS, "XGB")
    rows = []
    for dim in LLM_DIMS:
        feats = SENT_FEATS + [d for d in LLM_DIMS if d != dim]
        m, _ = run_pipeline(tr, va, te, feats, "XGB")
        rows.append({"removed": dim, "f1": m["f1"],
                     "delta_f1": full["f1"] - m["f1"]})
    out = pd.DataFrame(rows).sort_values("delta_f1", ascending=False)
    out["full_f1"] = full["f1"]
    out.to_csv(RESULTS / "ablation_leave_one_out.csv", index=False)
    print("\n===== 逐维消融（删除该维度后 F1 变化）=====")
    print(out.round(4).to_string(index=False))
    return out


# ---------- 特征重要性（XGBoost gain）----------
def feature_importance(df, split):
    tr, va, te = split
    enc = build_encoders(tr, SENT_FEATS + LLM_DIMS, "int")
    X_tr = apply_encoders(tr, SENT_FEATS + LLM_DIMS, "int", enc)
    X_te = apply_encoders(te, SENT_FEATS + LLM_DIMS, "int", enc)
    model = make_xgb().fit(X_tr, tr["y_1d"])
    imp = pd.Series(model.feature_importances_, index=X_tr.columns)
    # 归并到维度级（categorical 整数编码是单列，one-hot 维度合并）
    dim_imp = {}
    for d in set(SENT_FEATS) | set(LLM_DIMS):
        cols = [c for c in imp.index if c == d or str(c).startswith(f"{d}=")]
        dim_imp[d] = imp[cols].sum()
    out = pd.DataFrame(sorted(dim_imp.items(), key=lambda x: -x[1]),
                       columns=["dimension", "importance"])
    out["importance_pct"] = out["importance"] / out["importance"].sum() * 100
    out.to_csv(RESULTS / "feature_importance.csv", index=False)
    print("\n===== 特征重要性（XGBoost gain）=====")
    print(out.round(4).to_string(index=False))
    return out


# ---------- 部分依赖图----------
def pdp_plot(df, split):
    tr, va, te = split
    enc = build_encoders(tr, ["sentiment"], "int")
    X_tr = apply_encoders(tr, ["sentiment"], "int", enc)
    X_te = apply_encoders(te, ["sentiment"], "int", enc)
    model = make_xgb().fit(X_tr, tr["y_1d"])
    pdp = partial_dependence(model, X_te, [0], grid_resolution=50)
    grid = pdp.get("grid_values", pdp.get("values"))[0]   # sklearn 1.9 改名
    avg = pdp["average"][0]
    plt.figure(figsize=(7, 4))
    plt.plot(grid, avg)
    plt.axhline(0.5, color="gray", ls="--", lw=0.8, label="随机水平 0.5")
    plt.xlabel("情感分 p+ − p−")
    plt.ylabel("预测上涨概率")
    plt.title("部分依赖图：情感分 → 上涨概率（XGBoost）")
    plt.legend()
    plt.tight_layout()
    p = RESULTS / "pdp_sentiment.png"
    plt.savefig(p, dpi=150)
    print(f"\n[fig] 部分依赖图已保存: {p}")


# ---------- 时间切分 vs 随机切分----------
def split_comparison(df):
    rows = []
    for feats in [SENT_FEATS, LLM_DIMS, SENT_FEATS + LLM_DIMS]:
        tr, va, te = split_time(df)
        m_time, _ = run_pipeline(tr, va, te, feats, "XGB")
        tr_r, va_r, te_r = split_random(df)
        m_rand, _ = run_pipeline(tr_r, va_r, te_r, feats, "XGB")
        rows.append({"features": "+".join(feats),
                     "time_F1": m_time["f1"], "time_AUROC": m_time["auroc"],
                     "random_F1": m_rand["f1"], "random_AUROC": m_rand["auroc"]})
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "time_vs_random_split.csv", index=False)
    print("\n===== 时间切分 vs 随机切分（XGBoost）=====")
    print(out.round(4).to_string(index=False))
    return out


# ---------- 按事件类型分组 F1 ----------
def per_event(df, split):
    tr, va, te = split
    rows = []
    for ev, g in te.groupby("event_type"):
        if len(g) < 30:
            continue
        enc = build_encoders(tr, SENT_FEATS + LLM_DIMS, "int")
        X_tr = apply_encoders(tr, SENT_FEATS + LLM_DIMS, "int", enc)
        X_te = apply_encoders(g, SENT_FEATS + LLM_DIMS, "int", enc)
        model = make_xgb().fit(X_tr, tr["y_1d"])
        prob = model.predict_proba(X_te)[:, 1]
        m = metrics(g["y_1d"].values, prob)
        rows.append({"event_type": EVENT_CN.get(ev, ev), "n": len(g), **m})
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "per_event_type.csv", index=False)
    print("\n===== 按事件类型分组 F1（组合特征）=====")
    print(out.round(4).to_string(index=False))
    return out


def multi_horizon(df):
    """1/3/5 日标签的核心对比（XGBoost）。"""
    rows = []
    for lab, name in [("y_1d", "1日"), ("y_3d", "3日"), ("y_5d", "5日")]:
        tr, va, te = split_time(df)
        for feats, fname in [(SENT_FEATS, "FinBERT"),
                             (LLM_DIMS, "LLM8维"),
                             (SENT_FEATS + LLM_DIMS, "组合"),
                             (SENT_FEATS + ["event_type"], "情感+事件类型")]:
            m, _ = run_pipeline(tr, va, te, feats, "XGB", label_col=lab)
            rows.append({"horizon": name, "features": fname,
                         "f1": m["f1"], "auroc": m["auroc"], "ic": m["ic"]})
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "multi_horizon.csv", index=False)
    print("\n===== 改进4：多时间跨度（1/3/5 日标签）=====")
    print(out.round(4).to_string(index=False))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="all", help="i / ii / iii / ablation / multi / all")
    args = ap.parse_args()

    df = load_features()
    print(f"[data] 特征矩阵 {len(df)} 条, 股票 {df.Stock_symbol.nunique()} 只")
    df["sentiment"] = df["p_pos"] - df["p_neg"]
    split = split_time(df)

    if args.exp in ("all", "i"):
        exp1(df)
    if args.exp in ("all", "ii"):
        exp2(df, split)
    if args.exp in ("all", "iii"):
        exp3(df, split)
    if args.exp in ("all", "ablation"):
        ablation(df, split)
        feature_importance(df, split)
    if args.exp in ("all", "i"):
        pdp_plot(df, split)
    if args.exp in ("all", "multi"):
        multi_horizon(df)
    if args.exp == "all":
        split_comparison(df)
        per_event(df, split)


if __name__ == "__main__":
    main()
