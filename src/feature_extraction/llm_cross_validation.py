"""模块二 · 提取质量交叉验证

主提取用 DeepSeek（deepseek-chat，批量）；此处用**独立厂商阿里通义千问**
（qwen-plus）在随机样本上重新提取同一 8 维，计算两模型逐维一致率与
Cohen's kappa，验证批量提取的可靠性。两个模型来自不同厂商，验证更具独立性；
以第二 LLM 替代人工标注的局限性在实验报告中说明。

用法:
    python src/feature_extraction/llm_cross_validation.py --n 500
"""
import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI
from sklearn.metrics import cohen_kappa_score
from tqdm import tqdm

load_dotenv()

ROOT = Path(__file__).resolve().parents[2]
FEATURES = ROOT / "data" / "features"
RESULTS = ROOT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

MODEL_CROSS = os.getenv("QWEN_MODEL", "qwen-plus")          # 第二厂商（阿里）
CROSS_BASE = os.getenv("QWEN_BASE_URL",
                       "https://dashscope.aliyuncs.com/compatible-mode/v1")
CROSS_KEY = os.getenv("QWEN_API_KEY", "")
MAIN_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")   # 主提取（DeepSeek）
MAX_TOKENS = 800

# 与 llm_dimensions.py 保持一致的 prompt
SYSTEM_PROMPT = (
    "你是一位金融新闻分析师。请阅读新闻，判断它对该公司股票价格的影响，"
    "并严格按 JSON 输出以下字段：\n"
    '{\n'
    '  "sentiment_polarity": "pos|neg|neu",\n'
    '  "sentiment_intensity": 0.0-1.0,\n'
    '  "event_type": "earnings|merger|policy|product|mgmt|macro|other",\n'
    '  "impact_subject": "company|industry|macro",\n'
    '  "time_horizon": "short|medium|long",\n'
    '  "confidence": "high|medium|low",\n'
    '  "quantitative": "numeric|qualitative",\n'
    '  "novelty": "new|follow_up|repeat",\n'
    '  "reason": "一句话说明判断依据"\n'
    '}\n'
    "要求：只输出 JSON，不要额外解释；所有类别必须从给定选项中选择。"
)

CAT_DIMS = ["sentiment_polarity", "event_type", "impact_subject",
            "time_horizon", "confidence", "quantitative", "novelty"]
NUM_DIMS = ["sentiment_intensity"]


def extract_one(client, text, model, retries=2):
    for attempt in range(retries):
        try:
            r = client.chat.completions.create(
                model=model,
                messages=[{"role": "system", "content": SYSTEM_PROMPT},
                          {"role": "user", "content": (text or "")[:2000]}],
                response_format={"type": "json_object"},
                max_tokens=MAX_TOKENS, temperature=0.1,
            )
            d = json.loads(r.choices[0].message.content)
            if isinstance(d, dict):
                return d
        except Exception:
            time.sleep(1.5 * (attempt + 1))
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=500, help="交叉验证样本量")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    llm = pd.read_parquet(FEATURES / "llm_features.parquet")
    sample = pd.read_parquet(ROOT / "data" / "paper_sample_text.parquet")
    sample = sample[["Stock_symbol", "Url", "Article"]]  # Article_title 取自 llm
    m = sample.merge(llm, on=["Stock_symbol", "Url"], how="inner")
    m = m.sample(n=min(args.n, len(m)), random_state=42).reset_index(drop=True)
    print(f"[cv] 交叉验证样本 {len(m)} 条 (主模型={MAIN_MODEL}, 交叉={MODEL_CROSS})")

    if not CROSS_KEY:
        raise SystemExit("[cv] 缺少 QWEN_API_KEY，请在 .env 配置第二品牌 API")
    client = OpenAI(api_key=CROSS_KEY, base_url=CROSS_BASE)
    text = m["Article"].fillna(m["Article_title"]).tolist()
    results = {}
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(extract_one, client, t, MODEL_CROSS): i
                for i, t in enumerate(text)}
        for f in tqdm(as_completed(futs), total=len(futs), desc="交叉验证提取"):
            idx = futs[f]
            d = f.result()
            if d:
                results[idx] = d
    print(f"[cv] 交叉提取成功 {len(results)}/{len(m)}")

    rows = []
    for dim in CAT_DIMS + NUM_DIMS:
        main_vals = m[dim].astype(str)
        cross_vals = pd.Series([(results[i].get(dim) if i in results else None)
                                for i in range(len(m))]).astype(str)
        valid = main_vals.notna() & (cross_vals != "None") & (cross_vals != "")
        y1, y2 = main_vals[valid], cross_vals[valid]
        if len(y1) < 30:
            continue
        if dim in NUM_DIMS:
            agree = 1 - (y1.astype(float) - y2.astype(float)).abs().mean()
            rows.append({"dimension": dim, "n": len(y1),
                         "agreement": agree, "kappa": float("nan"),
                         "metric": "平均绝对误差反向"})
        else:
            kappa = cohen_kappa_score(y1, y2)
            agree = (y1 == y2).mean()
            rows.append({"dimension": dim, "n": len(y1),
                         "agreement": agree, "kappa": kappa, "metric": "Cohen's kappa"})

    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "llm_cross_validation.csv", index=False)
    print("\n===== 双 LLM 交叉验证结果 =====")
    print(out.round(4).to_string(index=False))
    print(f"\n[note] 使用 {MODEL_CROSS} 替代人工标注，"
          f"kappa>=0.6 视为可接受。")


if __name__ == "__main__":
    main()
