"""模块二 · LLM 八维结构化信息提取（DeepSeek）

提取 8 个语义维度：
  sentiment_polarity | sentiment_intensity | event_type | impact_subject
  time_horizon | confidence | quantitative | novelty

工程要求：
  - 文本截断 2000 字符；temperature 0.1；JSON 解析失败重试 2 次
  - 按文本 hash 缓存，断点续跑
  - 并发调用（默认 8 线程），整体解析成功率目标 >= 98%

用法:
    python src/feature_extraction/llm_dimensions.py --limit 200            # 测试 200 条
    python src/feature_extraction/llm_dimensions.py --random --n 49875     # 全量
"""
import argparse
import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI
from tqdm import tqdm

load_dotenv()

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
FEATURE_DIR = DATA_DIR / "features"
FEATURE_DIR.mkdir(parents=True, exist_ok=True)

INPUT_PARQUET = DATA_DIR / "paper_sample_text.parquet"
OUTPUT_PARQUET = FEATURE_DIR / "llm_features.parquet"
CACHE_PARQUET = FEATURE_DIR / "llm_cache.parquet"

MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")
BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
MAX_TEXT_CHARS = 2000
MAX_TOKENS = 800
TEMPERATURE = 0.1

DIM_KEYS = ["sentiment_polarity", "sentiment_intensity", "event_type",
            "impact_subject", "time_horizon", "confidence", "quantitative", "novelty"]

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


def truncate(text: str, max_chars: int = MAX_TEXT_CHARS) -> str:
    return (text or "")[:max_chars]


def text_hash(text: str) -> str:
    return hashlib.md5((text or "").encode("utf-8")).hexdigest()


def extract_one(client: OpenAI, text: str, model: str, retries: int = 3):
    for attempt in range(retries):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": truncate(text)},
                ],
                response_format={"type": "json_object"},
                max_tokens=MAX_TOKENS,
                temperature=TEMPERATURE,
            )
            data = json.loads(resp.choices[0].message.content)
            if isinstance(data, dict):
                return data
        except Exception as e:
            if attempt == retries - 1:
                print(f"[warn] 提取失败: {e}")
            time.sleep(1.5 * (attempt + 1))
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=5000, help="提取条数")
    ap.add_argument("--limit", type=int, default=None, help="从头取 N 条（测试）")
    ap.add_argument("--random", action="store_true", help="随机抽样")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--model", type=str, default=MODEL)
    args = ap.parse_args()

    df = pd.read_parquet(INPUT_PARQUET)
    if args.limit:
        df = df.head(args.limit)
    elif args.random:
        df = df.sample(n=min(args.n, len(df)), random_state=42)
    else:
        df = df.head(args.n)
    print(f"[llm] 待提取 {len(df)} 条, model={args.model}")

    # 文本列：优先全文，其次摘要
    df["llm_text"] = df["Article"].fillna(df["Lsa_summary"].fillna(df["Article_title"]))
    df["hash"] = df["llm_text"].map(text_hash)

    # 断点续传：按文本 hash 跳过已提取
    existing = pd.DataFrame()
    if CACHE_PARQUET.exists():
        existing = pd.read_parquet(CACHE_PARQUET)
    done = set(existing["hash"]) if not existing.empty else set()
    todo = df[~df["hash"].isin(done)].copy()
    print(f"[llm] 已完成 {len(done)} 条, 剩余 {len(todo)} 条")

    client = OpenAI(api_key=os.environ["DEEPSEEK_API_KEY"], base_url=BASE_URL,
                    timeout=60.0, max_retries=2)

    # 增量落盘：每 CHECKPOINT 条写一次缓存，中断不丢进度（可续跑）
    CHECKPOINT = 200
    existing_rows = existing.to_dict("records")
    results, failed = [], 0

    def flush_cache():
        nonlocal existing_rows
        if not results:
            return
        existing_rows.extend(results)
        tmp = pd.DataFrame(existing_rows).drop_duplicates(
            subset=["hash"], keep="last")
        tmp.to_parquet(CACHE_PARQUET, index=False)
        print(f"\n[checkpoint] 已增量保存 {len(tmp)} 条 -> {CACHE_PARQUET}")

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futures = {ex.submit(extract_one, client, r.llm_text, args.model): idx
                   for idx, r in todo.iterrows()}
        with tqdm(total=len(futures), desc="LLM 提取") as pbar:
            for f in as_completed(futures):
                idx = futures[f]
                row = todo.loc[idx]
                dim = f.result()
                if dim:
                    rec = {"Stock_symbol": row.Stock_symbol, "Url": row.Url,
                           "news_date": row.news_date, "Article_title": row.Article_title,
                           "hash": row.hash}
                    for k in DIM_KEYS:
                        rec[k] = dim.get(k)
                    rec["reason"] = dim.get("reason", "")
                    results.append(rec)
                else:
                    failed += 1
                pbar.update(1)
                if len(results) % CHECKPOINT == 0:
                    flush_cache()
    flush_cache()  # 收尾保存

    if len(results):
        cached = pd.read_parquet(CACHE_PARQUET)
        out = cached[cached["hash"].isin(set(df["hash"]))]
        out = out.drop_duplicates(subset=["hash"], keep="last")
        out.to_parquet(OUTPUT_PARQUET, index=False)
        print(f"[save] {OUTPUT_PARQUET} ({len(out)} 条)")

    total_done = len(done) + len(results)
    print(f"[summary] 本次成功 {len(results)}, 失败 {failed}, 解析成功率 "
          f"{len(results)/(len(results)+failed)*100:.2f}% (本批次)")


if __name__ == "__main__":
    main()
