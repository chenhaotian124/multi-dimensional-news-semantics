"""② 特征提取：FinBERT 情感分数（本地 GPU/CPU 推理）。

对新闻标题计算 FinBERT 三分类情感，映射为连续情感分数:
    sentiment = P(positive) - P(negative)  ∈ [-1, 1]

用法:
    python features/finbert_sentiment.py             # 全量 core_with_text
    python features/finbert_sentiment.py --limit 1000
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from dotenv import load_dotenv
from transformers import AutoModelForSequenceClassification, AutoTokenizer

load_dotenv()

OUT_DIR = Path(__file__).resolve().parents[2] / "data"
FEATURE_DIR = OUT_DIR / "features"
FEATURE_DIR.mkdir(parents=True, exist_ok=True)
INPUT_PARQUET = OUT_DIR / "paper_sample_text.parquet"   # data_preprocessing/enrich_text.py 产物
OUTPUT_PARQUET = FEATURE_DIR / "finbert_sentiment.parquet"

MODEL_NAME = "ProsusAI/finbert"
BATCH_SIZE = 256
MAX_LEN = 512   # 论文做法：正文截断前 512 token


def finbert_scores(texts: list[str], device: str) -> tuple[np.ndarray, dict]:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME).to(device)
    model.eval()
    id2label = model.config.id2label  # e.g. {0:'positive',1:'negative',2:'neutral'}
    print(f"[finbert] label mapping: {id2label}")

    probs = []
    with torch.no_grad():
        for i in range(0, len(texts), BATCH_SIZE):
            batch = texts[i:i + BATCH_SIZE]
            enc = tokenizer(batch, padding=True, truncation=True,
                            max_length=MAX_LEN, return_tensors="pt").to(device)
            logits = model(**enc).logits.softmax(dim=-1).cpu().numpy()
            probs.append(logits)
    return np.vstack(probs), id2label


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--cpu", action="store_true", help="强制使用 CPU")
    args = ap.parse_args()

    device = ("cpu" if args.cpu else
              "cuda" if torch.cuda.is_available() else "cpu")
    print(f"[finbert] device = {device}")

    df = pd.read_parquet(INPUT_PARQUET)
    if args.limit:
        df = df.head(args.limit)
    texts = df["Article"].fillna(df["Article_title"]).tolist()
    print(f"[finbert] 对 {len(texts)} 条新闻正文计算情感(截断{MAX_LEN}token)")

    probs, id2label = finbert_scores(texts, device)

    # 按 id2label 找到 positive/negative 列索引（顺序可能不同）
    idx_pos = next(i for i, l in id2label.items() if l == "positive")
    idx_neg = next(i for i, l in id2label.items() if l == "negative")
    p_pos, p_neg = probs[:, idx_pos], probs[:, idx_neg]

    p_neu = probs[:, 3 - idx_pos - idx_neg]  # 三分类中剩余一类
    out = pd.DataFrame({
        "Stock_symbol": df["Stock_symbol"],
        "Url": df["Url"],
        "news_date": df["news_date"],
        "p_pos": p_pos,
        "p_neg": p_neg,
        "p_neu": p_neu,
        "sentiment": p_pos - p_neg,   # 论文的 p+−p− 单特征
    })
    out.to_parquet(OUTPUT_PARQUET, index=False)
    print(f"[save] {OUTPUT_PARQUET} ({len(out)} 条)")
    print(f"[stats] sentiment 均值={out.sentiment.mean():.4f} 标准差={out.sentiment.std():.4f}")


if __name__ == "__main__":
    main()
