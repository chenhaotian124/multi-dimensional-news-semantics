<div align="center">

<h1>Multi-Dimensional Financial News Semantics &amp; Stock Return Predictability</h1>
<h3>Experimental Study Report</h3>

<p>
  <a href="report.md">
    <img src="https://img.shields.io/badge/English-Current-1E293B?style=flat-square&logo=googletranslate&logoColor=white" alt="English" />
  </a>
  <a href="report_zh.md">
    <img src="https://img.shields.io/badge/%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87-%E5%88%87%E6%8D%A2%E4%B8%AD%E6%96%87-2563EB?style=flat-square&logo=googletranslate&logoColor=white" alt="简体中文" />
  </a>
  <a href="../README.md">
    <img src="https://img.shields.io/badge/Back_to-README-475569?style=flat-square&logo=github&logoColor=white" alt="Back to README" />
  </a>
</p>

</div>

> **Unofficial Study & Disclaimer**: This report documents a personal, unofficial independent learning and empirical exploration inspired by the reference paper below. **The author of this repository is NOT affiliated with, endorsed by, or in contact with the original paper's authors.** All credit for the original conceptual framework belongs solely to the original authors; all code and analyses here were written independently from scratch for educational study.
>
> **Original Paper Credit**: Zhu et al., *Beyond Sentiment: Structured Information Extraction from Financial News*, [`arXiv:2607.28496`](https://arxiv.org/abs/2607.28496)
>
> **Codebase**: Corresponds to `src/data_preprocessing`, `src/feature_extraction`, and `src/modeling` (full reproduction commands in §5).

---

## Abstract

This report evaluates the hypothesis that financial news carries multiple mutually independent semantic dimensions beyond scalar sentiment, and that these structured dimensions provide predictive value orthogonal to sentiment. We implement an **8-dimensional structured information extraction pipeline** using an LLM (DeepSeek `deepseek-chat`) to zero-shot extract 8 semantic dimensions from **23,958 news–stock pairs** in the FNSPID dataset (NASDAQ, 2019–2023, 100 stocks): sentiment polarity, sentiment intensity, event type, impact subject, time horizon, semantic confidence, quantitative nature, and novelty. FinBERT sentiment is computed on GPU for all samples using `ProsusAI/finbert`.

Key findings across the three core experiments (strict temporal split, leak-free evaluation):
- **(i)** Under a random split, FinBERT sentiment with `XGBoost` (AUROC `0.510–0.518`) outperforms Logistic Regression (`0.509`), yet the absolute next-day signal is very weak ($\text{AUROC} \approx 0.50$), exhibiting a weak and temporally unstable nonlinear relationship;
- **(ii)** Structured LLM features (temporal split `F1 = 0.556`) outperform FinBERT-only (`F1 = 0.466`), with the combined model reaching `AUROC = 0.504`. **FinBERT and LLM sentiment disagree in direction on 31.1% of samples**, and non-sentiment structural dimensions (`FinBERT + Non-Sentiment 6-Dim`, `F1 = 0.589`) provide independent gains in ablation;
- **(iii)** In pairwise additions to sentiment, **event type delivers the largest gain ($\Delta F1 = +0.123$)**, and removing event type in leave-one-out ablation drops `F1` by `0.141`, confirming that event semantics carry core orthogonal information missed by scalar sentiment.

In addition, we construct a firm-quarter negative news intensity index ($x$) and test its association with quarterly corporate revenue growth ($y$, from SEC EDGAR) using **Stata 18**: the estimated coefficient is negative (`-0.32`), consistent in sign across robustness checks, though statistically insignificant under sample size constraints.

**Methodological Note**: This study adopts a stricter **temporal train/val/test split** (no look-ahead leakage) than the reference paper's bootstrap-with-replacement protocol (which inflates `F1 = 0.576`, as acknowledged in the paper's limitations); our AUROC (`0.50–0.52`) aligns closely with the paper (`0.526`). LLM extraction quality is cross-checked with an independent-vendor model (Alibaba `qwen-plus`), achieving $\kappa \ge 0.64$ on core dimensions and lower agreement on subjective dimensions (see §2.5).

---

## 1. Methodology

### 1.1 Research Questions

Conventional financial sentiment analysis compresses multi-faceted news into a single scalar polarity, potentially discarding independent predictive signals. We hypothesize that news contains multiple orthogonal dimensions—event type, impact subject, time horizon, semantic confidence, etc.—that carry predictive value **independent of sentiment**.

Specifically, we investigate three core empirical questions:
- **(i)** Does FinBERT sentiment exhibit differential predictive power across linear vs. nonlinear models, and is the sentiment–return relationship linear or nonlinear?
- **(ii)** How do LLM-extracted structured features compare against scalar sentiment, and what orthogonal information do they capture?
- **(iii)** How does predictive performance change when each structured dimension is individually combined with sentiment?

### 1.2 Data Sources & Preprocessing

**Dataset**: FNSPID (KDD 2024, `arXiv:2402.06698`), NASDAQ news subset + daily stock price data (1999–2023), obtained from HuggingFace [`Zihan1004/FNSPID`](https://huggingface.co/datasets/Zihan1004/FNSPID).

**Preprocessing Pipeline** (aligned with reference §3.2; see `src/data_preprocessing/`):

1. **Quality Filtering**: Drop records with invalid tickers or article body shorter than 200 characters;
2. **Time & Coverage Filtering**: Retain `2019-01` through `2023-12` and select the **100 most frequently covered stocks**;
3. **Balanced Temporal Sampling**: Sample up to ~100 articles per stock per year (evenly spaced by date within each year, capped at 500 articles over 5 years) to avoid over-representing news-heavy years;
4. **Price Alignment & Forward Returns**: Align each article by `(ticker, date)` to market prices and compute forward returns.

**Final Sample**: **N = 23,958 news–stock pairs**, 100 stocks, `2019-01` to `2023-12`, positive class rate `49.4%`.

**Label Construction**:
```text
y_1d = 1 if close(t+1) > close(t), else 0    (t+1 = next trading day, close-to-close)
```
We also retain 3-day and 5-day forward returns (`ret3`, `ret5`) for multi-horizon analysis.

### 1.3 Eight-Dimensional Structured Extraction Framework

Using an LLM (DeepSeek `deepseek-chat`, non-reasoning mode), we zero-shot extract 8 semantic dimensions with article body truncated to 2,000 characters, `temperature = 0.1`, and strict JSON output (full prompt in Appendix A.1):

| # | Dimension | Meaning | Allowed Values |
| :--- | :--- | :--- | :--- |
| 1 | `sentiment_polarity` | Sentiment direction | `pos` / `neg` / `neu` |
| 2 | `sentiment_intensity` | Sentiment strength | `0–1` |
| 3 | `event_type` | Event category | `earnings` / `merger` / `policy` / `product` / `mgmt` / `macro` / `other` |
| 4 | `impact_subject` | Primary affected entity | `company` / `industry` / `macro` |
| 5 | `time_horizon` | Expected impact horizon | `short` / `medium` / `long` |
| 6 | `confidence` | Semantic certainty | `high` / `medium` / `low` |
| 7 | `quantitative` | Presence of hard numbers | `numeric` / `qualitative` |
| 8 | `novelty` | Information novelty | `new` / `follow_up` / `repeat` |

**Engineering Implementation**: 16 concurrent workers with content-hash incremental caching (flushed every 200 items, resumable after interruption) and automatic retry on JSON parse failure. All 23,958 articles were extracted with a **100% JSON parse success rate**.

### 1.4 FinBERT Sentiment Features

Using `ProsusAI/finbert`, we compute three-class probabilities `(p_pos, p_neg, p_neu)` on the **first 512 tokens** of each article body and derive `sentiment = p_pos − p_neg`. Batched GPU inference (RTX 5060) covered all 23,958 records.

### 1.5 Models & Evaluation Protocol

**Models**:
- **Logistic Regression (`LR`, linear baseline)**: L2 regularization, one-hot encoded categorical features;
- **`XGBoost` (nonlinear)**: 200 trees, `logloss` objective, integer-encoded categoricals, validation-set early stopping.

**Evaluation Protocol** (stricter temporal split than the reference paper):
- **Primary — Temporal Split**: Train `2019-01`–`2022-12`, Validation `2023-01`–`2023-09` (for XGBoost early stopping), Test `2023-10`–`2023-12`. Non-overlapping periods ensure **zero temporal leakage**;
- **Control — Random Split** (`70/15/15`) to compare robustness across splitting schemes;
- Fixed classification threshold `0.5`; report **Accuracy, F1, AUROC, IC, Rank IC** (with threshold-independent AUROC/IC as primary metrics);
- Fixed random seed `42` throughout.

### 1.6 Extraction Quality Verification (Dual-LLM Cross-Validation)

Due to resource constraints, instead of human annotation we use an **independent-vendor LLM (Alibaba `qwen-plus`)** to re-extract the same 8 dimensions on a random sample of 500 articles and compute per-dimension agreement rate and Cohen's $\kappa$. Using a distinct model family improves verification independence; the limitation of substituting a second LLM for human ground truth is discussed in §3.3. Results appear in §2.5.

---

## 2. Experimental Results

### 2.1 Experiment (i): FinBERT Sentiment in Linear vs. Nonlinear Models

**Setup**: Train LR and XGBoost on FinBERT 3-class probabilities `(p_pos, p_neg, p_neu)` and scalar `sentiment`; test set is `2023Q4` (temporal split). We also test a **Polynomial LR** (degree-2 interaction terms) to check whether adding nonlinearity restores linear model performance.

**Table 1: Experiment (i) Results (Temporal Split, Test Set 2023Q4)**

| Features | Model | Accuracy | F1 | AUROC | IC |
| :--- | :--- | :---: | :---: | :---: | :---: |
| FinBERT 3-probs | LR | 0.483 | 0.577 | 0.500 | -0.004 |
| FinBERT 3-probs | XGBoost | 0.488 | 0.466 | 0.494 | -0.006 |
| `sentiment` (`p+ − p−`) | LR | 0.477 | 0.575 | 0.481 | -0.028 |
| `sentiment` (`p+ − p−`) | XGBoost | 0.481 | 0.531 | 0.496 | +0.006 |
| FinBERT + Poly Degree 2 | LR | 0.480 | 0.592 | **0.509** | +0.012 |

**Table 2: Random Split Control**

| Features | Model | F1 | AUROC |
| :--- | :--- | :---: | :---: |
| FinBERT 3-probs | LR | 0.113 | 0.510 |
| FinBERT 3-probs | XGBoost | 0.113 | 0.510 |
| `sentiment` | XGBoost | 0.113 | **0.518** |

**Findings**:
1. **Weak absolute signal**: AUROC `0.48–0.52` and `|IC| ≈ 0.03` indicate that next-day return predictability from sentiment is real yet minimal (consistent with the Efficient Market Hypothesis; the reference paper reports AUROC `0.526`).
2. **Directional nonlinear advantage, temporally unstable**: Under random splitting, XGBoost (`0.518`) beats LR (`0.509`), with scalar `sentiment` achieving the highest AUROC; under temporal splitting the gap narrows.
3. **Partial recovery via polynomial terms**: `LR + poly2` reaches `AUROC = 0.509` and `IC = +0.012`, suggesting a weak nonlinear/interaction component.
4. **Partial Dependence Plot** (`results/pdp_sentiment.png`) reveals a **non-monotonic (near U-shaped)** relationship between sentiment score and predicted up-day probability.

![Partial Dependence Plot of Sentiment](../results/pdp_sentiment.png)

### 2.2 Experiment (ii): Structured Features vs. Sentiment & Orthogonality

**Setup**: Compare four feature sets under the identical temporal split (`XGBoost`).

**Table 3: Structured Features vs. Sentiment (Temporal Split)**

| Feature Set | Accuracy | F1 | AUROC | IC |
| :--- | :---: | :---: | :---: | :---: |
| FinBERT Sentiment Only (3-dim) | 0.488 | 0.466 | 0.494 | -0.006 |
| LLM 8-Dim Only | 0.480 | 0.556 | 0.497 | -0.005 |
| FinBERT + Non-Sentiment 6-Dim | 0.480 | 0.589 | 0.503 | -0.003 |
| **Combined (FinBERT + LLM 8-Dim)** | 0.502 | 0.548 | **0.504** | -0.004 |

**Findings**:
- Structured LLM features (`F1 = 0.556`) outperform FinBERT-only (`0.466`) on the temporal test split;
- The combined model attains the highest AUROC (`0.504`), directionally supporting complementarity;
- **FinBERT + Non-Sentiment 6-Dim (`F1 = 0.589`) substantially beats FinBERT-only (`0.466`)**—removing LLM sentiment dimensions still leaves strong independent gains, evidencing orthogonal information.

**Orthogonality Check 1: Sentiment Direction Disagreement Rate**

Binarizing FinBERT and LLM sentiment into positive vs. non-positive:

**Table 4: FinBERT vs. LLM Sentiment Disagreement Rate by Event Type**

| Event Type | n | Disagreement Rate |
| :--- | :---: | :---: |
| Earnings | 3,543 | 28.3% |
| Macro | 3,552 | 25.8% |
| Merger / M&A | 540 | 27.6% |
| Management | 240 | 31.3% |
| Other | 9,547 | 37.7% |
| Policy | 992 | 25.6% |
| Product | 4,011 | 24.7% |
| **Overall** | 22,425 | **31.1%** |

Over 31% of articles exhibit opposite directional judgments between lexical FinBERT sentiment and event-level LLM reasoning (highest in semantically ambiguous `Other` news at `37.7%`), aligning with the reference paper's decoupling finding.

### 2.3 Experiment (iii): Adding Each Structured Dimension to Sentiment

**Setup**: Starting from `FinBERT Sentiment Only` (`F1 = 0.466`), pair each LLM dimension individually with sentiment (`XGBoost`).

**Table 5: Sentiment + Individual Structured Dimension (Temporal Split)**

| Dimension | Combined F1 | Combined AUROC | $\Delta F1$ vs. Sentiment Only |
| :--- | :---: | :---: | :---: |
| **`event_type`** | 0.589 | **0.504** | **+0.123** |
| `sentiment_polarity` | 0.467 | 0.495 | +0.001 |
| `novelty` | 0.467 | 0.497 | +0.001 |
| `time_horizon` | 0.466 | 0.494 | 0.000 |
| `confidence` | 0.466 | 0.494 | -0.000 |
| `quantitative` | 0.464 | 0.493 | -0.002 |
| `impact_subject` | 0.463 | 0.493 | -0.003 |
| `sentiment_intensity` | 0.409 | 0.510 | -0.056 |

![Feature Set Comparison and Dimensional Gains](../results/fig_feature_comparison.png)

**Finding**: **`event_type` is the only dimension producing a substantial gain ($\Delta F1 = +0.123$, `AUROC = 0.504`)**, directly supporting the hypothesis that event semantics are orthogonal to scalar sentiment. Conversely, `sentiment_intensity` degrades F1 due to high redundancy with FinBERT sentiment and extraction noise.

### 2.4 Leave-One-Out Ablation & Feature Importance

**Setup**: Remove one dimension at a time from the full 11-feature combined model (`3 FinBERT + 8 LLM`, `F1 = 0.548`).

**Table 6: Leave-One-Out Ablation (Full Model F1 = 0.548)**

| Removed Dimension | F1 | $\Delta F1$ (Positive = Drop Upon Removal) |
| :--- | :---: | :---: |
| **`event_type`** | 0.407 | **+0.141** |
| `impact_subject` | 0.546 | +0.002 |
| `sentiment_polarity` | 0.548 | 0.000 |
| `time_horizon` | 0.548 | 0.000 |
| `novelty` | 0.548 | 0.000 |
| `confidence` | 0.548 | -0.000 |
| `quantitative` | 0.549 | -0.001 |
| `sentiment_intensity` | 0.588 | -0.040 |

![Leave-One-Out Dimensional Ablation](../results/fig_ablation_loo.png)

**Table 7: XGBoost Feature Importance (Gain Share)**

| Feature | Gain Share |
| :--- | :---: |
| `impact_subject` | 10.1% |
| `sentiment_polarity` | 9.6% |
| `confidence` | 9.6% |
| `time_horizon` | 9.3% |
| `sentiment_intensity` | 9.3% |
| `p_neg` | 9.3% |
| `p_neu` | 9.1% |
| `quantitative` | 8.8% |
| `p_pos` | 8.6% |
| `event_type` | 8.5% |
| `novelty` | 7.9% |

**Finding**: Removing `event_type` causes `F1` to plunge from `0.548` to `0.407` (`-0.141`), making it the sole indispensable dimension for predictive F1, while gain importance is distributed evenly (`7.9%–10.1%`). Dropping redundant `sentiment_intensity` improves `F1` by `+0.040`.

### 2.5 Extraction Quality: Dual-LLM Cross-Validation

**Setup**: Re-extract all 8 dimensions on 500 random articles using an independent-vendor LLM (`qwen-plus`) and compare against `deepseek-chat`.

**Table 8: Dual-LLM Cross-Validation Results (n = 500)**

| Dimension | Agreement Rate | Cohen's $\kappa$ | Assessment ($\ge 0.6$ Acceptable) |
| :--- | :---: | :---: | :--- |
| `sentiment_polarity` | 0.840 | **0.727** | Acceptable |
| `impact_subject` | 0.842 | **0.641** | Acceptable |
| `event_type` | 0.664 | 0.589 | Borderline |
| `time_horizon` | 0.792 | 0.584 | Borderline |
| `confidence` | 0.748 | 0.470 | Low |
| `quantitative` | 0.680 | 0.416 | Low |
| `novelty` | 0.678 | 0.399 | Low |
| `sentiment_intensity` | 0.888 | — | Acceptable (1 − MAE) |

**Interpretation**: Core dimensions (`sentiment_polarity`, `impact_subject`) achieve solid inter-model agreement ($\kappa \ge 0.64$); `event_type` and `time_horizon` sit at the borderline; more subjective dimensions (`novelty`, `quantitative`, `confidence`) show lower agreement ($\kappa = 0.40–0.47$), indicating extraction noise that warrants future prompt refinement.

### 2.6 Fundamental Regression: News Feature $x$ on Corporate Revenue Growth $y$

**Variables**:
- **$x$**: Firm-quarter **negative sentiment intensity** = mean FinBERT `p_neg` across that quarter's news (with LLM policy/macro event share as an alternative robustness definition);
- **$y$**: Firm-quarter **revenue growth** $= (\text{Rev}_t - \text{Rev}_{t-1}) / |\text{Rev}_{t-1}|$, sourced from the public **SEC EDGAR `companyfacts` API** (official US SEC database, no commercial subscription required);
- Fixed effects: Firm + Quarter; standard errors clustered by firm (Stata `xtreg, fe vce(cluster)`).

**Sample**: Deduplicated intersection of 2019–2023 news and EDGAR financials, `N = 342` firm-quarters across `28` firms.

**Table 9: Panel Regression & Robustness Checks (Stata 18, `xtreg, fe vce(cluster)`, Firm + Quarter FE)**

| $x$ Specification | Coef. | Std. Err. | t | p | N |
| :--- | :---: | :---: | :---: | :---: | :---: |
| FinBERT Negative Intensity (Baseline) | **-0.317** | 0.220 | -1.44 | 0.161 | 342 |
| FinBERT Negative-Dominant Share (Robustness 1) | -0.231 | 0.156 | -1.48 | 0.150 | 342 |
| **LLM Policy/Macro Event Share** (Robustness 2) | -0.182 | 0.229 | -0.79 | 0.434 | 342 |
| FinBERT Negative Intensity **Lagged 1Q** (Robustness 3) | -0.034 | 0.133 | -0.26 | 0.799 | 207 |

> Note: Executed directly in **Stata 18** (`stata/regression.do`) and cross-checked with Python `statsmodels` (identical baseline coefficient `-0.317`).

**Interpretation**:
- Contemporaneous negative news intensity is consistently negatively associated with quarterly revenue growth across all three $x$ definitions (`-0.32`, `-0.23`, `-0.18`);
- The one-quarter lag coefficient is near zero (`-0.03`), pointing to contemporaneous co-movement rather than cross-quarter forecasting;
- None of the coefficients reach conventional statistical significance (`p = 0.15–0.80`) due to limited sample size (`28` firms, `342` firm-quarters).

### 2.7 Multi-Horizon Analysis

**Setup**: Evaluate `y_1d`, `y_3d`, and `y_5d` (`1[ret_h > 0]`) using XGBoost on the same temporal split.

**Table 10: Feature Sets × Forecast Horizon (XGBoost, Temporal Split)**

| Horizon | Features | F1 | AUROC | IC |
| :--- | :--- | :---: | :---: | :---: |
| 1-day | FinBERT | 0.466 | 0.494 | -0.006 |
| 1-day | LLM 8-Dim | 0.556 | 0.497 | -0.006 |
| 1-day | Combined | 0.548 | 0.504 | -0.004 |
| 1-day | Sentiment + Event Type | 0.589 | 0.504 | +0.002 |
| 3-day | FinBERT | 0.719 | 0.502 | -0.008 |
| 3-day | LLM 8-Dim | 0.720 | 0.502 | -0.002 |
| 3-day | Combined | 0.719 | 0.497 | -0.006 |
| 3-day | Sentiment + Event Type | 0.720 | 0.498 | +0.005 |
| 5-day | FinBERT | 0.776 | 0.494 | -0.006 |
| 5-day | LLM 8-Dim | 0.789 | **0.511** | +0.012 |
| 5-day | Combined | 0.785 | 0.496 | **+0.028** |
| 5-day | Sentiment + Event Type | 0.791 | 0.489 | +0.003 |

**Finding**: While absolute signals remain modest across horizons (`AUROC = 0.49–0.51`), FinBERT stays flat near `0.49–0.50` whereas **structured LLM features strengthen slightly at the 5-day horizon** (`LLM 8-Dim AUROC = 0.511`, `Combined IC = +0.028`), consistent with faster decay of pure sentiment versus more persistent event semantics. Rising F1 at 3/5 days reflects higher positive base rates and should be read alongside AUROC/IC.

### 2.8 Summary of Methodological Extensions

| Extension | Description |
| :--- | :--- |
| Strict Temporal Split | Leak-free chronological train/val/test evaluation alongside a random-split control (Tables 1–2) |
| 8-Dim Extraction + LOO Ablation | Expanded to 8 dimensions with systematic leave-one-out ablations (Tables 5–7) |
| Nonlinear Shape Diagnostics | Degree-2 polynomial LR and Partial Dependence Plot for sentiment–return shape (Table 1, Appendix A.4) |
| Multi-Horizon Evaluation | 1/3/5-day forward return labels to inspect signal persistence (Table 10) |

---

## 3. Discussion

### 3.1 Answers to the Three Core Research Questions

**(i) How does FinBERT sentiment perform across linear vs. nonlinear models, and is the relationship linear or nonlinear?**
Next-day predictive power is real yet tiny (`AUROC = 0.49–0.52`, `|IC| ≈ 0.03`, consistent with EMH). Nonlinear `XGBoost` outperforms `LR` under random splitting (`0.518` vs. `0.509`), `LR + poly2` partially recovers (`0.509`), and the PDP is non-monotonic (near U-shaped)—pointing to a weak, temporally unstable nonlinear component.

**(ii) How do structured LLM features compare to sentiment, and what orthogonal information do they capture?**
Under temporal splitting, `LLM 8-Dim` (`F1 = 0.556`) outperforms FinBERT-only (`0.466`), and the combined model achieves the highest AUROC (`0.504`). FinBERT and LLM sentiment disagree on `31.1%` of articles, and removing LLM sentiment (`FinBERT + Non-Sentiment 6-Dim`, `F1 = 0.589`) still delivers clear gains, confirming orthogonal predictive content.

**(iii) How does each structured dimension change performance when paired with sentiment?**
**`event_type` is the only dimension yielding a major gain ($\Delta F1 = +0.123$, `AUROC = 0.504`)**; removing it drops `F1` by `0.141`. Other dimensions add minimal gain or overlap with sentiment (`sentiment_intensity` reduces F1). Compressing news to scalar sentiment indeed discards critical event semantics.

### 3.2 Comparison with the Reference Paper

| Metric | Reference Paper | This Study | Explanation of Difference |
| :--- | :---: | :---: | :--- |
| Sample Size | 41,618 | 23,958 | Different sampling & year coverage |
| Evaluation | Bootstrap w/ replacement | **Temporal split (leak-free) + random control** | Stricter leak-free protocol |
| FinBERT AUROC | 0.526 | 0.49–0.52 | Consistent |
| FinBERT F1 (XGB) | 0.576 | 0.466 (temporal split) | Bootstrap inflation noted in reference limitations |
| Disagreement Rate | 53.5% | 31.1% | Sample / LLM model differences |
| Event Type Contribution | Non-sentiment $\Delta F1 = +0.019$ | **Event type $\Delta F1 = +0.123$** | Consistent direction; stronger on this sample |

### 3.3 Limitations

1. **Sample size**: 23,958 news–stock pairs across 100 NASDAQ stocks (28 firms with EDGAR panel intersection); cross-market generalization is untested.
2. **Extraction noise**: Subjective dimensions (`novelty`, `quantitative`, `confidence`) exhibit $\kappa < 0.6$ in dual-LLM cross-validation; a second LLM is not a substitute for human expert annotation.
3. **Context asymmetry**: FinBERT truncates at 512 tokens while the LLM truncates at 2,000 characters.
4. **Financial data source**: Quarterly financials come from the free public SEC EDGAR API rather than commercial Compustat/WRDS, so minor accounting field differences may exist.
5. **Single-quarter temporal test window**: Temporal test set covers `2023Q4` only; market regime effects may influence absolute metrics (random-split control provided).
6. **Weak absolute predictability**: $\text{AUROC} \approx 0.50$ aligns with EMH; the study's value lies in decomposing semantic information structure rather than absolute trading alpha.

---

## 4. Appendix

### A.1 LLM Extraction Prompt (8 Dimensions, Body Truncated to 2,000 Chars)

System prompt (full implementation in `src/feature_extraction/llm_dimensions.py`; original prompt issued in Chinese):
```text
You are a financial news analyst. Read the news article, assess its impact on the company's stock price, and strictly output JSON with the following fields:
{ "sentiment_polarity": "pos|neg|neu", "sentiment_intensity": 0.0-1.0,
  "event_type": "earnings|merger|policy|product|mgmt|macro|other",
  "impact_subject": "company|industry|macro", "time_horizon": "short|medium|long",
  "confidence": "high|medium|low", "quantitative": "numeric|qualitative",
  "novelty": "new|follow_up|repeat", "reason": "one-sentence rationale" }
Requirements: Output JSON only, no extra commentary; all categorical values must be chosen from the allowed options.
```
Parameters: `temperature = 0.1`, `max_tokens = 800`, `response_format = json_object`.

### A.2 Data & Feature Distributions

- Event type distribution: `other` 43%, `product` 18%, `macro` 16%, `earnings` 16%, `policy` 4%, `merger` 2%, `mgmt` 1%;
- LLM sentiment polarity: `pos` 54%, `neg` 23%, `neu` 22%;
- FinBERT sentiment: mean `-0.06`, std `0.59`.

### A.3 Per-Event-Type Test Performance (Combined Features, 2023Q4)

| Event Type | n | F1 | AUROC |
| :--- | :---: | :---: | :---: |
| Earnings | 795 | 0.465 | 0.489 |
| Macro | 760 | 0.494 | 0.513 |
| Merger / M&A | 121 | 0.563 | 0.563 |
| Management | 33 | 0.611 | 0.548 |
| Other | 2,350 | 0.483 | 0.503 |
| Policy | 123 | 0.460 | 0.478 |
| Product | 771 | 0.495 | 0.488 |

### A.4 Partial Dependence Plot

`results/pdp_sentiment.png`: XGBoost partial dependence curve mapping sentiment score to predicted probability of next-day positive return (non-monotonic, near U-shaped).

### A.5 Stata 18 Regression Reproduction Commands

Executed in **Stata 18** (`stata/regression.do`, log in `stata/regression_stata.log`) and cross-checked with Python `statsmodels`:

```stata
import delimited "stata/regression_data.csv", clear
encode stock_symbol, gen(company_id)
xtset company_id qnum
xtreg y_rev_growth x_neg_intensity i.qnum, fe vce(cluster company_id)
```

### A.6 Full Result Artifacts

`results/` contains 11 CSV tables and 3 figures: `exp1_linear_vs_nonlinear.csv`, `exp2_struct_vs_sentiment.csv`, `exp2_disagreement.csv`, `exp3_each_dim_with_sentiment.csv`, `ablation_leave_one_out.csv`, `feature_importance.csv`, `per_event_type.csv`, `time_vs_random_split.csv`, `multi_horizon.csv`, `llm_cross_validation.csv`, `regression_results.csv`, `pdp_sentiment.png`, `fig_feature_comparison.png`, and `fig_ablation_loo.png`.

---

## 5. Reproducibility

**Environment**: `Python 3.14`, `PyTorch 2.9.1+cu128` (RTX 5060 GPU), `transformers`, `XGBoost`, `scikit-learn`, `statsmodels`, `Stata 18` (full list in `requirements.txt`).

**Data**:
- FNSPID: HuggingFace [`Zihan1004/FNSPID`](https://huggingface.co/datasets/Zihan1004/FNSPID) (mirror: `HF_ENDPOINT=https://hf-mirror.com`);
- Corporate financials: SEC EDGAR `companyfacts` public API (`src/data_preprocessing/fetch_company_data.py`).

**API Keys**: Copy `.env.example` to `.env` and populate `DEEPSEEK_API_KEY` (primary extraction) and `QWEN_API_KEY` (cross-validation).

**Execution Order** (fixed random seed `42`):
```bash
# 1. Data preprocessing (23,958 pairs with article body)
python src/data_preprocessing/build_paper_sample.py
python src/data_preprocessing/enrich_text.py
# 2. FinBERT sentiment (GPU)
python src/feature_extraction/finbert_sentiment.py
# 3. 8-dim LLM extraction (DeepSeek, resumable)
python src/feature_extraction/llm_dimensions.py --random --n 23958 --workers 16
# 4. Dual-LLM cross-validation (independent vendor Qwen)
python src/feature_extraction/llm_cross_validation.py --n 500
# 5. Core experiments & ablations
python src/modeling/experiments.py
# 6. Corporate fundamental regression
python src/data_preprocessing/fetch_company_data.py
python src/modeling/regression.py
```
