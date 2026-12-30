<div align="center">

<h1>Multi-Dimensional News Semantics</h1>
<h3>Structured Financial News Extraction &amp; Stock Return Predictability</h3>

<p>
  <a href="report/report.md">
    <img src="https://img.shields.io/badge/Experiment_Report-report.md-0F766E?style=flat-square&logo=readthedocs&logoColor=white" alt="Experiment Report" />
  </a>
  <a href="https://huggingface.co/datasets/Zihan1004/FNSPID">
    <img src="https://img.shields.io/badge/Dataset-FNSPID_(KDD_2024)-1D4ED8?style=flat-square&logo=huggingface&logoColor=white" alt="FNSPID Dataset" />
  </a>
  <a href="https://arxiv.org/abs/2607.28496">
    <img src="https://img.shields.io/badge/Inspired_by-arXiv:2607.28496-B91C1C?style=flat-square&logo=arxiv&logoColor=white" alt="Original Paper Credit" />
  </a>
  <a href="requirements.txt">
    <img src="https://img.shields.io/badge/Python-3.14_%7C_PyTorch_%7C_Stata_18-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python & Stata" />
  </a>
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/License-MIT-475569?style=flat-square" alt="MIT License" />
  </a>
</p>

<p>
  <a href="README.md">
    <img src="https://img.shields.io/badge/English-Current-1E293B?style=flat-square&logo=googletranslate&logoColor=white" alt="English" />
  </a>
  <a href="README_zh.md">
    <img src="https://img.shields.io/badge/%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87-%E5%88%87%E6%8D%A2%E4%B8%AD%E6%96%87-2563EB?style=flat-square&logo=googletranslate&logoColor=white" alt="简体中文" />
  </a>
</p>

<p>
  <a href="#key-findings">Key Findings</a> &middot;
  <a href="#selected-visual-outputs">Visual Outputs</a> &middot;
  <a href="#quick-reproduction">Quick Reproduction</a> &middot;
  <a href="#repository-structure">Structure</a> &middot;
  <a href="#data-sources">Data Sources</a>
</p>

</div>

---

> **Unofficial Independent Study & Disclaimer**: This repository is a **personal learning project and unofficial empirical exploration** inspired by *Beyond Sentiment: Structured Information Extraction from Financial News* (Zhu et al., [`arXiv:2607.28496`](https://arxiv.org/abs/2607.28496)). **The author of this repository is NOT affiliated with, endorsed by, or in contact with the original paper's authors.** All credit for the original research idea belongs solely to the original authors; all code and analyses here were written independently from scratch for educational study, without redistributing any copyrighted paper content or official code.

This project explores the hypothesis that financial news carries multiple mutually independent semantic dimensions beyond scalar sentiment (such as event type, impact scope, time horizon, and semantic confidence), and examines whether these structured dimensions provide predictive value orthogonal to sentiment.

Motivated by the methodology of **Beyond Sentiment: Structured Information Extraction from Financial News** (Zhu et al., `arXiv:2607.28496`), this independent study implements and explores temporal train/test evaluation, an 8-dimensional LLM extraction pipeline, leave-one-out dimensional ablations, nonlinear shape analysis, and multi-horizon testing. See the full study notes and experimental report in [`report/report.md`](report/report.md).

---

## Key Findings

1. **Weak but real next-day sentiment signal**: Sentiment's predictive power for next-day stock returns is real yet very weak ($\text{AUROC} \approx 0.50$, consistent with the Efficient Market Hypothesis), with nonlinear models (`XGBoost`) slightly outperforming linear baselines (`Logistic Regression`).
2. **Structured LLM features outperform FinBERT-only**: LLM-extracted structured features (`F1 = 0.556`) outperform FinBERT sentiment alone (`0.466`). FinBERT and LLM sentiment disagree in direction on `31.1%` of samples, confirming that structured dimensions carry information orthogonal to scalar sentiment.
3. **Event type is the strongest orthogonal dimension**: Combining sentiment with event type yields $\Delta F1 = +0.123$, and removing event type in leave-one-out ablation causes `F1` to drop by `0.141`.
4. **Fundamental linkage**: Negative news intensity is negatively associated with quarterly revenue growth (`Stata 18`, coefficient `-0.32`); the direction is robust across specifications though statistically insignificant under sample size constraints.

---

## Selected Visual Outputs

### Sentiment vs. Structured LLM Features & Pairwise Dimensional Gains
![Feature Set Comparison and Dimensional Gains](results/fig_feature_comparison.png)

### Leave-One-Out Dimensional Ablation
![Leave-One-Out Dimensional Ablation](results/fig_ablation_loo.png)

### Nonlinear Sentiment–Return Shape (Partial Dependence Plot)
![Partial Dependence Plot of Sentiment](results/pdp_sentiment.png)

---

## Quick Reproduction

```bash
pip install -r requirements.txt
cp .env.example .env      # Fill in DEEPSEEK_API_KEY and QWEN_API_KEY

# Data Preprocessing -> FinBERT -> LLM Extraction -> Experiments -> Regression
python src/data_preprocessing/build_paper_sample.py
python src/data_preprocessing/enrich_text.py
python src/feature_extraction/finbert_sentiment.py
python src/feature_extraction/llm_dimensions.py --random --n 23958 --workers 16
python src/modeling/experiments.py
python src/modeling/regression.py
```

For detailed execution order and notes, see [`report/report.md` §5](report/report.md).

---

## Repository Structure

```text
multi-dimensional-news-semantics/
├── README.md                     # English README
├── README_zh.md                  # Simplified Chinese README
├── LICENSE                       # MIT License
├── requirements.txt              # Python dependencies
├── .env.example                  # API key template
├── src/
│   ├── data_preprocessing/       # Module 1: sampling, alignment, labeling, SEC EDGAR
│   ├── feature_extraction/       # Module 2: FinBERT sentiment + 8-dim LLM + dual-model CV
│   └── modeling/                 # Module 3: experiments (i)(ii)(iii) + ablations + regression
├── config/config.yaml            # Global configuration
├── results/                      # Result tables and figures
├── report/
│   ├── report.md                 # Full experimental report (English)
│   └── report_zh.md              # Full experimental report (Simplified Chinese)
├── stata/                        # Stata 18 regressions (.do script + data + log)
└── data/                         # Raw/processed data (excluded from Git)
```

---

## Data Sources

- **FNSPID** (KDD 2024, `arXiv:2402.06698`): HuggingFace [`Zihan1004/FNSPID`](https://huggingface.co/datasets/Zihan1004/FNSPID). For mirror downloads:
  ```bash
  export HF_ENDPOINT=https://hf-mirror.com
  ```
  Raw data is excluded from version control (place locally under `data/raw/FNSPID` or update `config/config.yaml`).
- **Corporate Financials**: SEC EDGAR `companyfacts` public database (free official US SEC source, no institutional subscription required).

---

## Environment

`Python 3.14` · `PyTorch 2.9.1+cu128` (RTX 5060) · `XGBoost` · `transformers` · `statsmodels` · `Stata 18`. GPU is optional (`FinBERT` can run on CPU).

---

## Attribution & License

- **Original Paper Credit**: If you find the underlying idea useful, please refer to and cite the original paper by Zhu et al., *Beyond Sentiment: Structured Information Extraction from Financial News*, `arXiv:2607.28496` (this repo is an unofficial personal study with no affiliation to the authors).
- **Dataset Credit**: FNSPID (KDD 2024, `arXiv:2402.06698`) and SEC EDGAR public filings.
- **Notes**: `.env`, `data/`, and caches are excluded from Git; fixed random seed `42` for reproducibility.
- **License**: The independently written code in this repository is released under the [MIT License](LICENSE).
