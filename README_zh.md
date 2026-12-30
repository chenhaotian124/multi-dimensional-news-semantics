<div align="center">

<h1>财经新闻多维语义信息提取与股票收益预测</h1>
<h3>基于 FinBERT 与大语言模型八维结构化特征的实证研究</h3>

<p>
  <a href="report/report_zh.md">
    <img src="https://img.shields.io/badge/%E5%AE%8C%E6%95%B4%E5%AE%9E%E9%AA%8C%E6%8A%A5%E5%91%8A-report__zh.md-0F766E?style=flat-square&logo=readthedocs&logoColor=white" alt="完整实验报告" />
  </a>
  <a href="https://huggingface.co/datasets/Zihan1004/FNSPID">
    <img src="https://img.shields.io/badge/%E6%95%B0%E6%8D%AE%E9%9B%86-FNSPID_(KDD_2024)-1D4ED8?style=flat-square&logo=huggingface&logoColor=white" alt="FNSPID 数据集" />
  </a>
  <a href="https://arxiv.org/abs/2607.28496">
    <img src="https://img.shields.io/badge/%E5%AD%A6%E4%B9%A0%E5%8F%82%E8%80%83-arXiv:2607.28496-B91C1C?style=flat-square&logo=arxiv&logoColor=white" alt="原论文致谢" />
  </a>
  <a href="requirements.txt">
    <img src="https://img.shields.io/badge/Python-3.14_%7C_PyTorch_%7C_Stata_18-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 与 Stata" />
  </a>
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/%E5%BC%80%E6%BA%90%E5%8D%8F%E8%AE%AE-MIT-475569?style=flat-square" alt="MIT 开源协议" />
  </a>
</p>

<p>
  <a href="README.md">
    <img src="https://img.shields.io/badge/English-Switch-2563EB?style=flat-square&logo=googletranslate&logoColor=white" alt="English" />
  </a>
  <a href="README_zh.md">
    <img src="https://img.shields.io/badge/%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87-%E5%BD%93%E5%89%8D-1E293B?style=flat-square&logo=googletranslate&logoColor=white" alt="简体中文" />
  </a>
</p>

<p>
  <a href="#关键结论详见报告">关键结论</a> &middot;
  <a href="#精选可视化成果">可视化成果</a> &middot;
  <a href="#快速复现">快速复现</a> &middot;
  <a href="#项目结构">项目结构</a> &middot;
  <a href="#数据来源">数据来源</a>
</p>

</div>

---

> **非官方学习项目与免责声明**：本仓库是个人观摩学习论文 *Beyond Sentiment: Structured Information Extraction from Financial News*（Zhu et al., [`arXiv:2607.28496`](https://arxiv.org/abs/2607.28496)）后所做的**非官方独立学习与实证探索**。**本仓库作者与原论文作者没有任何关联、合作或授权关系，亦未联系过原论文作者。** 原始研究思想与学术贡献完全归属原论文作者；本仓库所有代码与实验分析均为出于学习目的独立从零编写，不包含或二次分发任何原论文受版权保护的内容或官方代码。

本项目围绕“财经新闻蕴含多个相互独立、超越单维情感的语义维度（事件类型、影响范围、时间跨度、语义置信度等），且这些维度可能具有独立于情感的预测价值”这一假设开展实证学习与检验。

受 **Beyond Sentiment: Structured Information Extraction from Financial News**（Zhu et al., `arXiv:2607.28496`）方法论启发，本项目独立实现了时间切分评估、八维 LLM 信息提取、逐维消融、非线性形态分析与多时间跨度检验。完整学习与实验记录见 [`report/report_zh.md`](report/report_zh.md)（英文版：[`report/report.md`](report/report.md)）。

---

## 关键结论（详见报告）

1. 情感对次日收益的预测力真实但极弱（$\text{AUROC} \approx 0.50$，符合有效市场假说），非线性模型（`XGBoost`）略优于线性（`LR`）；
2. LLM 结构化特征（`F1 = 0.556`）优于仅 FinBERT（`0.466`）；FinBERT 与 LLM 情感方向分歧率 `31.1%`，结构维度携带与情感正交的信息；
3. **事件类型是最重要的正交维度**：情感+事件类型 $\Delta F1 = +0.123$，逐维消融删除后 `F1` 下降 `0.141`；
4. 负面新闻强度与季度营收增速负相关（`Stata 18`，系数 `-0.32`），方向稳健但样本限制下不显著。

---

## 精选可视化成果

### FinBERT 情感 vs. LLM 结构化特征及逐维增量对比
![特征集对比与逐维增量](results/fig_feature_comparison.png)

### 逐维留一法消融实验（Leave-One-Out Ablation）
![逐维消融实验](results/fig_ablation_loo.png)

### 情感与次日收益的非线性形态（部分依赖图 PDP）
![情感部分依赖图](results/pdp_sentiment.png)

---

## 快速复现

```bash
pip install -r requirements.txt
cp .env.example .env      # 填入 DEEPSEEK_API_KEY 与 QWEN_API_KEY
# 数据预处理 → FinBERT → LLM 提取 → 实验 → 回归
python src/data_preprocessing/build_paper_sample.py
python src/data_preprocessing/enrich_text.py
python src/feature_extraction/finbert_sentiment.py
python src/feature_extraction/llm_dimensions.py --random --n 23958 --workers 16
python src/modeling/experiments.py
python src/modeling/regression.py
```

详细运行顺序与说明见 [`report/report_zh.md` §5](report/report_zh.md)。

---

## 项目结构

```text
multi-dimensional-news-semantics/
├── README.md                     # 英文说明文档
├── README_zh.md                  # 简体中文说明文档
├── LICENSE                       # MIT 开源协议
├── requirements.txt              # Python 依赖清单
├── .env.example                  # API 密钥配置模板
├── src/
│   ├── data_preprocessing/       # 模块一：数据预处理（抽样、对齐、标签、EDGAR）
│   ├── feature_extraction/       # 模块二：FinBERT 情感 + LLM 八维 + 双模型交叉验证
│   └── modeling/                 # 模块三：实验 (i)(ii)(iii) + 消融 + 回归
├── config/config.yaml            # 全局配置
├── results/                      # 结果表与图
├── report/
│   ├── report.md                 # 完整实验报告（英文版）
│   └── report_zh.md              # 完整实验报告（简体中文版）
├── stata/                        # Stata 18 回归（.do 脚本 + 数据 + 结果日志）
└── data/                         # 数据（不入 Git）
```

---

## 数据来源

- **FNSPID**（KDD 2024，`arXiv:2402.06698`）：HuggingFace [`Zihan1004/FNSPID`](https://huggingface.co/datasets/Zihan1004/FNSPID)。下载：
  ```bash
  export HF_ENDPOINT=https://hf-mirror.com
  ```
  原始数据不入库（存放于 `data/raw/FNSPID`，可在 `config/config.yaml` 中按本地路径调整）。
- **企业财务数据**：SEC EDGAR `companyfacts` 免费公开数据库（美国 SEC 官方，无需机构账号）。

---

## 环境

`Python 3.14` · `PyTorch 2.9.1+cu128`（RTX 5060）· `XGBoost` · `transformers` · `statsmodels` · `Stata 18`。GPU 非必需（FinBERT 可在 CPU 运行）。

---

## 致谢与协议说明

- **原论文致谢**：本项目仅为个人非官方学习实践，与原论文作者无任何关联；如需引用相关方法论思想，请直接查阅并引用原论文 Zhu et al., *Beyond Sentiment: Structured Information Extraction from Financial News*, `arXiv:2607.28496`。
- **数据来源致谢**：FNSPID（KDD 2024，`arXiv:2402.06698`）及 SEC EDGAR 公开财务数据。
- **说明**：`.env`、`data/`、缓存不入 Git；固定随机种子 `42`，代码可复现。
- **开源协议**：本仓库中独立编写的代码采用 [MIT License](LICENSE)。
