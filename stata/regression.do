* 财经新闻多维语义信息与股票收益 —— 指标回归（Stata 18）
* 数据：stata/regression_data.csv（由 src/modeling/regression.py 导出）
* 设定：公司 + 季度固定效应，标准误按公司聚类

clear all
set more off
capture log close
log using "stata/regression_stata.log", replace text

import delimited "stata/regression_data.csv", clear

* 面板设定（import delimited 会把变量名转为小写）
encode stock_symbol, gen(company_id)
xtset company_id qnum

* 主回归：营收增速 ~ FinBERT 负面情感强度
xtreg y_rev_growth x_neg_intensity i.qnum, fe vce(cluster company_id)

* 稳健性 1：换 x 定义（FinBERT 负面占优比例）
xtreg y_rev_growth x_neg_ratio i.qnum, fe vce(cluster company_id)

* 稳健性 2：换 x 定义（LLM 政策/宏观事件占比）
xtreg y_rev_growth x_llm_neg i.qnum, fe vce(cluster company_id)

* 稳健性 3：x 滞后一期（FinBERT 负面情感强度）
gen x_neg_lag = L.x_neg_intensity
xtreg y_rev_growth x_neg_lag i.qnum, fe vce(cluster company_id)

* 结束日志
log close
