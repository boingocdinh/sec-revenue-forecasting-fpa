# Forecasting Next-Quarter Revenue for U.S. Public Companies Using SEC Filings and Random Forest Models

Independent master’s research project | University of Massachusetts Dartmouth | August 2026

An empirical study of next-quarter revenue predictability using SEC financial statements,
macroeconomic indicators, and machine learning. The study evaluates whether a pooled
Random Forest improves on simple forecasting benchmarks and how performance varies
with financial reporting quality. FP&A tools illustrate practical applications.

The project covers data extraction, fiscal-Q4 derivation, timing validation, feature
engineering, model evaluation, sensitivity testing, Excel variance analysis, and Power BI
company-level review.

---

## Research question

Can historical SEC revenue, company information, and a small group of economic indicators
forecast next-quarter revenue more accurately than simple rules such as repeating revenue
from the same quarter last year?

The final model is designed as a consistent starting point for FP&A review, budgeting,
resource planning, and variance analysis. It is not intended to replace business judgment.

---

## Final results: held-out 2025 test set

The final test contains **12,924 firm-quarter observations from 3,586 firms**. The model
was trained on earlier years, tuned on 2024, and evaluated on 2025 only after model
selection was complete.

| Metric | Seasonal baseline | Last-quarter baseline | Final Random Forest |
| --- | ---: | ---: | ---: |
| MAE | $191.94M | $171.85M | **$153.36M** |
| RMSE | $1,182.73M | $1,258.07M | **$1,018.51M** |
| Median absolute percentage error | 10.63% | 7.34% | **7.31%** |
| sMAPE | 25.1% | 18.9% | **18.2%** |
| Forecasts within ±10% of actual | 47.80% | **59.25%** | 58.78% |
| Forecasts within ±20% of actual | 70.62% | **76.91%** | 76.70% |
| Negative forecasts | 64 | 54 | **0** |

### Headline finding

The final log-growth Random Forest reduced 2025 MAE by **20.10%** compared with the
seasonal baseline and by **10.76%** compared with the last-quarter baseline,
with no negative forecasts. The last-quarter benchmark nevertheless achieved slightly
higher ±10% and ±20% hit rates. Nonnegative model forecasts are imposed by design.

MAE and RMSE are sensitive to large absolute errors, particularly among large firms. Median APE,
sMAPE, and within-range measures provide a complementary view across companies of
different sizes. Percentage-based metrics use only observations with positive actual
revenue.

---

## Data pipeline and timing control

The pipeline converts raw SEC filings into a timing-valid forecasting panel:

| Stage | Observations | Description |
| --- | ---: | --- |
| Direct SEC revenue panel | 67,094 | Firm-quarter revenue reported directly in SEC filings |
| Panel after fiscal-Q4 derivation | 84,108 | Adds Q4 when annual revenue and Q1-Q3 are available |
| Candidate modeling rows | 51,168 | Creates next-quarter targets and model features |
| Final timing-valid sample | **48,802** | Excludes 2,366 rows that failed the timing rule |

The final sample covers **4,528 firms** and contains no duplicate company-period rows or
missing targets.

The timing rule requires:

```text
filed_date < target_period_date
```

This prevents the model from using a filing that became available only after the target
quarter had already ended. It does not guarantee that every historical feature was
available at a fixed forecast origin or that all data vintages were contemporaneous.

The data construction harmonizes SEC XBRL revenue tags, selects consolidated USD
quarterly revenue records, derives fiscal Q4 where appropriate, and screens for
consecutive calendar-quarter targets and lag alignment. The timing screen excludes
4.62% of candidate rows; exclusions are not necessarily random.

### Chronological split

| Split | Target period | Observations | Firms |
| --- | --- | ---: | ---: |
| Training | 2022Q2-2023Q4 | 22,559 | 4,068 |
| Validation | 2024Q1-2024Q4 | 13,319 | 3,714 |
| Test | 2025Q1-2025Q4 | 12,924 | 3,586 |

---

## Modeling approach

The final model predicts proportional revenue movement rather than revenue dollars
directly:

```text
log_growth = log(next_quarter_revenue / current_quarter_revenue)
forecast = current_quarter_revenue × exp(predicted_log_growth)
```

This scale allows one model to learn from both small and large companies.

### Final model configuration

- Model: `RandomForestRegressor`
- Target: next-quarter log revenue growth (fit on 21,781 positive current/target revenue pairs)
- Model selection: three candidate tree/leaf configurations evaluated on 2024
- Missing feature values: training-only median imputation
- Features: 22 total
  - 7 revenue-history features
  - 6 macroeconomic features
  - 9 sector indicators
- Trees: 500
- Minimum samples per leaf: 20
- Random state: 0
- Fallback: seasonal forecast when current revenue is zero or negative
- Final safeguard: clip any remaining negative forecast to zero

The macroeconomic features are based on inflation, the federal funds rate,
unemployment, and their quarterly changes.

---

## Derived fiscal-Q4 sensitivity

Some annual filings report full-year revenue without a separate fourth-quarter value. In
those cases, fiscal Q4 is derived as:

```text
fiscal_Q4 = annual_revenue - Q1 - Q2 - Q3
```

Derived-Q4 observations account for **2,709 of 12,924 test rows, or 20.96%** of the 2025
test set.

| Current-quarter revenue source | Test rows | Final-model MAE | Improvement vs seasonal |
| --- | ---: | ---: | ---: |
| Directly reported SEC revenue | 10,215 | **$140.90M** | **27.38% better** |
| Derived fiscal Q4 | 2,709 | **$200.36M** | **8.83% worse** |

The overall improvement is therefore not uniform. Derived fiscal Q4 remains the clearest
weakness and should be flagged for review. A production workflow should consider a
Q4-specific model, seasonal override, or ensemble.

---

## Macro-feature ablation

A controlled ablation compared two models using the same training rows, test rows,
Random Forest settings, and fallback rule. The only difference was whether the six macro
features were included.

| Model version | MAE | Median APE | sMAPE | RMSE |
| --- | ---: | ---: | ---: | ---: |
| With macro features | **$153.36M** | **7.31%** | **18.2%** | $1,018.51M |
| Without macro features | $154.88M | 7.56% | 18.4% | **$1,007.50M** |

Macro features improved MAE by only **0.98%** and slightly improved typical percentage
errors, but they did not reduce the largest misses. The comparison indicates limited incremental value from these six macro features
under this model specification; it does not identify causal effects or prove that
macroeconomic information is generally unhelpful.

---

## Post-capstone robustness extension (December 2026)

A paired firm-cluster bootstrap resamples the 3,586 test firms with replacement,
retaining all observed quarters for each selected firm. Each of 10,000 replications
(seed 0) recalculates the observation-weighted MAE reduction using the saved 2025
predictions. Percentile intervals are computed from the 2.5th and 97.5th percentiles.

| Benchmark | MAE reduction | Exploratory 95% interval |
| --- | ---: | ---: |
| Seasonal naive | 20.10% | 11.62%–27.70% |
| Last-quarter naive | 10.76% | 6.25%–14.77% |

These results are a separate post-capstone extension, not part of the original
submitted report. The intervals condition on the fitted model and observed 2025
predictions; they do not incorporate retraining uncertainty, common shocks across
firms, or generalization to other years. They are not causal estimates or prediction
intervals for individual companies.

---

## Dashboard

![Revenue Forecast Dashboard](images/dashboard.png)

*Power BI supports company and quarter selection, forecast-versus-actual comparison, and
absolute percentage error review. Company examples are illustrative; headline metrics
come from the complete 2025 test set.*

---

## FP&A deliverables

- **Power BI dashboard:** full-test summary and company-level forecast review
- **Excel variance workbook:** forecast-versus-actual analysis and official metrics
- **Academic report:** data, methodology, safeguards, findings, and limitations
- **Presentation:** business question, pipeline, model results, sensitivity tests, and
  Power BI example
- **Model outputs:** final 2025 predictions, evaluation metrics, Q4 sensitivity results,
  and macro-ablation results

---

## Tools

| Tool | Use |
| --- | --- |
| Python: pandas, NumPy, scikit-learn | Data preparation, feature engineering, modeling, and evaluation |
| SQL: MySQL | Supplementary analysis of the processed panel: validation, aggregation, exact-quarter growth and baseline reconciliation |
| Power BI | Interactive company-level forecast and variance review |
| Excel | FP&A-style variance analysis and metric reporting |
| SEC Financial Statement Data Sets | Company financial-statement data |
| FRED | CPI, federal funds rate, and unemployment data |

---

## Repository structure

```text
.
├── README.md
├── requirements.txt
├── scripts/
│   ├── improved_revenue_forecast.py
│   └── 24_firm_cluster_bootstrap.py
├── sql/
│   └── revenue_forecasting_queries.sql
├── data/
│   └── sample/
│       └── sample_revenue_panel.csv
├── outputs/
│   ├── Revenue_Forecast_Variance_Analysis.xlsx
│   ├── log_growth_random_forest_metrics.csv
│   ├── log_growth_random_forest_predictions_test_2025.csv
│   ├── firm_cluster_bootstrap.csv
│   ├── derived_q4_counts_by_split.csv
│   ├── derived_q4_sensitivity_test_2025.csv
│   └── powerbi/
│       ├── powerbi_forecast_data.csv
│       └── powerbi_model_metrics.csv
├── reports/
│   └── NgocDinh_MSDS_Capstone_Report_Final_REVISED.docx
├── presentations/
│   └── NgocDinh_MSDS_Capstone_Presentation_FINAL_REVISED.pptx
└── images/
    └── dashboard.png
```

The tree highlights the intended principal deliverables after adding the post-capstone
extension; local execution outputs are written to `outputs/report_tables/`.

---

## How to run

### Python model

Install the documented dependencies with `python -m pip install -r requirements.txt`.
The original saved model used scikit-learn 1.5.1; the requirements file is not a complete
environment lockfile. Run from the repository root with the full processed CSV available.

```bash
python scripts/improved_revenue_forecast.py \
  --data data/processed/model_ready_sec_macro_2021_2025.csv
```

The script trains on the historical training period, uses 2024 for model selection,
evaluates the final model on 2025, and writes the prediction and metric outputs.

### Reproduce the bootstrap from saved predictions

```bash
python scripts/24_firm_cluster_bootstrap.py outputs/log_growth_random_forest_predictions_test_2025.csv --output outputs/firm_cluster_bootstrap.csv
```

If using freshly generated predictions, substitute the file under `outputs/report_tables/`.
This extension does not require the full processed dataset or the saved model.

### SQL workflow

The revised `sql/revenue_forecasting_queries.sql` is a supplementary MySQL 8 analysis of
the final processed panel, not an independent reconstruction of the raw SEC pipeline.
Create the new table and import the matching `revenue_panel_final_import.csv` before
running the checks and analytical queries. The analytical queries were checked using
SQLite; MySQL-specific import and execution have not been independently tested.

### Data note

The full **48,802-row timing-valid modeling panel** is not committed to this repository.
The demonstration sample in `data/sample/` is included so the repository structure and
data structure can be reviewed without publishing the full processed dataset. The sample
does not reproduce the official results or substitute for the full SQL import CSV.
The saved test predictions allow independent recalculation of evaluation metrics and
the bootstrap extension. Full raw SEC reconstruction requires the upstream data and
preparation scripts.

---

## Limitations

- This is a timing-screened historical evaluation, not a complete real-time backtest
  rebuilt from one fixed forecasting date.
- Filing availability was screened, but forecast lead times vary across observations;
  historical lag filing availability is not fully established.
- Minimum firm-history screening uses the observed panel, which may introduce sample
  selection based on information not known at earlier forecast dates.
- A single held-out test year limits evidence of generalization across economic regimes.
- FRED series may contain later revisions rather than the exact historical data vintage
  available at each forecast date.
- Derived fiscal Q4 introduces additional measurement and period-alignment risk.
- Rows with zero or negative current revenue require a seasonal fallback because log
  growth cannot be calculated normally.
- Dollar-error measures are influenced by the largest firms.
- Quarterly revenue forecasting is not the same as a 13-week cash-flow forecast.
- Power BI company examples illustrate the review process; they do not replace the full
  test-set evaluation.

---

## Conclusion and future work

The project answers the research question with a **qualified yes**. The final Random
Forest improved overall 2025 accuracy, produced economically sensible non-negative
forecasts, and supported company-level review through Power BI. However, performance was
not consistent across every reporting situation.

Future work should:

1. Test a Q4-specific model, seasonal override, or ensemble.
2. Rebuild the data from fixed forecast-origin dates using point-in-time data vintages.
3. Add prediction intervals around each forecast.
4. Evaluate industry-specific models.
5. Explore richer company information such as management guidance and filing text.

The final model should be viewed as a useful starting point for review rather than a
replacement for business judgment.
