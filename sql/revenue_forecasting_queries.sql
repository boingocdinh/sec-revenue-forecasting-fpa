-- Revenue Forecasting Project: SQL analysis layer (MySQL 8.0+)
-- Author: Boi Ngoc Dinh
-- Post-capstone reconciliation revision, December 2026.
-- Input: final timing-screened Python modeling panel (48,802 rows).
-- This is a supplementary SQL analysis of the processed SEC + FRED panel,
-- not an independent raw SEC extraction or point-in-time reconstruction.
-- Run section 1, import the matching SQL CSV into the EMPTY table using
-- MySQL Workbench Table Data Import Wizard, then run sections 2-7.
-- No DROP or DELETE statements; do not import twice into the same table.

-- 1. Schema
CREATE DATABASE IF NOT EXISTS revenue_forecasting;
USE revenue_forecasting;
CREATE TABLE IF NOT EXISTS revenue_panel_final (
    cik BIGINT NOT NULL,
    company_name VARCHAR(255),
    sic INT,
    period_date DATE NOT NULL,
    calendar_period VARCHAR(10),
    calendar_year INT,
    calendar_quarter INT,
    form VARCHAR(20),
    filed_date DATE NOT NULL,
    target_period_date DATE NOT NULL,
    revenue_usd DOUBLE NOT NULL,
    model_split VARCHAR(20),
    target_calendar_period VARCHAR(10),
    target_revenue_next_qtr DOUBLE NOT NULL,
    naive_forecast_next_qtr DOUBLE NOT NULL,
    seasonal_naive_forecast_next_qtr DOUBLE NOT NULL,
    is_derived_q4 INT,
    cpi DOUBLE,
    fed_funds_rate DOUBLE,
    unemployment_rate DOUBLE,
    PRIMARY KEY (cik, period_date)
);

-- 2. Sample and timing checks. Stop if results differ from expectations.
-- Expected: 48802 rows, 4528 firms, 0 invalid timing rows.
SELECT COUNT(*) AS total_rows, COUNT(DISTINCT cik) AS firms,
       SUM(CASE WHEN filed_date >= target_period_date THEN 1 ELSE 0 END) AS invalid_timing_rows
FROM revenue_panel_final;
-- Expected: training 22559, validation 13319, test 12924.
SELECT model_split, COUNT(*) AS rows_used, COUNT(DISTINCT cik) AS firms
FROM revenue_panel_final GROUP BY model_split ORDER BY model_split;
-- Expected: no rows (one company-calendar-quarter per row in final panel).
SELECT cik, calendar_year, calendar_quarter, COUNT(*) AS records
FROM revenue_panel_final GROUP BY cik, calendar_year, calendar_quarter HAVING COUNT(*) > 1;

-- 3. Positive current-revenue subset for descriptive growth analysis only.
-- Nonpositive revenue rows are retained in the official forecast evaluation.
SELECT * FROM revenue_panel_final
WHERE revenue_usd > 0 AND filed_date < target_period_date;

-- 4. Reporting-source coverage. No re-deduplication of the final panel.
SELECT model_split, is_derived_q4, COUNT(*) AS rows_used
FROM revenue_panel_final GROUP BY model_split, is_derived_q4
ORDER BY model_split, is_derived_q4;

-- 5. Descriptive positive-revenue aggregation by SIC and calendar quarter.
-- This describes the selected modeling panel, not all public companies.
SELECT sic, calendar_period, COUNT(DISTINCT cik) AS num_companies,
       ROUND(SUM(revenue_usd)/1000000, 2) AS total_revenue_mm,
       ROUND(AVG(revenue_usd)/1000000, 2) AS avg_revenue_mm
FROM revenue_panel_final WHERE revenue_usd > 0
GROUP BY sic, calendar_period ORDER BY calendar_period, total_revenue_mm DESC;

-- 6. Descriptive year-over-year growth: exact calendar-quarter match.
-- The final panel is incomplete; unavailable prior quarters are omitted.
-- This is not the original Python lag construction on the enhanced SEC panel.
SELECT curr.cik, curr.company_name, curr.calendar_period, curr.revenue_usd,
       prev.revenue_usd AS revenue_same_qtr_last_year,
       ROUND(100.0*(curr.revenue_usd-prev.revenue_usd)/NULLIF(prev.revenue_usd,0),2) AS yoy_growth_pct
FROM revenue_panel_final curr JOIN revenue_panel_final prev
 ON curr.cik=prev.cik AND curr.calendar_year=prev.calendar_year+1
 AND curr.calendar_quarter=prev.calendar_quarter
WHERE curr.revenue_usd>0 AND prev.revenue_usd>0
ORDER BY curr.cik,curr.calendar_period;

-- 7. Final baseline reconciliation: all timing-valid 2025 test rows.
-- Dollar MAE includes nonpositive actual revenue; no positive-only filter.
-- Expected: 12924 rows, 3586 firms, 12577 positive actuals,
-- seasonal MAE 191.94M, last-quarter MAE 171.85M.
-- Macro averages summarize FEATURE-quarter context, not target-quarter data.
SELECT target_calendar_period AS target_quarter, COUNT(*) AS num_forecasts,
       ROUND(AVG(ABS(seasonal_naive_forecast_next_qtr-target_revenue_next_qtr))/1000000,2) AS seasonal_mae_mm,
       ROUND(AVG(ABS(naive_forecast_next_qtr-target_revenue_next_qtr))/1000000,2) AS last_quarter_mae_mm,
       ROUND(AVG(cpi),2) AS avg_feature_cpi,
       ROUND(AVG(fed_funds_rate),2) AS avg_feature_fed_funds_rate
FROM revenue_panel_final WHERE model_split='test_2025' AND filed_date<target_period_date
GROUP BY target_calendar_period ORDER BY target_calendar_period;

SELECT COUNT(*) AS test_rows, COUNT(DISTINCT cik) AS test_firms,
       SUM(CASE WHEN target_revenue_next_qtr>0 THEN 1 ELSE 0 END) AS positive_actual_rows,
       ROUND(AVG(ABS(seasonal_naive_forecast_next_qtr-target_revenue_next_qtr))/1000000,2) AS seasonal_mae_mm,
       ROUND(AVG(ABS(naive_forecast_next_qtr-target_revenue_next_qtr))/1000000,2) AS last_quarter_mae_mm
FROM revenue_panel_final WHERE model_split='test_2025' AND filed_date<target_period_date;
