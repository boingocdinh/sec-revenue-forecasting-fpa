"""Post-capstone exploratory paired firm-cluster bootstrap of saved predictions."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('predictions', type=Path)
    parser.add_argument('--output', type=Path, default=Path('outputs/report_tables/firm_cluster_bootstrap.csv'))
    args = parser.parse_args()
    df = pd.read_csv(args.predictions, dtype={'cik': 'string'})
    cols = ['target_revenue_next_qtr', 'pred_improved', 'seasonal_naive_forecast_next_qtr', 'naive_forecast_next_qtr']
    assert len(df) == 12924 and df.cik.nunique() == 3586
    assert not df.duplicated(['cik', 'period_date']).any()
    assert df.cik.notna().all() and np.isfinite(df[cols].to_numpy(dtype=float)).all()
    assert df['forecast_timing_valid'].astype(str).str.lower().eq('true').all()
    assert df['model_split'].eq('test_2025').all()
    actual = df[cols[0]]
    errors = pd.DataFrame({'cik': df.cik, 'rf': (df[cols[1]]-actual).abs(), 'seasonal': (df[cols[2]]-actual).abs(), 'last_quarter': (df[cols[3]]-actual).abs()})
    sums = errors.groupby('cik', sort=True)[['rf','seasonal','last_quarter']].sum().to_numpy()
    rng = np.random.default_rng(0)
    boot = np.empty((10000, 2))
    for i in range(len(boot)):
        total = sums[rng.integers(0, len(sums), size=len(sums))].sum(axis=0)
        boot[i] = 100*(1-total[0]/total[1:])
    total = sums.sum(axis=0)
    bounds = np.quantile(boot, [0.025,0.975], axis=0)
    result = pd.DataFrame({'benchmark': ['seasonal','last_quarter'], 'mae_reduction_pct': 100*(1-total[0]/total[1:]), 'ci_lower_pct': bounds[0], 'ci_upper_pct': bounds[1], 'replications':len(boot), 'seed':0, 'firms':len(sums)})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output,index=False)
    print(result.to_string(index=False))

if __name__ == '__main__':
    main()
