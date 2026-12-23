"""Study-inspired virtual DO estimation with leave-one-pond-out evaluation.

The target remains current DO. No measured DO or turbidity is used as input.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import json
import warnings
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import precision_score, recall_score
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from model_5_virtual_do import ROOT, TIME, TEMP, DO, make_features, metrics

LAGS = (15, 30, 45, 60)
BASE = ['pH', TEMP, 'sin_hour', 'cos_hour']
FEATURES = BASE + [f'{c}_{lag}m' for c in ('pH', TEMP) for lag in LAGS]
TREE_FEATURES = BASE + [f'{c}_{lag}m' for c in ('pH', TEMP) for lag in (15, 30, 60)]
OUT = ROOT / 'reports/model_5_study'


def load_data():
    d = pd.read_csv(ROOT / 'data/processed/fwi_continuous_clean.csv', parse_dates=[TIME])
    d = d.dropna(subset=[TIME, 'pond_id', 'pH', TEMP, DO])
    d = d.groupby(['pond_id', TIME], as_index=False)[['pH', TEMP, DO]].mean()
    d = d.sort_values(['pond_id', TIME]).reset_index(drop=True)
    x = make_features(d)
    for col in ('pH', TEMP):
        for lag in LAGS:
            x[f'{col}_{lag}m'] = np.nan
    d['volatility'] = np.nan
    for _, group in d.groupby('pond_id', sort=False):
        times = group[TIME].dt.as_unit('ns').astype('int64').to_numpy()
        delta = np.diff(times, prepend=times[0])
        change = group[DO].diff().abs().to_numpy(copy=True)
        change[(delta <= 0) | (delta > pd.Timedelta(minutes=20).value)] = np.nan
        d.loc[group.index, 'volatility'] = change
        for lag in LAGS:
            requested = times - pd.Timedelta(minutes=lag).value
            pos = np.searchsorted(times, requested, side='right') - 1
            safe = np.maximum(pos, 0)
            ok = (pos >= 0) & ((requested - times[safe]) <= pd.Timedelta(minutes=5).value)
            for col in ('pH', TEMP):
                x.loc[group.index[ok], f'{col}_{lag}m'] = group[col].to_numpy()[safe[ok]]
    mask = x[FEATURES].notna().all(axis=1)
    return d.loc[mask].reset_index(drop=True), x.loc[mask, FEATURES].reset_index(drop=True)


def mlp():
    # Adapt the paper's 64/32 ReLU architecture to the available inputs.
    net = MLPRegressor(hidden_layer_sizes=(64, 32), activation='relu', solver='adam',
                       batch_size=256, max_iter=100, alpha=0.01, random_state=42,
                       n_iter_no_change=15, tol=1e-4, early_stopping=False)
    return TransformedTargetRegressor(regressor=make_pipeline(StandardScaler(), net),
                                      transformer=StandardScaler())


def tree():
    return HistGradientBoostingRegressor(max_iter=200, max_leaf_nodes=15, min_samples_leaf=40,
                                          l2_regularization=5, random_state=42)


def score(label, pond, model, y, pred, volatility, threshold):
    rows = []
    low = np.asarray(y) < 2
    for regime, mask in [('all', np.ones(len(y), dtype=bool)),
                         ('stable', np.asarray(volatility) <= threshold),
                         ('volatile', np.asarray(volatility) > threshold)]:
        if not mask.any():
            continue
        yy, pp = np.asarray(y)[mask], np.asarray(pred)[mask]
        rows.append({'split': label, 'pond': pond, 'model': model, 'regime': regime,
                     **metrics(yy, pp), 'low_count': int(low[mask].sum()),
                     'low_precision': precision_score(yy < 2, pp < 2, zero_division=0),
                     'low_recall': recall_score(yy < 2, pp < 2, zero_division=0)})
    return rows


def run_fold(d, x, train, test, label, pond):
    if not train.any() or not test.any():
        return []
    threshold = float(d.loc[train, 'volatility'].quantile(0.75))
    y = d.loc[train, DO]
    results = []
    for name, model, cols in [('study_mlp', mlp(), FEATURES), ('boost_baseline', tree(), TREE_FEATURES)]:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', ConvergenceWarning)
            model.fit(x.loc[train, cols], y)
        pred = model.predict(x.loc[test, cols])
        results += score(label, pond, name, d.loc[test, DO], pred, d.loc[test, 'volatility'], threshold)
    results += score(label, pond, 'median_baseline', d.loc[test, DO],
                     np.full(test.sum(), float(y.median())), d.loc[test, 'volatility'], threshold)
    return results


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d, x = load_data()
    rows = []
    with threadpool_limits(limits=1):
        for i, pond in enumerate(sorted(d.pond_id.unique()), 1):
            test = d.pond_id == pond
            rows += run_fold(d, x, ~test, test, 'lopo', pond)
            pd.DataFrame(rows).to_csv(OUT / 'fold_metrics.csv', index=False)
            print(f'Completed pond {i}: {pond}', flush=True)
        cutoff = d[TIME].min() + (d[TIME].max() - d[TIME].min()) * 0.8
        rows += run_fold(d, x, d[TIME] < cutoff, d[TIME] >= cutoff, 'time_holdout', 'all')
        frame = pd.DataFrame(rows)
        frame.to_csv(OUT / 'fold_metrics.csv', index=False)
        summary = (frame[(frame.split == 'lopo') & (frame.regime == 'all')]
                   .groupby('model')[['MAE_mg_L', 'RMSE_mg_L', 'R2', 'low_recall']].mean())
        summary.to_csv(OUT / 'lopo_mean_metrics.csv')
        final = mlp()
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', ConvergenceWarning)
            final.fit(x[FEATURES], d[DO])
        joblib.dump({'model': final, 'features': FEATURES}, ROOT / 'models/virtual_do_model_5_study.joblib')
    metadata = {'source': 'Fish Welfare Initiative cleaned dataset', 'target': 'current DO',
                'features': FEATURES, 'time_cutoff': str(cutoff), 'rows': len(d),
                'study': 'https://doi.org/10.3390/app16136298',
                'adaptation': 'No DO or turbidity inputs. 15–60 minute lags at available sampling frequency.',
                'normalization': 'Fit scalers on training fold only; no held-out pond statistics.'}
    (OUT / 'metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print(summary.to_string())
    print(frame[(frame.split == 'time_holdout') & (frame.regime == 'all')].to_string(index=False))


if __name__ == '__main__':
    main()
