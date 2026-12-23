"""Reconstruct Model 4 features and audit generalization without changing its files."""
import os
os.environ.setdefault('OMP_NUM_THREADS', '2')

import json
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from model_5_virtual_do import ROOT, TIME, TEMP, DO, metrics


def dataset():
    raw = pd.read_csv(ROOT / 'data/processed/fwi_continuous_clean.csv', parse_dates=[TIME])
    hourly = (raw.set_index(TIME).groupby('pond_id')[[DO, 'pH', TEMP]]
              .resample('1h').mean().reset_index().dropna(subset=[DO, 'pH', TEMP])
              .sort_values(['pond_id', TIME]))
    hourly['future_DO'] = hourly.groupby('pond_id')[DO].shift(-1)
    hourly['future_time'] = hourly.groupby('pond_id')[TIME].shift(-1)
    forecast = hourly[(hourly['future_time'] - hourly[TIME]) == pd.Timedelta(hours=1)].copy()
    # Match the corrected notebook, which creates lags from forecast rows.
    for col in [DO, 'pH', TEMP]:
        for lag in (1, 2, 3):
            source = forecast[['pond_id', TIME, col]].copy()
            source[TIME] += pd.Timedelta(hours=lag)
            source = source.rename(columns={col: f'{col}_lag{lag}'})
            forecast = forecast.merge(source, on=['pond_id', TIME], how='left', validate='one_to_one')
    hour = forecast[TIME].dt.hour
    forecast['sin_hour'] = np.sin(2 * np.pi * hour / 24)
    forecast['cos_hour'] = np.cos(2 * np.pi * hour / 24)
    lags = [f'{col}_lag{lag}' for col in [DO, 'pH', TEMP] for lag in (1, 2, 3)]
    return forecast.dropna(subset=lags).sort_values(['pond_id', TIME]).reset_index(drop=True)


def main():
    data = dataset()
    reg = joblib.load(ROOT / 'models/do_forecasting_model_4.pkl')
    cls = joblib.load(ROOT / 'models/low_do_classifier_model_4.pkl')
    features = list(reg.feature_names_in_)
    original_train, original_test = [], []
    for _, group in data.groupby('pond_id'):
        cut = int(len(group) * 0.8)
        original_train.append(group.iloc[:cut])
        original_test.append(group.iloc[cut:])
    train, test = pd.concat(original_train), pd.concat(original_test)
    rows, classification = [], []
    for label, subset in [('original_train', train), ('original_test', test)]:
        x, y = subset[features], subset['future_DO']
        rows.append({'model': 'saved_model_4', 'split': label, **metrics(y, reg.predict(x))})
        rows.append({'model': 'persistence', 'split': label, **metrics(y, subset[DO])})
        truth = y < 2
        prob = cls.predict_proba(x)[:, list(cls.classes_).index(1)]
        pred = prob >= 0.5
        classification.append({'split': label, 'n': len(y), 'low_count': int(truth.sum()),
                               'accuracy': accuracy_score(truth, pred),
                               'precision': precision_score(truth, pred, zero_division=0),
                               'recall': recall_score(truth, pred, zero_division=0),
                               'f1': f1_score(truth, pred, zero_division=0),
                               'roc_auc': roc_auc_score(truth, prob) if truth.nunique() > 1 else None})
    # Retrain a fresh copy for an independent global time and pond split.
    ponds = np.array(sorted(data.pond_id.unique()))
    held = sorted(np.random.default_rng(42).choice(ponds, max(1, len(ponds)//4), replace=False).tolist())
    cutoff = data[TIME].min() + (data[TIME].max() - data[TIME].min()) * 0.8
    known = ~data.pond_id.isin(held)
    fit = data[known & (data['future_time'] < cutoff)]
    later = data[known & (data[TIME] >= cutoff)]
    unseen = data[~known & (data[TIME] >= cutoff)]
    if any(s.empty for s in [fit, later, unseen]):
        raise ValueError('An audit split is empty.')
    fresh = clone(reg).set_params(n_jobs=4)
    fresh.fit(fit[features], fit['future_DO'])
    for label, subset in [('fresh_train', fit), ('later_known_ponds', later), ('later_unseen_ponds', unseen)]:
        y = subset['future_DO']
        rows.append({'model': 'retrained_model_4', 'split': label, **metrics(y, fresh.predict(subset[features]))})
        rows.append({'model': 'persistence', 'split': label, **metrics(y, subset[DO])})
    pd.DataFrame(rows).to_csv(ROOT / 'reports/model_4_generalization_audit.csv', index=False)
    pd.DataFrame(classification).to_csv(ROOT / 'reports/model_4_classifier_audit.csv', index=False)
    (ROOT / 'reports/model_4_audit_split.json').write_text(json.dumps(
        {'cutoff': str(cutoff), 'held_out_ponds': held,
         'note': 'Fresh regressor trained on known ponds before cutoff. Saved model evaluated on reconstructed notebook split.'},
        indent=2), encoding='utf-8')
    print(pd.DataFrame(rows).to_string(index=False))
    print(pd.DataFrame(classification).to_string(index=False))


if __name__ == '__main__':
    main()
