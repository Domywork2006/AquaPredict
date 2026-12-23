"""Train and run a virtual DO sensor with causal pH/temperature history."""
from pathlib import Path
import json
from collections import deque

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import precision_score, recall_score, f1_score
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from model_5_virtual_do import ROOT, TIME, TEMP, DO, make_features, metrics

LAGS = (15, 30, 60)
BASE = ['pH', TEMP, 'sin_hour', 'cos_hour']
HISTORY = BASE + [f'{col}_{lag}m' for col in ('pH', TEMP) for lag in LAGS]
TOLERANCE = pd.Timedelta(minutes=5)
MODEL_PATH = ROOT / 'models/virtual_do_model_5_live.joblib'


def history_features(frame):
    """Match each lag to a reading at or before its requested time, within 5 min."""
    frame = frame.sort_values(['pond_id', TIME]).reset_index(drop=True)
    if frame.duplicated(['pond_id', TIME]).any():
        raise ValueError('Duplicate pond timestamps must be resolved first.')
    features = make_features(frame)
    for col in ('pH', TEMP):
        for lag in LAGS:
            features[f'{col}_{lag}m'] = np.nan
    for _, group in frame.groupby('pond_id', sort=False):
        times = group[TIME].dt.as_unit('ns').astype('int64').to_numpy()
        for lag in LAGS:
            requested = times - pd.Timedelta(minutes=lag).value
            pos = np.searchsorted(times, requested, side='right') - 1
            safe = np.maximum(pos, 0)
            ok = (pos >= 0) & ((requested - times[safe]) <= TOLERANCE.value)
            for col in ('pH', TEMP):
                values = group[col].to_numpy()
                features.loc[group.index[ok], f'{col}_{lag}m'] = values[safe[ok]]
    return frame, features[HISTORY]


def train():
    data = pd.read_csv(ROOT / 'data/processed/fwi_continuous_clean.csv', parse_dates=[TIME])
    data = data.dropna(subset=[TIME, 'pond_id', 'pH', TEMP, DO])
    # Multiple source readings sometimes share a pond and timestamp.
    data = data.groupby(['pond_id', TIME], as_index=False)[['pH', TEMP, DO]].mean()
    data, x = history_features(data)
    usable = x.notna().all(axis=1)
    ponds = np.array(sorted(data['pond_id'].unique()))
    held = sorted(np.random.default_rng(42).choice(ponds, size=max(1, len(ponds)//4), replace=False).tolist())
    start, end = data[TIME].min(), data[TIME].max()
    validation_start = start + (end - start) * 0.6
    test_start = start + (end - start) * 0.8
    known = ~data['pond_id'].isin(held)
    train_mask = usable & known & (data[TIME] < validation_start)
    valid_mask = usable & known & (data[TIME] >= validation_start) & (data[TIME] < test_start)
    dev_mask = usable & known & (data[TIME] < test_start)
    later = usable & known & (data[TIME] >= test_start)
    unseen = usable & ~known & (data[TIME] >= test_start)
    if not all(m.any() for m in (train_mask, valid_mask, dev_mask, later, unseen)):
        raise ValueError('Insufficient contiguous history for the requested splits.')
    candidates = {
        'ridge_history': (HISTORY, make_pipeline(StandardScaler(), Ridge(alpha=10))),
        'boost_history_small': (HISTORY, HistGradientBoostingRegressor(max_iter=200, max_leaf_nodes=15, min_samples_leaf=40, l2_regularization=5, random_state=42)),
        'boost_history_large': (HISTORY, HistGradientBoostingRegressor(max_iter=250, max_leaf_nodes=31, min_samples_leaf=40, l2_regularization=5, random_state=42)),
        'boost_current': (BASE, HistGradientBoostingRegressor(max_iter=200, max_leaf_nodes=15, min_samples_leaf=40, l2_regularization=5, random_state=42)),
        'forest_current': (BASE, RandomForestRegressor(n_estimators=100, max_depth=8, min_samples_leaf=20, n_jobs=-1, random_state=42)),
    }
    results = []
    for name, (cols, model) in candidates.items():
        model.fit(x.loc[train_mask, cols], data.loc[train_mask, DO])
        for label, mask in [('train', train_mask), ('validation', valid_mask)]:
            results.append({'model': name, 'split': label, **metrics(data.loc[mask, DO], model.predict(x.loc[mask, cols]))})
    chosen = min(candidates, key=lambda n: next(r['MAE_mg_L'] for r in results if r['model'] == n and r['split'] == 'validation'))
    cols, model = candidates[chosen]
    model.fit(x.loc[dev_mask, cols], data.loc[dev_mask, DO])
    # Warm-up fallback uses only current readings, trained on the same development rows.
    fallback = HistGradientBoostingRegressor(max_iter=200, max_leaf_nodes=15, min_samples_leaf=40, l2_regularization=5, random_state=42)
    fallback.fit(x.loc[dev_mask, BASE], data.loc[dev_mask, DO])
    old = joblib.load(ROOT / 'models/virtual_do_model_5.pkl')
    median = float(data.loc[dev_mask, DO].median())
    risk_results = []
    for label, mask in [('refit_train', dev_mask), ('later_known', later), ('later_unseen', unseen)]:
        y = data.loc[mask, DO]
        for name, pred in [(chosen, model.predict(x.loc[mask, cols])),
                           ('current_fallback', fallback.predict(x.loc[mask, BASE])),
                           ('previous_model_5', old.predict(x.loc[mask, BASE])),
                           ('median_baseline', np.full(len(y), median))]:
            results.append({'model': name, 'split': label, **metrics(y, pred)})
            actual_low, predicted_low = y.to_numpy() < 2, np.asarray(pred) < 2
            risk_results.append({'model': name, 'split': label, 'actual_low_count': int(actual_low.sum()),
                                 'precision': precision_score(actual_low, predicted_low, zero_division=0),
                                 'recall': recall_score(actual_low, predicted_low, zero_division=0),
                                 'f1': f1_score(actual_low, predicted_low, zero_division=0)})
    bundle = {'model': model, 'columns': cols, 'fallback': fallback, 'selected': chosen}
    joblib.dump(bundle, MODEL_PATH)
    pd.DataFrame(results).to_csv(ROOT / 'reports/model_5_live_metrics.csv', index=False)
    pd.DataFrame(risk_results).to_csv(ROOT / 'reports/model_5_low_do_checks.csv', index=False)
    metadata = {'selected': chosen, 'features': cols, 'held_ponds': held,
                'validation_start': str(validation_start), 'test_start': str(test_start),
                'history_coverage': float(usable.mean()), 'target': 'current measured DO',
                'training_ph_range': [float(data.loc[dev_mask, 'pH'].min()), float(data.loc[dev_mask, 'pH'].max())],
                'training_temperature_range': [float(data.loc[dev_mask, TEMP].min()), float(data.loc[dev_mask, TEMP].max())]}
    (ROOT / 'reports/model_5_live_metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print(json.dumps(metadata, indent=2))
    print(pd.DataFrame(results).to_string(index=False))


class LiveEstimator:
    """One instance per pond. Feed local timestamps in increasing order."""
    def __init__(self, path=MODEL_PATH):
        self.bundle = joblib.load(path)
        self.history = deque()
        self.ranges = json.loads((ROOT / 'reports/model_5_live_metadata.json').read_text(encoding='utf-8'))

    def predict(self, ph, temperature_c, timestamp):
        ph, temperature_c = float(ph), float(temperature_c)
        t = pd.Timestamp(timestamp)
        if pd.isna(t) or t.tzinfo is not None:
            raise ValueError('Use a valid local timestamp without a timezone offset.')
        if not np.isfinite(ph) or not 0 <= ph <= 14 or not np.isfinite(temperature_c):
            raise ValueError('Invalid pH or temperature.')
        if self.history and t <= self.history[-1][0]:
            raise ValueError('Timestamps must increase for each pond.')
        row = pd.DataFrame({TIME: [t], 'pH': [ph], TEMP: [temperature_c]})
        base = make_features(row)
        full = base.copy()
        complete = True
        for lag in LAGS:
            requested = t - pd.Timedelta(minutes=lag)
            match = next((r for r in reversed(self.history) if r[0] <= requested), None)
            if match is None or requested - match[0] > TOLERANCE:
                complete = False
            else:
                full[f'pH_{lag}m'] = match[1]
                full[f'{TEMP}_{lag}m'] = match[2]
        self.history.append((t, ph, temperature_c))
        while self.history and t - self.history[0][0] > pd.Timedelta(minutes=65):
            self.history.popleft()
        if complete or self.bundle['columns'] == BASE:
            value = self.bundle['model'].predict(full[self.bundle['columns']])[0]
            mode = 'selected_model'
        else:
            value = self.bundle['fallback'].predict(base[BASE])[0]
            mode = 'current_only_warmup_or_gap'
        pr = self.ranges['training_ph_range']
        tr = self.ranges['training_temperature_range']
        outside = not (pr[0] <= ph <= pr[1] and tr[0] <= temperature_c <= tr[1])
        return {'timestamp': str(t), 'estimated_do_mg_l': float(value), 'mode': mode,
                'outside_training_range': outside, 'measured_do': False}


if __name__ == '__main__':
    train()
