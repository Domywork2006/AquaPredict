"""Train and evaluate a DO estimator using only pH, temperature and local time."""
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
TIME = 'Date/Time (IST)'
TEMP = 'Temperature (°C)'
DO = 'DO (mg/L)'
FEATURES = ['pH', TEMP, 'sin_hour', 'cos_hour']


def make_features(frame):
    """Use the timestamp in local pond time. No DO measurements are inputs."""
    t = pd.to_datetime(frame[TIME], errors='raise')
    hour = t.dt.hour + t.dt.minute / 60 + t.dt.second / 3600
    return pd.DataFrame({'pH': frame['pH'], TEMP: frame[TEMP],
                         'sin_hour': np.sin(2 * np.pi * hour / 24),
                         'cos_hour': np.cos(2 * np.pi * hour / 24)})[FEATURES]


def estimate_do(ph, temperature_c, local_timestamp):
    """Estimate current DO from a local timestamp and two sensor readings."""
    if not np.isfinite(ph) or not 0 <= ph <= 14 or not np.isfinite(temperature_c):
        raise ValueError('Provide finite temperature and pH between 0 and 14.')
    row = pd.DataFrame({'pH': [ph], TEMP: [temperature_c], TIME: [local_timestamp]})
    model = joblib.load(ROOT / 'models/virtual_do_model_5.pkl')
    return float(model.predict(make_features(row))[0])


def metrics(y, pred):
    return {'n': len(y), 'MAE_mg_L': float(mean_absolute_error(y, pred)),
            'RMSE_mg_L': float(np.sqrt(mean_squared_error(y, pred))),
            'R2': float(r2_score(y, pred)) if len(y) > 1 else None}


def main():
    data = pd.read_csv(ROOT / 'data/processed/fwi_continuous_clean.csv', parse_dates=[TIME])
    data = data.dropna(subset=[TIME, 'pond_id', 'pH', TEMP, DO]).sort_values(TIME).reset_index(drop=True)
    # Reserve ponds before fitting or selecting any model. Use global time cutoffs
    # so that later observations never enter training for the time test.
    ponds = np.array(sorted(data['pond_id'].unique()))
    held_ponds = sorted(np.random.default_rng(42).choice(ponds, size=max(1, len(ponds)//4), replace=False).tolist())
    start, end = data[TIME].min(), data[TIME].max()
    validation_start = start + (end - start) * 0.6
    test_start = start + (end - start) * 0.8
    known = ~data['pond_id'].isin(held_ponds)
    train = data[known & (data[TIME] < validation_start)]
    valid = data[known & (data[TIME] >= validation_start) & (data[TIME] < test_start)]
    development = data[known & (data[TIME] < test_start)]
    later = data[known & (data[TIME] >= test_start)]
    unseen = data[~known & (data[TIME] >= test_start)]
    if any(len(x) == 0 for x in [train, valid, development, later, unseen]):
        raise ValueError('A split is empty; inspect pond coverage and dates.')
    candidates = {
        'ridge': make_pipeline(StandardScaler(), Ridge(alpha=10)),
        'rf_depth8': RandomForestRegressor(n_estimators=100, max_depth=8, min_samples_leaf=20, n_jobs=-1, random_state=42),
        'rf_depth14': RandomForestRegressor(n_estimators=100, max_depth=14, min_samples_leaf=20, n_jobs=-1, random_state=42),
    }
    results = []
    for name, model in candidates.items():
        model.fit(make_features(train), train[DO])
        for split, subset in [('train', train), ('validation', valid)]:
            results.append({'model': name, 'split': split, **metrics(subset[DO], model.predict(make_features(subset)))})
    median = float(train[DO].median())
    for split, subset in [('train', train), ('validation', valid)]:
        results.append({'model': 'median_baseline', 'split': split, **metrics(subset[DO], np.full(len(subset), median))})
    chosen = min(candidates, key=lambda name: next(r['MAE_mg_L'] for r in results if r['model'] == name and r['split'] == 'validation'))
    model = candidates[chosen]
    model.fit(make_features(development), development[DO])
    median = float(development[DO].median())
    for split, subset in [('refit_train', development), ('later_known_ponds', later), ('later_unseen_ponds', unseen)]:
        results.append({'model': chosen, 'split': split, **metrics(subset[DO], model.predict(make_features(subset)))})
        results.append({'model': 'median_baseline', 'split': split, **metrics(subset[DO], np.full(len(subset), median))})
    (ROOT / 'models').mkdir(exist_ok=True)
    (ROOT / 'reports').mkdir(exist_ok=True)
    joblib.dump(model, ROOT / 'models/virtual_do_model_5.pkl')
    pd.DataFrame(results).to_csv(ROOT / 'reports/model_5_metrics.csv', index=False)
    metadata = {'selected_model': chosen, 'features': FEATURES, 'target': 'current DO (mg/L)',
                'validation_start': str(validation_start), 'test_start': str(test_start),
                'held_out_ponds': held_ponds, 'rows': {'train': len(train), 'validation': len(valid),
                'refit_train': len(development), 'later_known': len(later), 'later_unseen': len(unseen)}}
    (ROOT / 'reports/model_5_metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print(json.dumps(metadata, indent=2))
    print(pd.DataFrame(results).to_string(index=False))


if __name__ == '__main__':
    main()
