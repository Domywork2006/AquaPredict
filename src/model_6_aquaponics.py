"""Model 6: prepare and evaluate the separate HiPIC aquaponics dataset."""
from pathlib import Path
import re
import zipfile
import json
import hashlib
import warnings
import pandas as pd
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, precision_score, recall_score
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/model_6_aquaponics'
ARCHIVE = DATA / 'raw/kaggle_dataset.zip'
REPORT = ROOT / 'reports/model_6_aquaponics'
COLS = ['temperature', 'turbidity', 'do', 'ph']


def columns(names):
    result = {}
    has_created = any(re.sub(r'[^a-z0-9]', '', str(n).lower()) == 'createdat' for n in names)
    for name in names:
        key = re.sub(r'[^a-z0-9]', '', str(name).lower())
        if key == 'createdat' or (key == 'date' and not has_created):
            result[name] = 'time'
        elif key.startswith('temperature'):
            result[name] = 'temperature'
        elif key.startswith('turbidity'):
            result[name] = 'turbidity'
        elif 'oxygen' in key:
            result[name] = 'do'
        elif key == 'ph':
            result[name] = 'ph'
    if set(result.values()) != {'time', *COLS}:
        raise ValueError(f'Missing required columns: {list(names)}')
    return result


def chunks():
    with zipfile.ZipFile(ARCHIVE) as z:
        for name in sorted(z.namelist()):
            if not name.lower().endswith('.csv'):
                continue
            pond = re.search(r'pond(\d+)', name, re.I).group(1)
            with z.open(name) as file:
                header = pd.read_csv(file, nrows=0).columns
            mapping = columns(header)
            with z.open(name) as file:
                for chunk in pd.read_csv(file, usecols=list(mapping), chunksize=100000,
                                         low_memory=False, encoding='utf-8-sig'):
                    chunk = chunk.rename(columns=mapping)
                    chunk['time'] = pd.to_datetime(chunk['time'].astype(str).str[:19].str.replace('T', ' ', regex=False),
                                                   format='%Y-%m-%d %H:%M:%S', errors='coerce')
                    for c in COLS:
                        chunk[c] = pd.to_numeric(chunk[c], errors='coerce')
                    chunk['pond'] = int(pond)
                    yield chunk[['pond', 'time', *COLS]]


def audit():
    REPORT.mkdir(parents=True, exist_ok=True)
    counts, samples = [], []
    for c in chunks():
        pond = int(c.pond.iloc[0])
        row = {'pond': pond, 'rows': len(c), 'missing_time': int(c.time.isna().sum())}
        for col in COLS:
            row[f'{col}_missing'] = int(c[col].isna().sum())
            row[f'{col}_zero'] = int((c[col] == 0).sum())
        counts.append(row)
        samples.append(c.iloc[::100].copy())
    count = pd.DataFrame(counts).groupby('pond', as_index=False).sum()
    sample = pd.concat(samples, ignore_index=True)
    stats = sample.groupby('pond')[COLS].agg(['min', 'median', 'max', 'nunique'])
    count.to_csv(REPORT / 'raw_counts.csv', index=False)
    stats.to_csv(REPORT / 'sampled_ranges.csv')
    print(count.to_string(index=False))
    print(stats.to_string())


LAGS = (15, 30, 60)
BASE = ['ph', 'temperature', 'sin_hour', 'cos_hour']
FEATURES = BASE + ['turbidity'] + [f'{c}_lag{lag}' for c in ('ph', 'temperature', 'turbidity') for lag in LAGS]
NO_TURBIDITY = [c for c in FEATURES if not c.startswith('turbidity')]


def prepare():
    """Select the latest valid reading available by each 5-minute boundary."""
    parts, audit_rows = [], []
    for c in chunks():
        pond = int(c.pond.iloc[0])
        valid = (c.time.notna() & c.temperature.between(10, 40) & c.ph.between(0, 14)
                 & c.turbidity.between(0, 1000) & c.do.between(0, 30))
        audit_rows.append({'pond': pond, 'raw': len(c), 'kept': int(valid.sum()),
                           'do_zero_kept': int((valid & (c.do == 0)).sum()),
                           'turbidity_100_kept': int((valid & (c.turbidity == 100)).sum())})
        v = c.loc[valid].copy()
        if v.empty:
            continue
        v['bucket'] = v.time.dt.ceil('5min')
        v = v.sort_values('time', kind='stable').groupby('bucket', sort=False).tail(1)
        parts.append(v)
    if not parts:
        raise ValueError('No valid readings.')
    data = pd.concat(parts, ignore_index=True).sort_values('time', kind='stable')
    data = data.groupby(['pond', 'bucket'], sort=False).tail(1).sort_values(['pond', 'bucket']).reset_index(drop=True)
    audit_df = pd.DataFrame(audit_rows).groupby('pond', as_index=False).sum()
    audit_df.to_csv(REPORT / 'quality_screen.csv', index=False)
    return data


def make_windows(data):
    d = data.copy()
    hour = d.bucket.dt.hour + d.bucket.dt.minute / 60
    d['sin_hour'] = np.sin(2 * np.pi * hour / 24)
    d['cos_hour'] = np.cos(2 * np.pi * hour / 24)
    for col in ('ph', 'temperature', 'turbidity'):
        for lag in LAGS:
            lookup = d[['pond', 'bucket', col]].copy()
            lookup['bucket'] += pd.Timedelta(minutes=lag)
            lookup = lookup.rename(columns={col: f'{col}_lag{lag}'})
            d = d.merge(lookup, on=['pond', 'bucket'], how='left', validate='one_to_one')
    return d.dropna(subset=FEATURES).sort_values(['pond', 'bucket']).reset_index(drop=True)


def estimator():
    return HistGradientBoostingRegressor(max_iter=150, max_leaf_nodes=15, min_samples_leaf=40,
                                         l2_regularization=5, random_state=42)


def evaluate(y, pred):
    return {'n': len(y), 'MAE_mg_L': float(mean_absolute_error(y, pred)),
            'RMSE_mg_L': float(np.sqrt(mean_squared_error(y, pred))),
            'R2': float(r2_score(y, pred)) if len(y) > 1 else None,
            'low_count': int((y < 2).sum()),
            'low_precision': float(precision_score(y < 2, pred < 2, zero_division=0)),
            'low_recall': float(recall_score(y < 2, pred < 2, zero_division=0))}


def run_fold(data, train, test, split, pond):
    if train.sum() < 100 or test.sum() < 20:
        return []
    rows = []
    y = data.do
    for name, cols in [('with_turbidity', FEATURES), ('without_turbidity', NO_TURBIDITY)]:
        model = estimator().fit(data.loc[train, cols], y[train])
        pred = model.predict(data.loc[test, cols])
        rows.append({'split': split, 'pond': pond, 'model': name, **evaluate(y[test], pred)})
    pred = np.full(test.sum(), float(y[train].median()))
    rows.append({'split': split, 'pond': pond, 'model': 'median_baseline', **evaluate(y[test], pred)})
    return rows


def train():
    import joblib
    REPORT.mkdir(parents=True, exist_ok=True)
    (DATA / 'processed').mkdir(parents=True, exist_ok=True)
    data = make_windows(prepare())
    data.to_csv(DATA / 'processed/model_6_windows.csv.gz', index=False, compression='gzip')
    rows = []
    with threadpool_limits(limits=1):
        for pond in sorted(data.pond.unique()):
            test = data.pond == pond
            rows += run_fold(data, ~test, test, 'lopo', str(pond))
            print('Completed pond', pond, flush=True)
        cutoff = data.bucket.min() + (data.bucket.max() - data.bucket.min()) * .8
        rows += run_fold(data, data.bucket < cutoff, data.bucket >= cutoff, 'time_holdout', 'all')
        results = pd.DataFrame(rows)
        results.to_csv(REPORT / 'metrics.csv', index=False)
        summary = results[results.split == 'lopo'].groupby('model')[['MAE_mg_L', 'RMSE_mg_L', 'R2']].mean()
        summary.to_csv(REPORT / 'lopo_mean.csv')
        # This is a research candidate refitted on all available windows.
        final = estimator().fit(data[FEATURES], data.do)
        joblib.dump({'model': final, 'features': FEATURES, 'target': 'current DO'}, ROOT / 'models/model_6_aquaponics.joblib')
    metadata = {'dataset': 'Sensor Based Aquaponics Fish Pond Datasets', 'rows': len(data),
                'ponds': sorted(map(int, data.pond.unique())), 'cutoff': str(cutoff),
                'features': FEATURES, 'target': 'current DO, reported numeric scale interpreted as mg/L',
                'screen': 'temperature 10–40, pH 0–14, turbidity 0–1000, DO 0–30; retain zero DO',
                'sampling': 'last valid observation in each completed 5-minute bucket',
                'archive_sha256': hashlib.sha256(ARCHIVE.read_bytes()).hexdigest()}
    (REPORT / 'metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print(summary.to_string())
    print(results[results.split == 'time_holdout'].to_string(index=False))


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--audit', action='store_true')
    args = parser.parse_args()
    audit() if args.audit else train()
