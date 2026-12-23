"""Compare a compiled tests/verify executable with the trained Python model."""
from pathlib import Path
import argparse
import ctypes
import os
import subprocess
os.environ.setdefault('OMP_NUM_THREADS', '1')

import joblib
import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[2]
import sys
sys.path.insert(0, str(PROJECT / 'src'))
from model_5_live import LiveEstimator, history_features, BASE, HISTORY, TIME, TEMP, DO


def run(executable, mode, rows):
    data = '\n'.join(' '.join(str(v) for v in row) for row in rows) + '\n'
    result = subprocess.run([str(executable), mode], input=data, text=True,
                            capture_output=True, check=True)
    return np.array([list(map(float, line.split())) for line in result.stdout.splitlines()])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('executable', type=Path)
    parser.add_argument('--dll', action='store_true', help='Check exported tree functions in a test DLL')
    args = parser.parse_args()
    executable = args.executable.resolve()
    bundle = joblib.load(PROJECT / 'models/virtual_do_model_5_live.joblib')
    data = pd.read_csv(PROJECT / 'data/processed/fwi_continuous_clean.csv', parse_dates=[TIME])
    data = data.groupby(['pond_id', TIME], as_index=False)[['pH', TEMP, DO]].mean()
    ordered, features = history_features(data)
    features = features.dropna().sample(n=1000, random_state=42)
    for mode, columns, model in [('history', HISTORY, bundle['model']),
                                  ('current', BASE, bundle['fallback'])]:
        x = features[columns]
        if args.dll:
            library = ctypes.CDLL(str(executable))
            function = getattr(library, mode)
            function.argtypes = [ctypes.POINTER(ctypes.c_double)]
            function.restype = ctypes.c_double
            actual = np.array([function(row.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
                               for row in np.ascontiguousarray(x.to_numpy(), dtype=np.float64)])
        else:
            actual = run(executable, mode, x.to_numpy())[:, 0]
        expected = model.predict(x)
        error = float(np.max(np.abs(actual - expected)))
        print(mode, 'max absolute difference:', error)
        if not np.allclose(actual, expected, atol=1e-9, rtol=0):
            raise AssertionError(mode + ' predictions differ')
    if args.dll:
        print('Tree comparisons passed. Use the executable to check streaming history.')
        return
    # Check history and warm-up handling on a regularly sampled stream.
    stamps = pd.date_range('2026-01-20 08:00:00', periods=91, freq='1min')
    ph = 8.1 + 0.15 * np.sin(np.arange(len(stamps)) / 10)
    temp = 26.4 + 0.3 * np.cos(np.arange(len(stamps)) / 12)
    rows = [(p, t, i*60, s.hour*3600+s.minute*60) for i, (p,t,s) in enumerate(zip(ph,temp,stamps))]
    actual = run(executable, 'stream', rows)
    live = LiveEstimator()
    expected = [live.predict(p, t, s) for p,t,s in zip(ph,temp,stamps)]
    values = np.array([r['estimated_do_mg_l'] for r in expected])
    modes = np.array([r['mode'] == 'selected_model' for r in expected])
    error = float(np.max(np.abs(actual[:, 0] - values)))
    print('stream max absolute difference:', error)
    if not np.allclose(actual[:, 0], values, atol=1e-9, rtol=0) or not np.array_equal(actual[:, 1], modes):
        raise AssertionError('Stream predictions differ')
    print('All C++ comparisons passed.')


if __name__ == '__main__':
    main()
