"""Check the exported study network against the Python candidate."""
from pathlib import Path
import argparse
import ctypes
import os
import subprocess
import sys
os.environ.setdefault('OMP_NUM_THREADS', '1')

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from model_5_study import load_data, FEATURES
from model_5_live import LiveEstimator


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('executable', type=Path)
    parser.add_argument('--dll', action='store_true')
    parser.add_argument('--stream', action='store_true', help='Also check the DLL streaming adapter')
    args = parser.parse_args()
    bundle = joblib.load(ROOT / 'models/virtual_do_model_5_study.joblib')
    _, x = load_data()
    x = x[FEATURES].sample(n=1000, random_state=42)
    expected = bundle['model'].predict(x)
    if args.dll:
        lib = ctypes.CDLL(str(args.executable.resolve()))
        fn = lib.study
        fn.argtypes = [ctypes.POINTER(ctypes.c_double)]
        fn.restype = ctypes.c_double
        actual = np.array([fn(row.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
                           for row in np.ascontiguousarray(x.to_numpy(), dtype=np.float64)])
    else:
        data = '\n'.join(' '.join(map(str, row)) for row in x.to_numpy()) + '\n'
        result = subprocess.run([str(args.executable.resolve()), 'study'], input=data,
                                capture_output=True, text=True, check=True)
        actual = np.array(list(map(float, result.stdout.splitlines())))
    print('Maximum absolute difference:', float(np.max(np.abs(actual - expected))))
    if not np.allclose(actual, expected, atol=1e-9, rtol=0):
        raise AssertionError('C++ and Python differ.')
    if args.stream:
        if not args.dll:
            parser.error('--stream requires --dll')
        check_stream(bundle['model'], library=lib)
    elif not args.dll:
        check_stream(bundle['model'], executable=args.executable.resolve())


def check_stream(model, library=None, executable=None):
    stamps = pd.date_range('2026-01-20 08:00:00', periods=91, freq='1min')
    ph = np.ascontiguousarray(8.1 + .15 * np.sin(np.arange(91) / 10))
    temp = np.ascontiguousarray(26.4 + .3 * np.cos(np.arange(91) / 12))
    seconds = np.arange(91, dtype=np.uint64) * 60
    day = np.array([s.hour*3600+s.minute*60 for s in stamps], dtype=np.uint32)
    output = np.zeros(91, dtype=np.float64)
    flags = np.zeros(91, dtype=np.int32)
    ptr = ctypes.POINTER
    if library is not None:
        library.stream.argtypes = [ptr(ctypes.c_double), ptr(ctypes.c_double), ptr(ctypes.c_uint64),
                                   ptr(ctypes.c_uint32), ctypes.c_int, ptr(ctypes.c_double), ptr(ctypes.c_int)]
        library.stream.restype = ctypes.c_int
        arrays = [ph, temp, seconds, day, output, flags]
        types = [ctypes.c_double, ctypes.c_double, ctypes.c_uint64, ctypes.c_uint32,
                 ctypes.c_double, ctypes.c_int]
        p = [a.ctypes.data_as(ptr(t)) for a, t in zip(arrays, types)]
        if not library.stream(p[0], p[1], p[2], p[3], len(ph), p[4], p[5]):
            raise AssertionError('C++ stream rejected inputs')
    else:
        data = '\n'.join(f'{p} {t} {int(s)} {int(d)}' for p,t,s,d in zip(ph,temp,seconds,day)) + '\n'
        result = subprocess.run([str(executable), 'stream-study'], input=data, text=True,
                                capture_output=True, check=True)
        values = np.array([list(map(float, line.split())) for line in result.stdout.splitlines()])
        output[:], flags[:] = values[:, 0], values[:, 1]
    fallback = LiveEstimator()
    expected = []
    for i, stamp in enumerate(stamps):
        result = fallback.predict(ph[i], temp[i], stamp)
        if i < 60:
            expected.append(result['estimated_do_mg_l'])
        else:
            angle = 2 * np.pi * int(day[i]) / 86400
            x = [ph[i], temp[i], np.sin(angle), np.cos(angle)]
            x += [ph[i-lag] for lag in (15, 30, 45, 60)]
            x += [temp[i-lag] for lag in (15, 30, 45, 60)]
            expected.append(model.predict(pd.DataFrame([x], columns=FEATURES))[0])
    error = float(np.max(np.abs(output - expected)))
    print('Stream maximum absolute difference:', error)
    if not np.allclose(output, expected, atol=1e-9, rtol=0) or not np.array_equal(flags, np.arange(91) >= 60):
        raise AssertionError('C++ stream and Python differ.')


if __name__ == '__main__':
    main()
