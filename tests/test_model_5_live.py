import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from model_5_live import LiveEstimator, history_features, TIME, TEMP


class LiveModelTests(unittest.TestCase):
    def test_stream_matches_batch(self):
        stamps = pd.date_range('2026-01-01 08:00:00', periods=9, freq='15min')
        frame = pd.DataFrame({TIME: stamps, 'pond_id': 'test', 'pH': np.linspace(8, 8.4, 9),
                              TEMP: np.linspace(25, 26, 9)})
        ordered, features = history_features(frame)
        live = LiveEstimator()
        for i, row in ordered.iterrows():
            result = live.predict(row['pH'], row[TEMP], row[TIME])
            if i >= 4:
                self.assertEqual(result['mode'], 'selected_model')
                expected = live.bundle['model'].predict(features.loc[[i], live.bundle['columns']])[0]
                self.assertAlmostEqual(result['estimated_do_mg_l'], expected)
            else:
                self.assertEqual(result['mode'], 'current_only_warmup_or_gap')

    def test_invalid_and_stale_inputs(self):
        live = LiveEstimator()
        live.predict(8, 26, '2026-01-01 10:00:00')
        with self.assertRaises(ValueError):
            live.predict(8, 26, '2026-01-01 10:00:00')
        with self.assertRaises(ValueError):
            live.predict(15, 26, '2026-01-01 10:15:00')
        result = live.predict(8, 26, '2026-01-01 12:00:00')
        self.assertEqual(result['mode'], 'current_only_warmup_or_gap')


if __name__ == '__main__':
    unittest.main()
