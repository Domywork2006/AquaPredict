"""Compare logged estimates against time-matched reference DO measurements."""
import argparse
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
import pandas as pd
from sklearn.metrics import precision_score, recall_score
from model_5_virtual_do import metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('predictions', help='Monitor log CSV')
    parser.add_argument('reference', help='CSV with timestamp and reference_do_mg_l columns')
    parser.add_argument('--tolerance-seconds', type=float, default=30)
    args = parser.parse_args()
    if args.tolerance_seconds < 0:
        parser.error('Tolerance must be nonnegative')
    predictions = pd.read_csv(args.predictions)
    reference = pd.read_csv(args.reference)
    predictions['timestamp'] = pd.to_datetime(predictions['timestamp'], errors='raise').astype('datetime64[ns]')
    reference['timestamp'] = pd.to_datetime(reference['timestamp'], errors='raise').astype('datetime64[ns]')
    reference = reference[['timestamp', 'reference_do_mg_l']].dropna().sort_values('timestamp')
    if reference.timestamp.duplicated().any():
        raise ValueError('Reference timestamps must be unique.')
    joined = pd.merge_asof(predictions.sort_values('timestamp'), reference, on='timestamp',
                           direction='nearest', tolerance=pd.Timedelta(seconds=args.tolerance_seconds),
                           suffixes=('_log', ''))
    joined = joined.dropna(subset=['estimated_do_mg_l', 'reference_do_mg_l'])
    if joined.empty:
        raise ValueError('No matching measurements. Check local timestamps and tolerance.')
    y, pred = joined['reference_do_mg_l'], joined['estimated_do_mg_l']
    print('Matched readings:', len(joined), 'of', len(predictions))
    print(metrics(y, pred))
    print('Low DO (<2 mg/L) actual count:', int((y < 2).sum()))
    print('Precision:', precision_score(y < 2, pred < 2, zero_division=0))
    print('Recall:', recall_score(y < 2, pred < 2, zero_division=0))
    print('Check results across multiple days and ponds before operational use.')


if __name__ == '__main__':
    main()
