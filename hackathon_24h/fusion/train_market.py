"""Train the project's six-feature market classifier on synthetic or local bars."""
import argparse
import json
import re
from types import SimpleNamespace
import numpy as np
from ownership import ROOT, owned
from danseo.market import features, training, fit, score

def synthetic():
    rng = np.random.default_rng(1915)
    days, count = 22, 12
    prices = 10000 * np.exp(rng.normal(0, .002, (days, count, 73)).cumsum(2))
    op, close = prices[:, :, :-1], prices[:, :, 1:]
    bars = np.stack([op, np.maximum(op, close), np.minimum(op, close),
                     close, rng.integers(50, 5000, op.shape)], axis=-1)
    return bars, [f'S{i:02d}' for i in range(count)], ['demo'] * count

def data(name):
    if not name:
        return synthetic()
    if not re.fullmatch(r'[A-Za-z0-9_-]+[.]npz', name):
        raise ValueError('Expected a file name inside data/')
    with np.load(owned(ROOT/'data'/name), allow_pickle=False) as f:
        days = f['days'].astype(str).tolist()
        bars = f['bars'].astype(float)
        codes, sectors = [f[key].astype(str).tolist() for key in ('codes','sectors')]
    if len(days) != len(bars) or days != sorted(set(days)) or not all(re.fullmatch('[0-9]{8}', d) for d in days):
        raise ValueError('Expected strictly increasing YYYYMMDD trading dates')
    return bars, codes, sectors

def experiment(bars, codes, sectors):
    if bars.shape != (len(bars), len(codes), 72, 5) or len(codes) != len(sectors) or len(set(codes)) != len(codes):
        raise ValueError('Expected [sessions, unique stocks, 72, OHLCV]')
    if not np.isfinite(bars).all() or (bars[..., :4] <= 0).any() or (bars[..., 4] < 0).any():
        raise ValueError('Require complete positive prices and nonnegative volume')
    m = SimpleNamespace(bars={5:bars}, eligible=[range(len(codes))]*len(bars),
                        codes=codes, ix={c:i for i,c in enumerate(codes)},
                        market=SimpleNamespace(rows={c:{'sector':s} for c,s in zip(codes,sectors)}))
    cutoff = len(bars)-1
    records = []
    for day in range(10, cutoff-1):
        for slot in (24, 30):
            records.extend(training(m, day, slot, features(m, day, slot)))
    model = fit(records, cutoff)
    if model is None:
        raise ValueError('Need 10 training days and 200 rows with at least three sector peers')
    latest = features(m, cutoff, 24)
    if not latest:
        raise ValueError('No eligible stocks on final day')
    return dict(model=model, decision_day=cutoff, probabilities={c:score(model,f) for c,f in latest.items()})

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', help='Filename inside this project’s data directory')
    args = parser.parse_args()
    print(json.dumps(dict(source=args.data or 'synthetic', **experiment(*data(args.data))), indent=2, allow_nan=False))
