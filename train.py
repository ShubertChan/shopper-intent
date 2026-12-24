"""Train on earlier months, choose on October, evaluate November and December."""
import csv
import hashlib
import io
import json
import os
from pathlib import Path
from urllib.request import urlopen
import zipfile

for name in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[name] = '1'

import numpy as np
from model import (average_precision, evaluate, fit_schema, scores, select_threshold,
                   train, transform)

ROOT = Path(__file__).resolve().parent
SOURCE = 'https://archive.ics.uci.edu/static/public/468/online+shoppers+purchasing+intention+dataset.zip'
CSV = 'online_shoppers_intention.csv'
SHA256 = 'b3055ee355f59134d851d32641183cb4a8b45def7124d2f50442a042f358e0d9'
SPLITS = {'train': ('Feb', 'Mar', 'May', 'June', 'Jul', 'Aug', 'Sep'),
          'validation': ('Oct',), 'test': ('Nov', 'Dec')}
CANDIDATES = {
    'logistic': dict(hidden=0, rate=0.01, l2=0.001),
    'mlp16': dict(hidden=16, rate=0.003, l2=0.001),
    'mlp32': dict(hidden=32, rate=0.003, l2=0.001)
}


def data():
    path = ROOT / 'data' / CSV
    if not path.is_file():
        with urlopen(SOURCE, timeout=120) as res:
            with zipfile.ZipFile(io.BytesIO(res.read())) as archive:
                payload = archive.read(CSV)
    else:
        payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != SHA256:
        raise ValueError('Unexpected dataset version. Check the source before training.')
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(payload)
    rows = list(csv.DictReader(io.StringIO(payload.decode('utf-8-sig'))))
    if len(rows) != 12330 or {r['Revenue'] for r in rows} != {'TRUE', 'FALSE'}:
        raise ValueError('Unexpected input data.')
    return rows


def partition(rows):
    buckets = {k: [r for r in rows if r['Month'] in months] for k, months in SPLITS.items()}
    if sum(map(len, buckets.values())) != len(rows) or not all(buckets.values()):
        raise ValueError('Unknown month or empty partition.')
    return buckets


def labels(rows):
    return np.array([int(r['Revenue'] == 'TRUE') for r in rows])


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def main():
    report_dir, output = ROOT / 'reports', ROOT / 'artifacts'
    report_dir.mkdir(exist_ok=True)
    output.mkdir(exist_ok=True)
    rows = data()
    sets = partition(rows)
    schema = fit_schema(sets['train'])
    x, y = transform(sets['train'], schema), labels(sets['train'])
    valid, vy = transform(sets['validation'], schema), labels(sets['validation'])
    fitted, trials, trace = {}, {}, []
    for name, config in CANDIDATES.items():
        weights, epoch, history = train(x, y, valid, vy, **config)
        fitted[name] = weights
        prediction = scores(valid, weights)
        trials[name] = dict(config=config, epoch=epoch, validation_ap=average_precision(vy, prediction),
                            threshold=select_threshold(vy, prediction))
        trace.extend([dict(model=name, **row) for row in history])
    selected = max(trials, key=lambda n: trials[n]['validation_ap'])
    threshold = trials[selected]['threshold']
    write_json(output / 'schema.json', dict(schema=schema, name=selected, threshold=threshold))
    np.savez_compressed(output / 'model.npz', **fitted[selected])
    with (report_dir / 'history.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(trace[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(trace)
    test, ty = transform(sets['test'], schema), labels(sets['test'])
    for name, weights in fitted.items():
        trials[name]['test'] = evaluate(ty, scores(test, weights), trials[name]['threshold'])
    test_scores = scores(test, fitted[selected])
    by_month = {}
    for month in SPLITS['test']:
        use = np.array([r['Month'] == month for r in sets['test']])
        by_month[month] = dict(rows=int(use.sum()), prevalence=float(ty[use].mean()),
                               **evaluate(ty[use], test_scores[use], threshold))
    summary = dict(dataset_sha256=SHA256, seed=42, numpy=np.__version__,
                   repeated_rows=len(rows) - len({tuple(r.values()) for r in rows}),
                   splits={k: dict(months=SPLITS[k], rows=len(v), positives=int(labels(v).sum()),
                                   prevalence=float(labels(v).mean())) for k, v in sets.items()},
                   feature_count=x.shape[1], selected=selected, models=trials, by_month=by_month)
    write_json(report_dir / 'metrics.json', summary)
    print('Selected by October AP:', selected)
    for name, trial in trials.items():
        print(name, 'validation AP', round(trial['validation_ap'], 4), 'test', trial['test'])
    print('Monthly results:', by_month)
    print('Saved model and fitted transformations to', output)


if __name__ == '__main__':
    main()
