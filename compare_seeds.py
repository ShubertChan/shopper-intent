"""How much does the October ranking depend on training randomness?"""
import csv
from statistics import mean

from train import CANDIDATES, ROOT, data, labels, partition
from model import average_precision, fit_schema, scores, train, transform

SEEDS = (7, 21, 42, 68, 95)


def compare(groups, seeds=SEEDS):
    training, october = groups['train'], groups['validation']
    schema = fit_schema(training)
    x, y = transform(training, schema), labels(training)
    vx, vy = transform(october, schema), labels(october)
    rows = []
    for seed in seeds:
        for name, config in CANDIDATES.items():
            weights, epoch, _ = train(x, y, vx, vy, seed=seed, **config)
            ap = average_precision(vy, scores(vx, weights))
            rows.append(dict(seed=seed, model=name, epoch=epoch, validation_ap=ap))
    return rows


def main():
    rows = compare(partition(data()))
    path = ROOT / 'reports' / 'validation_seeds.csv'
    path.parent.mkdir(exist_ok=True)
    with path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    for model in CANDIDATES:
        values = [row['validation_ap'] for row in rows if row['model'] == model]
        print(f'{model:9}  mean {mean(values):.4f}  range {min(values):.4f} to {max(values):.4f}')


if __name__ == '__main__':
    main()
