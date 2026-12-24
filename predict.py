"""Score one completed session with the locally trained model."""
import argparse
import json
from pathlib import Path

import numpy as np

from model import scores, transform


def predict(row, folder):
    config = json.loads((folder / 'schema.json').read_text(encoding='utf-8'))
    x = transform([row], config['schema'])
    with np.load(folder / 'model.npz', allow_pickle=False) as params:
        score = float(scores(x, dict(params))[0])
    return {'model': config['name'], 'score': score, 'threshold': config['threshold'],
            'predicted_purchase': score >= config['threshold']}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('session', type=Path, help='JSON object in the example.json format')
    parser.add_argument('--model-dir', type=Path, default=Path(__file__).parent / 'artifacts')
    args = parser.parse_args()
    try:
        example = json.loads(args.session.read_text(encoding='utf-8'))
        print(json.dumps(predict(example, args.model_dir), indent=2))
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.error(f'{exc}. Check your session fields and run train.py first.')
