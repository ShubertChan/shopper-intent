"""Train and evaluate a binary classifier with NumPy. No pretrained weights."""
import numpy as np


COUNTS = ('Administrative', 'Administrative_Duration', 'Informational',
          'Informational_Duration', 'ProductRelated', 'ProductRelated_Duration')
CATEGORIES = ('OperatingSystems', 'Browser', 'Region', 'TrafficType', 'VisitorType', 'Weekend')


def numeric(rows):
    values = np.array([[float(r[k]) for k in COUNTS] for r in rows])
    special = np.array([float(r['SpecialDay']) for r in rows])
    if (not np.isfinite(values).all() or (values < 0).any() or
            not np.all((special >= 0) & (special <= 1))):
        raise ValueError('Counts and durations must be non-negative. SpecialDay must be in [0,1].')
    return np.column_stack([np.log1p(values), special])


def fit_schema(rows):
    values = numeric(rows)
    scales = values.std(axis=0)
    return dict(mean=values.mean(axis=0).tolist(),
                scale=np.where(scales > 1e-8, scales, 1.).tolist(),
                levels={k: sorted({str(r[k]).upper() for r in rows}) for k in CATEGORIES})


def transform(rows, schema):
    columns = [(numeric(rows) - schema['mean']) / schema['scale']]
    for key in CATEGORIES:
        col = np.array([str(row[key]).upper() for row in rows])
        # Unseen categories intentionally map to an all-zero block.
        columns.append(col[:, None] == np.asarray(schema['levels'][key])[None, :])
    return np.column_stack(columns).astype(np.float64)


def initialise(inputs, hidden, rng):
    if not hidden:
        return {'w': np.zeros(inputs), 'b': np.zeros(1)}
    return {'a': rng.normal(0, np.sqrt(2 / inputs), (inputs, hidden)),
            'c': np.zeros(hidden), 'w': rng.normal(0, np.sqrt(1 / hidden), hidden),
            'b': np.zeros(1)}


def forward(x, p):
    h = np.maximum(0, x @ p['a'] + p['c']) if 'a' in p else x
    return h, h @ p['w'] + p['b']


def scores(x, p):
    return np.exp(-np.logaddexp(0, -forward(x, p)[1]))


def loss_grads(x, y, p, l2):
    h, logits = forward(x, p)
    loss = np.mean(np.logaddexp(0, logits) - y * logits)
    d = (np.exp(-np.logaddexp(0, -logits)) - y) / len(y)
    grad = {'w': h.T @ d, 'b': np.array([d.sum()])}
    if 'a' in p:
        dh = d[:, None] * p['w'] * (h > 0)
        grad.update(a=x.T @ dh, c=dh.sum(axis=0))
    for k in ('w', 'a'):
        if k in p:
            loss += 0.5 * l2 * (p[k] ** 2).sum()
            grad[k] += l2 * p[k]
    return float(loss), grad


def ranking(y, score):
    """Group tied scores at the same threshold, including a constant predictor."""
    order = np.argsort(-score, kind='stable')
    ends = np.r_[np.where(np.diff(score[order]) != 0)[0], len(y) - 1]
    true_pos = np.cumsum(y[order])[ends]
    if y.sum() == 0:
        raise ValueError('Ranking evaluation requires positives.')
    return score[order][ends], true_pos / (ends + 1), true_pos / y.sum()


def average_precision(y, score):
    _, precision, recall = ranking(y, score)
    return float(precision @ np.diff(np.r_[0., recall]))


def select_threshold(y, score):
    thresholds, precision, recall = ranking(y, score)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(thresholds[np.argmax(f1)])


def evaluate(y, score, threshold):
    predicted = score >= threshold
    tp = int(y[predicted].sum())
    fp = int(predicted.sum()) - tp
    fn = int(y.sum()) - tp
    return dict(ap=average_precision(y, score), precision=tp / max(tp + fp, 1),
                recall=tp / max(tp + fn, 1), f1=2 * tp / max(2 * tp + fp + fn, 1),
                tp=tp, fp=fp, fn=fn, tn=len(y) - tp - fp - fn)


def train(x, y, valid, vlabels, *, hidden, rate, l2, seed=42, epochs=36):
    """Mini-batch Adam with checkpoint selection on validation average precision."""
    rng = np.random.default_rng(seed)
    p = initialise(x.shape[1], hidden, rng)
    m = {k: np.zeros_like(v) for k, v in p.items()}
    v = {k: np.zeros_like(w) for k, w in p.items()}
    history, best, best_ap, step = [], None, -1, 0
    for epoch in range(1, epochs + 1):
        order = rng.permutation(len(y))
        for start in range(0, len(y), 128):
            ix = order[start:start + 128]
            _, gradient = loss_grads(x[ix], y[ix], p, l2)
            step += 1
            for k, g in gradient.items():
                m[k] = 0.9 * m[k] + 0.1 * g
                v[k] = 0.999 * v[k] + 0.001 * g ** 2
                p[k] -= rate * (m[k] / (1 - 0.9**step)) / (np.sqrt(v[k] / (1 - 0.999**step)) + 1e-8)
        ap = average_precision(vlabels, scores(valid, p))
        loss = loss_grads(x, y, p, l2)[0]
        history.append(dict(epoch=epoch, objective=loss, valid_ap=ap))
        if ap > best_ap:
            best, best_ap, best_epoch = {k: val.copy() for k, val in p.items()}, ap, epoch
        if epoch - best_epoch >= 7:
            break
    return best, best_epoch, history
