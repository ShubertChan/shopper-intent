"""Small offline tests. Run with python -m unittest -v."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from model import (average_precision, evaluate, fit_schema, initialise, loss_grads,
                   scores, select_threshold, train, transform)
from predict import predict
from train import SPLITS, partition


class Checks(unittest.TestCase):
    def setUp(self):
        self.row = json.loads(Path(__file__).with_name('example.json').read_text())

    def test_gradient_against_central_differences(self):
        rng = np.random.default_rng(4)
        x, y = rng.normal(size=(7, 3)), np.array([0, 1, 1, 0, 0, 0, 1])
        for hidden in (0, 4):
            p = initialise(3, hidden, rng)
            _, grad = loss_grads(x, y, p, 0.03)
            for key in p:
                for i in np.ndindex(p[key].shape):
                    original = p[key][i]
                    p[key][i] = original + 1e-6
                    plus = loss_grads(x, y, p, 0.03)[0]
                    p[key][i] = original - 1e-6
                    minus = loss_grads(x, y, p, 0.03)[0]
                    p[key][i] = original
                    self.assertAlmostEqual(grad[key][i], (plus - minus) / 2e-6, places=6)

    def test_split_order(self):
        months = [m for group in SPLITS.values() for m in group]
        self.assertEqual(len(set(months)), len(months))
        split = partition([dict(Month=m) for m in months])
        self.assertEqual([r['Month'] for r in split['test']], ['Nov', 'Dec'])
        self.assertEqual(split['validation'], [dict(Month='Oct')])

    def test_ignored_fields_and_unseen_categories(self):
        schema = fit_schema([self.row])
        extra = dict(self.row, Revenue='TRUE', PageValues='1000', Month='Dec',
                     BounceRates='1', ExitRates='0')
        np.testing.assert_array_equal(transform([extra], schema), transform([self.row], schema))
        new = dict(self.row, Browser=999)
        self.assertTrue(np.isfinite(transform([new], schema)).all())
        self.assertNotIn('999', schema['levels']['Browser'])
        with self.assertRaises(ValueError):
            transform([dict(new, ProductRelated=-1)], schema)

    def test_seed_comparison_uses_only_train_and_validation(self):
        from compare_seeds import compare
        from train import CANDIDATES
        examples = [dict(self.row, Revenue='TRUE', ProductRelated=5),
                    dict(self.row, Revenue='FALSE', ProductRelated=1)]
        groups = dict(train=examples * 3, validation=examples)
        rows = compare(groups, seeds=(17, 22))
        expected = {(s, m) for s in (17, 22) for m in CANDIDATES}
        self.assertEqual({(r['seed'], r['model']) for r in rows}, expected)
        self.assertEqual(len(rows), len(expected))
        self.assertEqual(rows, compare(groups, seeds=(17, 22)))
        self.assertTrue(all(0 < r['validation_ap'] <= 1 for r in rows))

    def test_ranking_ties_and_threshold(self):
        y = np.array([0, 1, 1, 0])
        self.assertAlmostEqual(average_precision(y, np.ones(4)), .5)
        s = np.array([.1, .7, .5, .2])
        self.assertEqual(average_precision(y, s), 1.)
        self.assertEqual(select_threshold(y, s), .5)
        self.assertEqual(evaluate(y, s, .5)['f1'], 1.)

    def test_optimiser_and_export(self):
        x = np.array([[-1., 0.], [1., 0.]] * 10)
        y = np.array([0, 1] * 10)
        p, _, history = train(x, y, x, y, hidden=0, rate=.03, l2=.001, epochs=5)
        self.assertGreater(history[0]['objective'], history[-1]['objective'])
        self.assertEqual(average_precision(y, scores(x, p)), 1)
        schema = fit_schema([self.row])
        inp = transform([self.row], schema)
        net = initialise(inp.shape[1], 3, np.random.default_rng(42))
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            np.savez_compressed(folder / 'model.npz', **net)
            (folder / 'schema.json').write_text(json.dumps(dict(schema=schema, threshold=.5, name='test')))
            self.assertAlmostEqual(predict(self.row, folder)['score'], scores(inp, net)[0])


if __name__ == '__main__':
    unittest.main()
