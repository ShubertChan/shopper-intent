"""Offline checks for the cost analysis, including the saved report."""
import csv
from fractions import Fraction
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
import unittest
from xml.etree import ElementTree

from cost_sensitivity import REPORTS, break_even, cost, generate


class ErrorCosts(unittest.TestCase):
    def test_pairwise_boundary(self):
        network = {'fp': 1601, 'fn': 323}
        baseline = {'fp': 3255, 'fn': 10}
        ratio = break_even(network, baseline)
        self.assertEqual(ratio, Fraction(1654, 313))
        self.assertEqual(cost(network, ratio), cost(baseline, ratio))
        self.assertLess(cost(network, 5.28), cost(baseline, 5.28))
        self.assertGreater(cost(network, 5.29), cost(baseline, 5.29))

    def test_no_unique_nonnegative_boundary(self):
        model = {'fp': 3, 'fn': 2}
        self.assertIsNone(break_even(model, model))
        self.assertIsNone(break_even(model, {'fp': 4, 'fn': 2}))
        self.assertIsNone(break_even(model, {'fp': 4, 'fn': 3}))
        self.assertEqual(break_even(model, {'fp': 3, 'fn': 1}), 0)

    def test_saved_scenarios_and_plot(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            copyfile(REPORTS / 'metrics.json', folder / 'metrics.json')
            generate(folder)
            for name in ('costs.csv', 'costs.svg'):
                self.assertEqual((folder / name).read_text(encoding='utf-8'),
                                 (REPORTS / name).read_text(encoding='utf-8'))
            with (folder / 'costs.csv').open(encoding='utf-8') as f:
                rows = {row[0]: list(map(float, row[1:])) for row in list(csv.reader(f))[1:]}
            self.assertEqual(rows['0.0'], [3255, 1601, 1543])
            self.assertEqual(rows['5.3'], [3308, 3312.9, 3276.1])
            self.assertEqual(rows['10.0'], [3355, 4831, 4813])
            labels = set(ElementTree.parse(folder / 'costs.svg').getroot().itertext())
            self.assertIn('Break-even at 5.28×', labels)
            self.assertIn('Break-even at 5.40×', labels)
