import runpy
import unittest
from pathlib import Path

import numpy as np

# Load the standalone scoring script without importing the speaker models.
ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'wespeaker/utils/score_metrics.py'
compute_pmiss_pfa = runpy.run_path(str(SCRIPT))['compute_pmiss_pfa']


class HistogramMetricsTest(unittest.TestCase):

    def test_small_trial_sets(self):
        scores = np.array([0., 0.25, 0.75, 1.])
        labels = np.array([0, 1, 0, 1])
        for weights, expected in [(None, (0.5, 0.5)),
                                  (np.array([1., 3., 3., 1.]), (0.75, 0.75))]:
            with self.subTest(weighted=weights is not None):
                fnr, fpr = compute_pmiss_pfa(scores, labels, weights)
                self.assertEqual(len(fnr), 999999)
                middle = len(fnr) // 2
                self.assertEqual((fnr[middle], fpr[middle]), expected)
                self.assertEqual((fnr[-1], fpr[-1]), (1., 0.))
