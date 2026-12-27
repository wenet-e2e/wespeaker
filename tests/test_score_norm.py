import unittest

import numpy as np

from wespeaker.bin.score_norm import get_mean_std


class ScoreNormalizationTest(unittest.TestCase):

    def test_top_cohort_statistics_match_full_sort(self):
        rng = np.random.default_rng(42)
        for dtype in (np.float32, np.float64):
            emb = rng.standard_normal((5, 16)).astype(dtype)
            cohort = rng.standard_normal((27, 16)).astype(dtype)
            cohort[-1] = cohort[0]
            original = cohort.copy()
            x = emb / np.linalg.norm(emb, axis=1, keepdims=True)
            y = cohort / np.linalg.norm(cohort, axis=1, keepdims=True)
            sorted_scores = np.sort(x @ y.T, axis=1)[:, ::-1]

            for n in (1, 5, 26, 27, 100):
                with self.subTest(dtype=dtype, n=n):
                    mean, std = get_mean_std(emb, cohort, n)
                    expected = sorted_scores[:, :n]
                    np.testing.assert_array_equal(mean, expected.mean(axis=1))
                    np.testing.assert_array_equal(std, expected.std(axis=1))
            np.testing.assert_array_equal(cohort, original)
