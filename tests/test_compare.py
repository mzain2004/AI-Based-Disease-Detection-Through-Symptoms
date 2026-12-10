"""Tests for the comparison experiment."""

import unittest

import numpy as np

from src.analysis.compare import hide_symptoms, results_table_rows, run_comparison
from src.data import loader


class TestCompare(unittest.TestCase):

    def test_hide_symptoms(self):
        X = np.array([[1, 1, 1, 1, 0, 0], [1, 0, 0, 0, 0, 0], [1, 1, 1, 0, 0, 0]])
        hidden = hide_symptoms(X)
        np.testing.assert_array_equal(hidden.sum(axis=1), [2, 1, 2])
        self.assertTrue((hidden <= X).all())                 # only removes symptoms
        np.testing.assert_array_equal(hidden, hide_symptoms(X))   # seeded

    def test_comparison_runs(self):
        split = loader.load_split()
        comparison = run_comparison(split, list(range(20)), num_random=2)
        results = comparison.results()
        for key in ("all", "ga", "random"):
            self.assertIn("accuracy", results[key]["clean"])
            self.assertIn("accuracy", results[key]["partial"])
        self.assertEqual(results["all"]["num_symptoms"], 132)
        self.assertEqual(results["random"]["runs"], 2)
        self.assertEqual(len(results_table_rows(results)), 6)
        self.assertEqual(comparison.confusion.shape, (41, 41))


if __name__ == "__main__":
    unittest.main()
