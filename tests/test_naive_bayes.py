"""Tests for the NumPy Bernoulli Naive Bayes."""

import unittest

import numpy as np

from src.ai_engine.naive_bayes import BernoulliNaiveBayes
from src.data import loader


class TestNaiveBayes(unittest.TestCase):

    def setUp(self):
        # Tiny example worked out by hand (alpha = 1):
        #   class a: 2 rows, symptom counts [2, 1] -> p = [3/4, 2/4]
        #   class b: 1 row,  symptom counts [0, 1] -> p = [1/3, 2/3]
        #   priors: P(a) = 2/3, P(b) = 1/3
        self.X = np.array([[1, 0], [1, 1], [0, 1]])
        self.y = np.array(["a", "a", "b"])
        self.model = BernoulliNaiveBayes(alpha=1.0).fit(self.X, self.y)

    def test_learned_probabilities(self):
        np.testing.assert_allclose(np.exp(self.model.log_p_), [[0.75, 0.5], [1 / 3, 2 / 3]])
        np.testing.assert_allclose(np.exp(self.model.log_prior_), [2 / 3, 1 / 3])

    def test_posterior_by_hand(self):
        # x = [1, 0]:  a -> 2/3 * 3/4 * (1 - 1/2) = 0.25
        #              b -> 1/3 * 1/3 * (1 - 2/3) = 1/27
        joint_a, joint_b = 0.25, 1 / 27
        expected = [joint_a / (joint_a + joint_b), joint_b / (joint_a + joint_b)]
        np.testing.assert_allclose(self.model.predict_proba([[1, 0]])[0], expected)
        self.assertEqual(self.model.predict([[1, 0]])[0], "a")

    def test_probabilities_sum_to_one(self):
        probabilities = self.model.predict_proba(self.X)
        np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)

    def test_accuracy_on_real_split(self):
        split = loader.load_split()
        model = BernoulliNaiveBayes().fit(split["X_train"], split["y_train"])
        self.assertGreater(model.score(split["X_test"], split["y_test"]), 0.85)


if __name__ == "__main__":
    unittest.main()
