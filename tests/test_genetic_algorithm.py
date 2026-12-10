"""Tests for the Genetic Algorithm."""

import unittest

import numpy as np

from src.ai_engine.genetic_algorithm import GeneticAlgorithm, validate_settings, DEFAULT_SETTINGS
from src.data import loader


class TestGeneticAlgorithm(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        split = loader.load_split()
        cls.X, cls.y = split["X_train"], split["y_train"]
        cls.X_in, cls.X_val, cls.y_in, cls.y_val = loader.validation_slice(cls.X, cls.y)
        # One full run shared by several tests (validation-slice fitness)
        cls.ga = GeneticAlgorithm(cls.X_in, cls.y_in, cls.X_val, cls.y_val, {"seed": 7})
        cls.ga.run()

    def test_repair_keeps_minimum_genes(self):
        ga = GeneticAlgorithm(self.X_in, self.y_in, self.X_val, self.y_val, {"seed": 1})
        for _ in range(20):
            individual = np.zeros(132, dtype=np.int8)
            individual[:3] = 1
            self.assertGreaterEqual(ga.repair(individual).sum(), 10)
        ga.initialise()
        for individual in ga.population:
            self.assertGreaterEqual(individual.sum(), 10)

    def test_population_always_valid(self):
        for individual in self.ga.population:
            self.assertGreaterEqual(individual.sum(), 10)

    def test_elitism_never_lowers_best(self):
        best = [h["best_fitness"] for h in self.ga.history]
        for before, after in zip(best, best[1:]):
            self.assertGreaterEqual(after, before)
        # The best of each population is never worse than the previous best
        ga = GeneticAlgorithm(self.X_in, self.y_in, self.X_val, self.y_val, {"seed": 3})
        ga.initialise()
        for _ in range(10):
            previous = ga.fitness.max()
            ga.step()
            self.assertGreaterEqual(ga.fitness.max(), previous - 1e-12)

    def test_same_seed_same_result(self):
        other = GeneticAlgorithm(self.X_in, self.y_in, self.X_val, self.y_val, {"seed": 7})
        other.run()
        self.assertEqual(other.kept_indices(), self.ga.kept_indices())
        self.assertEqual(other.best_fitness, self.ga.best_fitness)

    def test_stops_by_termination_rule(self):
        settings = self.ga.settings
        self.assertTrue(self.ga.generation <= settings["generations"])
        self.assertTrue(self.ga.generation == settings["generations"]
                        or self.ga.stall >= settings["patience"])

    def test_beats_random_subsets(self):
        size = len(self.ga.kept_indices())
        rng = np.random.default_rng(0)
        random_accuracies = []
        for _ in range(5):
            individual = np.zeros(132, dtype=np.int8)
            individual[rng.choice(132, size=size, replace=False)] = 1
            random_accuracies.append(self.ga.accuracy_of(individual))
        self.assertGreater(self.ga.best_accuracy, np.mean(random_accuracies))

    def test_kfold_mode_runs(self):
        ga = GeneticAlgorithm(self.X, self.y, None, None, {"seed": 0, "generations": 3})
        ga.run()
        self.assertEqual(ga.result()["fitness_mode"], "3-fold")
        self.assertEqual(len(ga.history), 4)

    def test_cache_is_used(self):
        ga = GeneticAlgorithm(self.X_in, self.y_in, self.X_val, self.y_val, {"seed": 0})
        ga.initialise()
        before = ga.evaluations
        ga.evaluate(ga.population[0])
        self.assertEqual(ga.evaluations, before)

    def test_invalid_settings(self):
        bad = dict(DEFAULT_SETTINGS, population_size=3)
        self.assertTrue(validate_settings(bad))
        bad = dict(DEFAULT_SETTINGS, mutation_rate=1.5)
        self.assertTrue(validate_settings(bad))
        bad = dict(DEFAULT_SETTINGS, crossover_rate=-0.1)
        self.assertTrue(validate_settings(bad))
        self.assertEqual(validate_settings(dict(DEFAULT_SETTINGS)), [])
        with self.assertRaises(ValueError):
            GeneticAlgorithm(self.X_in, self.y_in, self.X_val, self.y_val, {"population_size": 2})


if __name__ == "__main__":
    unittest.main()
