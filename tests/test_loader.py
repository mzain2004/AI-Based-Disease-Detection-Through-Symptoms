"""Tests for src/data/loader.py (run: python -m unittest discover tests)."""

import unittest

import numpy as np

from src.data import loader


class TestLoader(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.df, cls.symptoms, cls.diseases = loader.load_dataset()
        cls.split = loader.load_split()

    def test_unique_rows(self):
        self.assertEqual(len(self.df), 304)
        self.assertEqual(len(loader.load_raw_training()), 4920)

    def test_counts(self):
        self.assertEqual(len(self.symptoms), 132)
        self.assertEqual(len(self.diseases), 41)

    def test_names_are_clean(self):
        for name in self.diseases:
            self.assertEqual(name, name.strip())
        self.assertIn("Peptic ulcer disease", self.diseases)
        self.assertIn("(vertigo) Paroymsal Positional Vertigo", self.diseases)

    def test_every_disease_has_info(self):
        info = loader.DiseaseInfo()
        self.assertEqual(info.missing_for(self.diseases), [])
        for disease in self.diseases:
            result = loader.get_disease_info(disease)
            self.assertNotEqual(result["description"], loader.NO_INFO)
            self.assertTrue(len(result["precautions"]) > 0)

    def test_list_columns_are_parsed(self):
        info = loader.get_disease_info("GERD")
        self.assertIsInstance(info["medications"], list)
        self.assertFalse(info["medications"][0].startswith("["))

    def test_unknown_disease_does_not_crash(self):
        result = loader.get_disease_info("Not a disease")
        self.assertEqual(result["description"], loader.NO_INFO)

    def test_split_sizes_and_no_leak(self):
        X_train, X_test = self.split["X_train"], self.split["X_test"]
        self.assertEqual(len(X_train), 212)
        self.assertEqual(len(X_test), 92)
        train_rows = set(row.tobytes() for row in X_train)
        for row in X_test:
            self.assertNotIn(row.tobytes(), train_rows)

    def test_validation_slice_uses_train_only(self):
        X_in, X_val, y_in, y_val = loader.validation_slice(self.split["X_train"], self.split["y_train"])
        self.assertEqual(len(X_in) + len(X_val), 212)
        self.assertEqual(set(y_in), set(self.diseases))

    def test_pretty(self):
        self.assertEqual(loader.pretty("skin_rash"), "Skin rash")
        self.assertEqual(loader.pretty("dischromic _patches"), "Dischromic patches")
        names = [loader.pretty(s) for s in self.symptoms]
        self.assertEqual(len(names), len(set(names)))

    def test_values_are_binary(self):
        self.assertTrue(np.isin(self.split["X_train"], [0, 1]).all())


if __name__ == "__main__":
    unittest.main()
