"""Edge cases from section 7 of the build plan."""

import os
import unittest

import numpy as np
import pandas as pd

from src.ai_engine.genetic_algorithm import DEFAULT_SETTINGS, GeneticAlgorithm, validate_settings
from src.ai_engine.mlp_model import (DiseaseMLP, ModelMismatchError, NoSymptomsError,
                                     diagnose, load_model, load_or_train)
from src.data import loader


TEMP_DIR = os.path.join(loader.PROJECT_DIR, "models", "test_temp")


def make_temp_folder():
    """An empty scratch folder inside models/ (which git ignores)."""
    remove_folder(TEMP_DIR)
    os.makedirs(TEMP_DIR)
    return TEMP_DIR


def remove_folder(folder):
    if os.path.isdir(folder):
        for name in os.listdir(folder):
            os.remove(os.path.join(folder, name))
        os.rmdir(folder)


def copy_file(source, folder):
    with open(source, "rb") as src, open(os.path.join(folder, os.path.basename(source)), "wb") as dst:
        dst.write(src.read())


class FakeModel:
    """Returns fixed probabilities, so the diagnose() rules can be tested exactly."""

    def __init__(self, top3):
        self.top3 = top3

    def predict_top3(self, vector):
        return self.top3


class TestDiagnoseEdgeCases(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        split = loader.load_split()
        cls.symptoms = split["symptoms"]
        cls.mlp = DiseaseMLP().train(split["X_train"], split["y_train"], None, cls.symptoms)

    def vector(self, names):
        v = np.zeros(len(self.symptoms), dtype=np.int8)
        for name in names:
            v[self.symptoms.index(name)] = 1
        return v

    def test_no_symptom(self):
        with self.assertRaises(NoSymptomsError):
            diagnose(self.mlp, np.zeros(len(self.symptoms)))

    def test_one_symptom_low_confidence(self):
        result = diagnose(self.mlp, self.vector(["itching"]))
        self.assertEqual(len(result["top3"]), 3)
        self.assertTrue(any("Low confidence" in note for note in result["notes"]))

    def test_all_symptoms_warning(self):
        result = diagnose(self.mlp, np.ones(len(self.symptoms)))
        self.assertEqual(len(result["top3"]), 3)
        self.assertTrue(any("all 132 symptoms" in note for note in result["notes"]))

    def test_no_clear_match(self):
        fake = FakeModel([("A", 0.25), ("B", 0.20), ("C", 0.10)])
        result = diagnose(fake, self.vector(["itching", "chills", "cough"]))
        self.assertEqual(result["status"], "uncertain")
        self.assertTrue(any("No clear match" in note for note in result["notes"]))
        # The real model on a weak input also gives an uncertain result
        real = diagnose(self.mlp, self.vector(["yellowish_skin", "dark_urine"]))
        self.assertEqual(real["status"], "uncertain")

    def test_clear_match_is_ok(self):
        result = diagnose(self.mlp, self.vector(["itching", "skin_rash", "nodal_skin_eruptions",
                                                 "dischromic _patches"]))
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["top3"][0][0], "Fungal infection")

    def test_similar_diseases_show_alternatives(self):
        result = diagnose(self.mlp, self.vector(["yellowish_skin", "dark_urine", "fatigue",
                                                 "loss_of_appetite", "abdominal_pain"]))
        liver = [d for d, _ in result["top3"] if "epatitis" in d or d == "Jaundice"]
        self.assertGreaterEqual(len(liver), 2)

    def test_close_alternatives_note(self):
        fake = FakeModel([("Hepatitis B", 0.45), ("Hepatitis C", 0.40), ("Jaundice", 0.05)])
        result = diagnose(fake, self.vector(["yellowish_skin", "dark_urine", "fatigue"]))
        self.assertTrue(any("Close alternatives" in note for note in result["notes"]))


class TestFileEdgeCases(unittest.TestCase):

    def setUp(self):
        self.folder = make_temp_folder()
        for name in loader.REQUIRED_FILES:
            copy_file(os.path.join(loader.DEFAULT_DATA_DIR, name), self.folder)

    def tearDown(self):
        remove_folder(self.folder)

    def test_missing_csv(self):
        os.remove(os.path.join(self.folder, "Training.csv"))
        with self.assertRaises(loader.DataFileError) as context:
            loader.load_dataset(self.folder)
        self.assertIn("Training.csv", str(context.exception))
        self.assertEqual(loader.check_files(self.folder), ["Training.csv"])

    def test_renamed_csv(self):
        os.rename(os.path.join(self.folder, "diets.csv"), os.path.join(self.folder, "diet.csv"))
        with self.assertRaises(loader.DataFileError) as context:
            loader.DiseaseInfo(self.folder)
        self.assertIn("diets.csv", str(context.exception))

    def test_renamed_column(self):
        path = os.path.join(self.folder, "description.csv")
        df = pd.read_csv(path).rename(columns={"Description": "Text"})
        df.to_csv(path, index=False)
        with self.assertRaises(loader.DataFileError) as context:
            loader.DiseaseInfo(self.folder)
        self.assertIn("description.csv", str(context.exception))

    def test_disease_missing_from_info_file(self):
        path = os.path.join(self.folder, "description.csv")
        df = pd.read_csv(path)
        df = df[df["Disease"] != "GERD"]
        df.to_csv(path, index=False)
        info = loader.DiseaseInfo(self.folder)
        result = info.get("GERD")
        self.assertEqual(result["description"], loader.NO_INFO)
        self.assertNotEqual(result["medications"], [loader.NO_INFO])   # other files still work


class TestSettingsAndModelEdgeCases(unittest.TestCase):

    def test_invalid_ga_settings(self):
        for key, value in [("population_size", 3), ("mutation_rate", 1.2),
                           ("crossover_rate", -0.5), ("penalty", 2.0), ("generations", 0)]:
            settings = dict(DEFAULT_SETTINGS)
            settings[key] = value
            self.assertTrue(validate_settings(settings), key)
        X = np.random.default_rng(0).integers(0, 2, size=(20, 15))
        y = np.array(["a", "b"] * 10)
        with self.assertRaises(ValueError):
            GeneticAlgorithm(X, y, X, y, {"population_size": 2, "min_genes": 5})

    def test_saved_model_with_different_symptoms_is_ignored(self):
        split = loader.load_split()
        folder = make_temp_folder()
        try:
            path = os.path.join(folder, "model.joblib")
            other_symptoms = list(split["symptoms"])
            other_symptoms[0] = "renamed_symptom"
            DiseaseMLP().train(split["X_train"], split["y_train"], None, other_symptoms).save(path)
            with self.assertRaises(ModelMismatchError):
                load_model(path, split["symptoms"])
            model, message = load_or_train(split["X_train"], split["y_train"],
                                           split["symptoms"], path)
            self.assertEqual(message, "Trained new model")
            self.assertEqual(load_model(path, split["symptoms"]).symptoms, split["symptoms"])
        finally:
            remove_folder(folder)


if __name__ == "__main__":
    unittest.main()
