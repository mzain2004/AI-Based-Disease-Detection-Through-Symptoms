"""
Compare three ways of choosing the MLP's input symptoms.

Owner: Ahmad Murtaza (comparison and testing).

    (a) ALL    - all 132 symptoms
    (b) GA     - the symptoms chosen by the Genetic Algorithm
    (c) RANDOM - random symptom sets of the same size as (b), 5 seeds,
                 reported as mean +/- standard deviation

All three MLPs are trained on the same 70% training part and tested on the
same 30% test part, which no model or GA has seen before.

Two tests
---------
clean   : the test rows exactly as they are.
partial : for every test row, 50% of its present symptoms are hidden
          (set to 0) with a fixed seed. Real patients rarely report every
          symptom, and the clean test is almost 100% for the full model,
          so this harder test shows the real differences.

Metrics: accuracy, macro precision, macro recall (course Week 14), number
of symptoms and training time.

The work is split into small "jobs" (one MLP each) so the GUI can run one
job per timer tick with root.after() and the window never freezes.
"""

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score

from src.ai_engine.mlp_model import DiseaseMLP

NUM_RANDOM_SEEDS = 5
HIDE_FRACTION = 0.5
HIDE_SEED = 42


def hide_symptoms(X, fraction=HIDE_FRACTION, seed=HIDE_SEED):
    """Return a copy of X where `fraction` of each row's present symptoms are set to 0.

    At least one symptom always stays, so no row becomes empty.
    """
    rng = np.random.default_rng(seed)
    X_hidden = np.array(X, copy=True)
    for row in range(len(X_hidden)):
        present = np.flatnonzero(X_hidden[row])
        num_hide = int(len(present) * fraction)          # rounds down
        num_hide = min(num_hide, len(present) - 1)
        if num_hide > 0:
            hidden = rng.choice(present, size=num_hide, replace=False)
            X_hidden[row, hidden] = 0
    return X_hidden


def evaluate(model, X, y):
    """Accuracy, macro precision and macro recall of a trained model."""
    predicted = model.predict(X)
    return {
        "accuracy": float(accuracy_score(y, predicted)),
        "precision": float(precision_score(y, predicted, average="macro", zero_division=0)),
        "recall": float(recall_score(y, predicted, average="macro", zero_division=0)),
    }


def random_subset(num_features, size, seed):
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(num_features, size=size, replace=False))


def _average(results):
    """Mean and standard deviation of a list of metric dicts."""
    summary = {}
    for key in results[0]:
        values = [r[key] for r in results]
        summary[key] = float(np.mean(values))
        summary[key + "_std"] = float(np.std(values))
    return summary


class Comparison:
    """Runs the comparison one MLP at a time.

    Usage:
        comparison = Comparison(split, ga_indices)
        while not comparison.is_finished():
            comparison.step()
        results = comparison.results()
    """

    def __init__(self, split, ga_indices, num_random=NUM_RANDOM_SEEDS, early_stopping=True):
        self.split = split
        self.ga_indices = np.array(sorted(ga_indices), dtype=int)
        self.num_features = split["X_train"].shape[1]
        self.early_stopping = early_stopping
        self.X_partial = hide_symptoms(split["X_test"])

        # The list of jobs: (approach name, feature indices, seed)
        self.jobs = [("all", np.arange(self.num_features), None),
                     ("ga", self.ga_indices, None)]
        for seed in range(num_random):
            self.jobs.append(("random", random_subset(self.num_features,
                                                      len(self.ga_indices), seed), seed))
        self.done = []           # one record per finished job
        self.confusion = None    # confusion matrix of the "all" model (partial test)

    def is_finished(self):
        return len(self.done) == len(self.jobs)

    def progress_text(self):
        if self.is_finished():
            return "Finished"
        name, _, seed = self.jobs[len(self.done)]
        label = {"all": "all symptoms", "ga": "GA symptoms",
                 "random": "random set %d of %d" % ((seed or 0) + 1, len(self.jobs) - 2)}[name]
        return "Training MLP on %s (%d of %d)" % (label, len(self.done) + 1, len(self.jobs))

    def step(self):
        """Train and test ONE MLP."""
        name, features, seed = self.jobs[len(self.done)]
        split = self.split
        model = DiseaseMLP(early_stopping=self.early_stopping)
        model.train(split["X_train"], split["y_train"], features)
        record = {
            "name": name,
            "seed": seed,
            "num_symptoms": len(features),
            "train_time": model.train_time,
            "clean": evaluate(model, split["X_test"], split["y_test"]),
            "partial": evaluate(model, self.X_partial, split["y_test"]),
        }
        if name == "all":
            self.class_names = model.classes
            predicted = model.predict(self.X_partial)
            self.confusion = confusion_matrix(split["y_test"], predicted, labels=model.classes)
        self.done.append(record)
        return record

    def results(self):
        """Combine the finished jobs into one dict for the table and the charts."""
        summary = {}
        for name in ("all", "ga", "random"):
            records = [r for r in self.done if r["name"] == name]
            if not records:
                continue
            summary[name] = {
                "num_symptoms": records[0]["num_symptoms"],
                "train_time": float(np.mean([r["train_time"] for r in records])),
                "train_time_std": float(np.std([r["train_time"] for r in records])),
                "clean": _average([r["clean"] for r in records]),
                "partial": _average([r["partial"] for r in records]),
                "runs": len(records),
            }
        summary["test_rows"] = int(len(self.split["y_test"]))
        summary["train_rows"] = int(len(self.split["y_train"]))
        return summary


def run_comparison(split, ga_indices, num_random=NUM_RANDOM_SEEDS, early_stopping=True):
    """Run every job at once (used by tests and the command line)."""
    comparison = Comparison(split, ga_indices, num_random, early_stopping)
    while not comparison.is_finished():
        comparison.step()
    return comparison


def results_table_rows(results):
    """Rows for the Treeview table: one row per approach and test."""
    rows = []
    names = {"all": "All symptoms", "ga": "GA-selected", "random": "Random x5"}
    for test, test_label in (("clean", "Clean"), ("partial", "Hidden 50%")):
        for key in ("all", "ga", "random"):
            if key not in results:
                continue
            row = results[key]
            metrics = row[test]

            def show(metric):
                text = "%.1f%%" % (metrics[metric] * 100)
                if row["runs"] > 1:
                    text += " ± %.1f" % (metrics[metric + "_std"] * 100)
                return text

            rows.append((test_label, names[key], row["num_symptoms"], show("accuracy"),
                         show("precision"), show("recall"), "%.2f s" % row["train_time"]))
    return rows


# ----------------------------------------------------------------------
# Command line:  python -m src.analysis.compare
# Runs the GA with the default settings, then the full comparison, and
# prints the numbers used in docs/results.md.
# ----------------------------------------------------------------------
if __name__ == "__main__":
    from src.ai_engine.genetic_algorithm import GeneticAlgorithm
    from src.data import loader

    split = loader.load_split()
    ga = GeneticAlgorithm(split["X_train"], split["y_train"], None, None,
                          {"seed": 42}, split["symptoms"])
    ga.run()
    print("GA: %d generations, %d symptoms kept, fitness %.4f, 3-fold NB accuracy %.1f%%"
          % (ga.generation, len(ga.kept_indices()), ga.best_fitness, ga.best_accuracy * 100))
    for flag in (True, False):
        comparison = run_comparison(split, ga.kept_indices(), early_stopping=flag)
        print("\nEarly stopping =", flag)
        print("%-11s %-20s %4s %16s %16s %16s %8s" % ("Test", "Approach", "N", "Accuracy",
                                                    "Precision", "Recall", "Time"))
        for row in results_table_rows(comparison.results()):
            print("%-11s %-20s %4s %16s %16s %16s %8s" % row)
