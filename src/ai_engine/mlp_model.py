"""
MLP (Multi-Layer Perceptron) disease classifier.

Owner: Ahmad Murtaza (second AI technique).

How the network works (course Week 11, Neural Networks)
-------------------------------------------------------
- Input layer : one neuron per symptom we use (0 = absent, 1 = present).
- Hidden layers: 128 neurons, then 64 neurons, each with the ReLU
  activation  relu(z) = max(0, z).
- Output layer: one neuron per disease; softmax turns the outputs into
  probabilities that add up to 1.
- Training: backpropagation computes how much each weight contributed to
  the error (the gradient of the loss), and the optimiser moves every
  weight a small step against its gradient. The optimiser is Adam, which
  is a variant of gradient descent that keeps a running average of past
  gradients so each weight gets its own step size.
- Early stopping: 20% of the training rows are held back; training stops
  when the score on them has not improved for 20 epochs.

scikit-learn is used only for MLPClassifier (allowed by the course rules).
"""

import os
import time

import joblib
import numpy as np
import sklearn
from sklearn.neural_network import MLPClassifier

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_MODEL_PATH = os.path.join(PROJECT_DIR, "models", "mlp_model.joblib")


class ModelMismatchError(Exception):
    """The saved model was trained on a different symptom list."""


def make_classifier(early_stopping=True, random_state=42):
    """Create an untrained MLP with the settings from the proposal."""
    return MLPClassifier(
        hidden_layer_sizes=(128, 64),   # two hidden layers
        activation="relu",              # ReLU in the hidden layers
        solver="adam",                  # Adam = gradient descent variant
        early_stopping=early_stopping,
        validation_fraction=0.2,
        n_iter_no_change=20,
        max_iter=1000,
        random_state=random_state,
    )


class DiseaseMLP:
    """Wraps MLPClassifier and remembers which symptom columns it uses."""

    def __init__(self, early_stopping=True, random_state=42):
        self.early_stopping = early_stopping
        self.random_state = random_state
        self.model = None
        self.feature_idx = None     # indices of the symptom columns used
        self.symptoms = None        # full symptom list of the dataset
        self.train_time = 0.0       # seconds
        self.classes = None         # disease names, set after training

    # ------------------------------------------------------------------
    def train(self, X, y, feature_idx=None, symptoms=None):
        """Train on the rows X (all 132 columns) using only feature_idx columns.

        feature_idx=None means "use every symptom".
        """
        if feature_idx is None:
            feature_idx = np.arange(X.shape[1])
        self.feature_idx = np.array(feature_idx, dtype=int)
        self.symptoms = list(symptoms) if symptoms is not None else None

        self.model = make_classifier(self.early_stopping, self.random_state)
        start = time.time()
        self.model.fit(X[:, self.feature_idx], y)     # backpropagation happens here
        self.train_time = time.time() - start
        self.classes = list(self.model.classes_)     # disease names in output order
        return self

    def predict_proba(self, X):
        """Probabilities for each disease. X has all 132 columns."""
        X = np.atleast_2d(X)
        return self.model.predict_proba(X[:, self.feature_idx])

    def predict(self, X):
        X = np.atleast_2d(X)
        return self.model.predict(X[:, self.feature_idx])

    def score(self, X, y):
        """Accuracy on (X, y)."""
        return float(np.mean(self.predict(X) == np.asarray(y)))

    def predict_top3(self, vector):
        """Return [(disease, probability), ...] for the 3 most likely diseases."""
        probabilities = self.predict_proba(vector)[0]
        order = np.argsort(probabilities)[::-1][:3]      # highest first
        return [(self.model.classes_[i], float(probabilities[i])) for i in order]

    # ------------------------------------------------------------------
    def save(self, path=DEFAULT_MODEL_PATH):
        """Save the model together with the information needed to reuse it."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        package = {
            "model": self.model,
            "symptoms": self.symptoms,
            "feature_idx": [int(i) for i in self.feature_idx],
            "classes": self.classes,
            "early_stopping": self.early_stopping,
            "train_time": self.train_time,
            "sklearn_version": sklearn.__version__,
        }
        joblib.dump(package, path)


def load_model(path=DEFAULT_MODEL_PATH, expected_symptoms=None):
    """Load a saved model. Refuses a model built on a different symptom list."""
    package = joblib.load(path)
    if expected_symptoms is not None and package.get("symptoms") != list(expected_symptoms):
        raise ModelMismatchError("The saved model uses a different symptom list.")
    if package.get("sklearn_version") != sklearn.__version__:
        raise ModelMismatchError("The saved model was made with scikit-learn "
                                 + str(package.get("sklearn_version")))
    mlp = DiseaseMLP(early_stopping=package["early_stopping"])
    mlp.model = package["model"]
    mlp.symptoms = package["symptoms"]
    mlp.feature_idx = np.array(package["feature_idx"], dtype=int)
    mlp.classes = list(package["classes"])
    mlp.train_time = package.get("train_time", 0.0)
    return mlp


def load_or_train(X_train, y_train, symptoms, path=DEFAULT_MODEL_PATH):
    """Use the saved model if it matches the data; otherwise train and save a new one.

    Returns (model, message) where message says what happened.
    """
    if os.path.isfile(path):
        try:
            return load_model(path, symptoms), "Loaded saved model"
        except Exception:
            pass   # wrong symptom list, old version or damaged file: retrain
    mlp = DiseaseMLP().train(X_train, y_train, None, symptoms)
    try:
        mlp.save(path)
    except OSError:
        pass       # read-only folder: keep the model in memory only
    return mlp, "Trained new model"


# ----------------------------------------------------------------------
# Turning a prediction into a result for the user (edge cases, section 7)
# ----------------------------------------------------------------------

NO_CLEAR_MATCH = 0.30        # top probability below this = "no clear match"
FEW_SYMPTOMS = 2             # 1-2 symptoms = low confidence note
MAX_REAL_SYMPTOMS = 17       # no patient record has more than 17 symptoms
CLOSE_RATIO = 0.5            # 2nd disease at least half as likely as the 1st


class NoSymptomsError(Exception):
    """Raised when Predict is pressed with no symptom selected."""


def diagnose(mlp, vector):
    """Predict from a 0/1 symptom vector and add notes for unusual inputs.

    Returns a dict:
        top3   - [(disease, probability)] x 3
        status - "ok", "uncertain" (no clear match)
        notes  - list of messages to show the user
    """
    vector = np.asarray(vector).ravel()
    count = int(vector.sum())
    if count == 0:
        raise NoSymptomsError("Please select at least one symptom.")

    top3 = mlp.predict_top3(vector)
    notes = []
    status = "ok"

    if count <= FEW_SYMPTOMS:
        notes.append("Low confidence: only %d symptom(s) selected. "
                     "Add more symptoms for a better prediction." % count)
    if count == len(vector):
        notes.append("Warning: all %d symptoms are selected. No real patient has "
                     "every symptom, so this result is not meaningful." % count)
    elif count > MAX_REAL_SYMPTOMS:
        notes.append("Warning: %d symptoms selected; records in the data have at "
                     "most %d. The input looks unrealistic." % (count, MAX_REAL_SYMPTOMS))
    if top3[0][1] < NO_CLEAR_MATCH:
        status = "uncertain"
        notes.append("No clear match: these symptoms do not fit any one disease well. "
                     "The top 3 below are only uncertain guesses.")
    elif len(top3) > 1 and top3[1][1] >= CLOSE_RATIO * top3[0][1]:
        notes.append("Close alternatives: %s and %s are both likely. "
                     "A doctor can tell them apart." % (top3[0][0], top3[1][0]))
    return {"top3": top3, "status": status, "notes": notes, "count": count}
