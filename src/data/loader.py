"""
Data loading and cleaning for the disease detection project.

Owner: Muhammad Zain (data loading).

What this module does
---------------------
1. Reads Training.csv (one 0/1 column per symptom + the 'prognosis' column).
2. Cleans the disease names (trailing spaces, small typos between files).
3. Removes duplicate rows. Training.csv has 4,920 rows but only 304 are
   unique; the rest are exact copies. If we split before removing them,
   the same row ends up in both train and test and every model scores
   100%, which would make our comparison meaningless.
4. Splits the unique rows into a stratified 70% train / 30% test set.
5. Looks up the description, precautions, medications, diet and workout
   for a disease (the "health information" shown in the GUI).

Course link: data preprocessing and train/test split (Week 14),
lists / dicts / sets (Weeks 1-4).
"""

import ast
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------

# Default data folder: <project>/data
PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_DATA_DIR = os.path.join(PROJECT_DIR, "data")

# The seven files the project needs (file name -> what it holds)
REQUIRED_FILES = {
    "Training.csv": "symptom table with the prognosis column",
    "description.csv": "disease descriptions",
    "precautions_df.csv": "disease precautions",
    "medications.csv": "disease medications",
    "diets.csv": "disease diets",
    "workout_df.csv": "disease workouts",
    "symptoms_df.csv": "symptoms listed per disease",
}

# Disease names that are spelled differently in different files.
# Every name we read goes through clean_disease_name(), which uses this dict.
NAME_FIXES = {
    "Peptic ulcer diseae": "Peptic ulcer disease",
    "(vertigo) Paroymsal  Positional Vertigo": "(vertigo) Paroymsal Positional Vertigo",
}

# A few symptom column names are not tidy in the original CSV.
# We keep the original names inside the program and only fix the display text.
PRETTY_FIXES = {
    "fluid_overload": "Fluid overload (unused column)",
    "fluid_overload.1": "Fluid overload",
}

RANDOM_STATE = 42
TEST_SIZE = 0.30
NO_INFO = "No information available"


class DataFileError(Exception):
    """Raised when a CSV file is missing or does not have the expected columns."""


# ----------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------

def clean_disease_name(name):
    """Strip spaces and fix known typos, so every file uses the same name."""
    name = str(name).strip()
    if name in NAME_FIXES:
        name = NAME_FIXES[name]
    return name


def pretty(symptom):
    """Turn a column name like 'skin_rash' into display text 'Skin rash'."""
    if symptom in PRETTY_FIXES:
        return PRETTY_FIXES[symptom]
    text = symptom.replace("_", " ")
    text = " ".join(text.split())      # collapse double spaces
    return text[:1].upper() + text[1:]


def _read_csv(data_dir, file_name, needed_columns):
    """Read one CSV file and check that it has the columns we need.

    Gives a clear error that names the file instead of a long traceback.
    """
    path = os.path.join(data_dir, file_name)
    if not os.path.isfile(path):
        raise DataFileError("Missing data file: " + file_name +
                            " (" + REQUIRED_FILES.get(file_name, "data file") + ")"
                            + " was not found in " + data_dir)
    try:
        df = pd.read_csv(path)
    except Exception as error:
        raise DataFileError("Could not read " + file_name + ": " + str(error))

    # Drop junk index columns such as 'Unnamed: 0' and 'Unnamed: 0.1'
    junk = [c for c in df.columns if str(c).startswith("Unnamed")]
    df = df.drop(columns=junk)

    for column in needed_columns:
        if column not in df.columns:
            raise DataFileError(file_name + " has no '" + column + "' column. "
                                "Was the file renamed or edited?")
    return df


def _parse_list(text):
    """medications.csv and diets.csv store lists as text: "['A', 'B']".

    ast.literal_eval safely turns that text back into a Python list.
    """
    if not isinstance(text, str) or text.strip() == "":
        return []
    try:
        value = ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return [text.strip()]
    if isinstance(value, (list, tuple)):
        return [str(item).strip() for item in value if str(item).strip() != ""]
    return [str(value).strip()]


# ----------------------------------------------------------------------
# Main functions
# ----------------------------------------------------------------------

def check_files(data_dir=DEFAULT_DATA_DIR):
    """Return a list of required files that are missing (empty list = all fine)."""
    missing = []
    for file_name in REQUIRED_FILES:
        if not os.path.isfile(os.path.join(data_dir, file_name)):
            missing.append(file_name)
    return missing


def load_raw_training(data_dir=DEFAULT_DATA_DIR):
    """Read Training.csv with cleaned disease names but WITHOUT removing duplicates."""
    df = _read_csv(data_dir, "Training.csv", ["prognosis"])
    df["prognosis"] = df["prognosis"].apply(clean_disease_name)
    return df


def load_dataset(data_dir=DEFAULT_DATA_DIR):
    """Load, clean and deduplicate Training.csv.

    Returns:
        df        - DataFrame of unique rows (symptom columns + 'prognosis')
        symptoms  - list of the 132 symptom column names (original names)
        diseases  - sorted list of the 41 disease names
    """
    raw = load_raw_training(data_dir)
    symptoms = [c for c in raw.columns if c != "prognosis"]

    # Symptom values must be 0 or 1
    values = raw[symptoms].to_numpy()
    if not np.isin(values, [0, 1]).all():
        raise DataFileError("Training.csv must contain only 0/1 symptom values.")

    # Remove exact duplicate rows (4,920 rows -> 304 unique patterns)
    df = raw.drop_duplicates().reset_index(drop=True)
    diseases = sorted(df["prognosis"].unique())
    return df, symptoms, diseases


def dataset_summary(data_dir=DEFAULT_DATA_DIR):
    """Numbers shown in the Data tab and printed by `python -m src.data.loader`."""
    raw = load_raw_training(data_dir)
    df, symptoms, diseases = load_dataset(data_dir)
    unique_per_disease = df["prognosis"].value_counts()
    return {
        "total_rows": len(raw),
        "unique_rows": len(df),
        "duplicate_rows": len(raw) - len(df),
        "num_diseases": len(diseases),
        "num_symptoms": len(symptoms),
        "rows_per_disease": int(raw["prognosis"].value_counts().iloc[0]),
        "unique_per_disease_min": int(unique_per_disease.min()),
        "unique_per_disease_max": int(unique_per_disease.max()),
        "unique_per_disease": unique_per_disease.sort_index().to_dict(),
    }


def get_xy(df, symptoms):
    """Split a DataFrame into the input matrix X (0/1) and the label array y."""
    X = df[symptoms].to_numpy(dtype=np.int8)
    y = df["prognosis"].to_numpy()
    return X, y


def split_data(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE):
    """Stratified 70/30 split of the UNIQUE rows.

    'stratify=y' keeps the same share of each disease in train and test.
    Returns X_train, X_test, y_train, y_test.
    """
    return train_test_split(X, y, test_size=test_size,
                            random_state=random_state, stratify=y)


def validation_slice(X_train, y_train, random_state=RANDOM_STATE):
    """Split the TRAINING part again into inner-train (75%) and validation (25%).

    The GA fitness uses this validation slice, so the 30% test set is never
    seen until the final comparison.
    Returns X_inner, X_val, y_inner, y_val.
    """
    return train_test_split(X_train, y_train, test_size=0.25,
                            random_state=random_state, stratify=y_train)


def load_split(data_dir=DEFAULT_DATA_DIR):
    """Convenience: load the data and return everything most modules need."""
    df, symptoms, diseases = load_dataset(data_dir)
    X, y = get_xy(df, symptoms)
    X_train, X_test, y_train, y_test = split_data(X, y)
    return {
        "symptoms": symptoms,
        "diseases": diseases,
        "X_train": X_train, "X_test": X_test,
        "y_train": y_train, "y_test": y_test,
    }


# ----------------------------------------------------------------------
# Disease information (description, precautions, medications, diet, workout)
# ----------------------------------------------------------------------

class DiseaseInfo:
    """Reads the five information files once and answers lookups.

    Information is kept in plain dictionaries: disease name -> value.
    """

    def __init__(self, data_dir=DEFAULT_DATA_DIR):
        self.descriptions = {}
        self.precautions = {}
        self.medications = {}
        self.diets = {}
        self.workouts = {}

        df = _read_csv(data_dir, "description.csv", ["Disease", "Description"])
        for _, row in df.iterrows():
            self.descriptions[clean_disease_name(row["Disease"])] = str(row["Description"]).strip()

        df = _read_csv(data_dir, "precautions_df.csv", ["Disease"])
        precaution_columns = [c for c in df.columns if c.startswith("Precaution")]
        for _, row in df.iterrows():
            items = []
            for column in precaution_columns:
                value = row[column]
                # precautions_df.csv has 2 empty cells; skip them
                if isinstance(value, str) and value.strip() != "":
                    items.append(value.strip())
            self.precautions[clean_disease_name(row["Disease"])] = items

        df = _read_csv(data_dir, "medications.csv", ["Disease", "Medication"])
        for _, row in df.iterrows():
            self.medications[clean_disease_name(row["Disease"])] = _parse_list(row["Medication"])

        df = _read_csv(data_dir, "diets.csv", ["Disease", "Diet"])
        for _, row in df.iterrows():
            self.diets[clean_disease_name(row["Disease"])] = _parse_list(row["Diet"])

        # workout_df.csv has one row per tip, so we collect them in a list
        df = _read_csv(data_dir, "workout_df.csv", ["disease", "workout"])
        for _, row in df.iterrows():
            name = clean_disease_name(row["disease"])
            if name not in self.workouts:
                self.workouts[name] = []
            tip = str(row["workout"]).strip()
            if tip != "" and tip != "nan":
                self.workouts[name].append(tip)

    def get(self, disease):
        """Return all information for one disease. Never crashes."""
        name = clean_disease_name(disease)
        return {
            "description": self.descriptions.get(name, NO_INFO),
            "precautions": self.precautions.get(name) or [NO_INFO],
            "medications": self.medications.get(name) or [NO_INFO],
            "diet": self.diets.get(name) or [NO_INFO],
            "workout": self.workouts.get(name) or [NO_INFO],
        }

    def missing_for(self, diseases):
        """List (disease, section) pairs that have no information."""
        missing = []
        sections = [("description", self.descriptions), ("precautions", self.precautions),
                    ("medications", self.medications), ("diet", self.diets),
                    ("workout", self.workouts)]
        for disease in diseases:
            for section_name, table in sections:
                if disease not in table:
                    missing.append((disease, section_name))
        return missing


_info_cache = {}


def get_disease_info(disease, data_dir=DEFAULT_DATA_DIR):
    """Look up the health information for one disease (files are read once)."""
    if data_dir not in _info_cache:
        _info_cache[data_dir] = DiseaseInfo(data_dir)
    return _info_cache[data_dir].get(disease)


# ----------------------------------------------------------------------
# Print a data summary:  python -m src.data.loader
# ----------------------------------------------------------------------

if __name__ == "__main__":
    summary = dataset_summary()
    print("Dataset summary")
    print("  Total records       :", summary["total_rows"])
    print("  Unique patterns     :", summary["unique_rows"])
    print("  Exact duplicates    :", summary["duplicate_rows"])
    print("  Diseases            :", summary["num_diseases"])
    print("  Symptoms            :", summary["num_symptoms"])
    print("  Records per disease :", summary["rows_per_disease"])
    print("  Unique rows/disease : %d to %d" % (summary["unique_per_disease_min"],
                                                summary["unique_per_disease_max"]))
    split = load_split()
    print("  Train / test rows   : %d / %d" % (len(split["y_train"]), len(split["y_test"])))
    info = DiseaseInfo()
    print("  Missing info entries:", len(info.missing_for(split["diseases"])))
