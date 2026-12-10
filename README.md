# AI-Based Disease Detection Through Symptoms

An offline **Python 3 + Tkinter** desktop app that predicts the most likely disease from the symptoms a user selects, and shows a description, precautions, medications, a diet plan and workout suggestions for it.

- A **Genetic Algorithm** (written by the group, NumPy only) selects a compact set of informative symptoms.
- An **MLP neural network** (scikit-learn) predicts the disease and shows the top 3 with their confidence.
- The app **compares** the MLP on all symptoms, on the GA-selected symptoms and on random symptom sets of the same size.

Semester project for **CS344L Artificial Intelligence Lab**, Air University Multan, BS Cyber Security F-24-A, Fall 2026. Instructor: Muhammad Asad Ullah Khalid.

> **Disclaimer:** For health awareness only. Not a medical diagnosis. Consult a doctor.

## Status

| Phase | Work | Status |
|---|---|---|
| 0 | Repository, structure, README skeleton, requirements | Done |
| 1 | Data loader and cleaning, with tests | Planned |
| 2 | GUI shell and Diagnose tab (MLP on all symptoms) | Planned |
| 3 | Naive Bayes, Genetic Algorithm, GA Lab tab | Planned |
| 4 | Comparison and charts | Planned |
| 5 | Edge cases, Data tab, save/load, polish | Planned |
| 6 | Final README, results and course mapping | Planned |

## Screenshots

_Added in Phase 6._

## Install

Python 3.11 or newer is needed.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
python main.py
```

Run the tests with:

```bash
python -m unittest discover tests
```

## How each tab works

_Written in Phase 6._ The window has four tabs: **Diagnose**, **GA Lab**, **Compare** and **Data**.

## Results

_Filled in from `docs/results.md` in Phase 6._

## Project structure

```
main.py                 entry point
data/                   the seven CSV files
models/                 saved model and best GA result (not committed)
src/data/               loading, cleaning, splitting, disease info
src/ai_engine/          Naive Bayes, Genetic Algorithm, MLP
src/analysis/           comparison experiment and charts
src/gui/                Tkinter window and tabs
tests/                  unittest tests
docs/                   proposal, results, course mapping, screenshots
```

## Team

| Member | Reg. ID | Module |
|---|---|---|
| Muhammad Zain (leader) | 242863 | Tkinter GUI, data loading, integration, final report |
| Sharf Udeen | 243689 | Genetic Algorithm, fitness-curve visualisation, GA Lab tab |
| Ahmad Murtaza | 243653 | MLP classifier, info viewer, comparison, testing, charts |

## Course mapping

See [`docs/course_mapping.md`](docs/course_mapping.md) (added in Phase 6).

## Credits

- Data: the public Kaggle symptom-disease prediction dataset (Training.csv and the description, precautions, medications, diets and workout files).
- An earlier student project on the same dataset was used as a reference for the disease-information lookup and the MLP settings. Its web app, saved models and data split were not reused.
