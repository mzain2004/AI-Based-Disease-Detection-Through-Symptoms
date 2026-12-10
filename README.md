# AI-Based Disease Detection Through Symptoms

An offline **Python 3 + Tkinter** desktop app that predicts the most likely disease from the symptoms a user selects. It then shows a description, precautions, medications, a diet plan and workout suggestions for that disease.

- A **Genetic Algorithm**, written by the group in NumPy, selects a compact set of informative symptoms.
- An **MLP neural network** (scikit-learn) predicts the disease and shows the top 3 with their confidence.
- The app **compares** the MLP on all symptoms, on the GA-selected symptoms and on random symptom sets of the same size.

Semester project for **CS344L Artificial Intelligence Lab**, Air University Multan, BS Cyber Security F-24-A, Fall 2026. Instructor: Muhammad Asad Ullah Khalid.

> **Disclaimer:** For health awareness only. Not a medical diagnosis. Consult a doctor.

![Diagnose tab](docs/screenshots/diagnose.png)

## Install

You need **Python 3.11 or newer** (with Tkinter, which the python.org installers include).

```bash
git clone https://github.com/mzain2004/AI-Based-Disease-Detection-Through-Symptoms.git
cd AI-Based-Disease-Detection-Through-Symptoms
python -m venv .venv
# Windows:      .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt
```

On Linux, Tkinter may be a separate package (for example `sudo apt install python3-tk`).

## Run

```bash
python main.py
```

The app works fully offline. On the first start it trains the MLP (under a second) and saves it to `models/mlp_model.joblib`. Later starts load the saved model.

Run the tests (all must pass before every push):

```bash
python -m unittest discover tests
```

Print the dataset summary or the full comparison from the command line:

```bash
python -m src.data.loader
python -m src.analysis.compare
```

## How each tab works

### Diagnose
1. Type in the **search box** to filter the 132 symptoms, then tick the ones you have.
2. Ticked symptoms appear as **chips**. Click a chip to remove it, or press **Clear**.
3. Press **Predict**. The top 3 diseases are shown as confidence bars, and the inner tabs show the **Description, Precautions, Medications, Diet and Workout** of the top disease. The buttons below switch the advice to the 2nd or 3rd disease.
4. **Quick Check** shows only the symptoms the GA selected, so there are fewer questions to answer.

The app warns about unusual inputs: no symptom selected, only 1 or 2 symptoms (low confidence), all symptoms selected (unrealistic), no clear match (top confidence below 30%) and close alternatives (for example hepatitis types).

![Similar diseases](docs/screenshots/diagnose_similar.png)

### GA Lab
Set the population, generations, mutation rate, crossover rate, size penalty, minimum symptoms and seed. You can also choose how fitness is measured. Then:
- **Run** runs one generation per timer tick. The **delay slider** sets the speed.
- **Pause** stops after the current generation. **Step** runs exactly one generation.
- **Reset** clears the run so you can change the settings.

The chart shows the best and average fitness for every generation. The list shows the symptoms kept by the best individual, updated live. When the run ends, the best result is saved to `models/best_ga.json`.

![GA Lab](docs/screenshots/ga_lab.png)

### Compare
**Run comparison** trains the MLP on all 132 symptoms, on the GA symptoms and on 5 random sets of the same size. All of them are tested on the same unseen 30% test set, both as it is and with 50% of each patient's symptoms hidden. The tab shows a results table, a plain-language summary, bar charts and a confusion matrix.

![Compare](docs/screenshots/compare.png)

### Data
Shows the dataset summary (4,920 records, 304 unique patterns, 41 diseases, 132 symptoms) and the unique rows per disease in train and test. You can load a different data folder, retrain the model, or delete the saved GA result.

![Data](docs/screenshots/data.png)

## Results

The test set has 92 unseen rows. The GA uses the proposal's settings and seed 42. The GA keeps 51 of 132 symptoms. Random rows are the mean ± std of 5 random sets of 51 symptoms.

| Approach | Symptoms | Clean test accuracy | 50% symptoms hidden |
|---|---|---|---|
| All symptoms | 132 | 100.0% | 92.4% |
| GA-selected | 51 | **97.8%** | **66.3%** |
| Random, same size | 51 | 86.5% ± 2.2 | 53.5% ± 4.2 |

The GA set clearly beats random sets of the same size, and it keeps almost all of the accuracy with 39% of the symptoms. With fewer symptoms it is less robust when a patient does not report everything. Full numbers, the early-stopping comparison, the fitness-mode choice and the penalty study are in [`docs/results.md`](docs/results.md).

**Important data note:** `Training.csv` has 4,920 rows but only 304 are unique. We remove duplicates **before** the stratified 70/30 split. Otherwise the same rows land in train and test and every model scores a meaningless 100%.

## How it works

| Step | Technique |
|---|---|
| Load and clean the 7 CSV files, remove duplicates, stratified 70/30 split | pandas, `train_test_split` |
| Score a symptom subset quickly | Bernoulli Naive Bayes in NumPy (Bayes' rule, Laplace smoothing, log space) |
| Search the 2^132 subsets | Genetic Algorithm: tournament selection (3), elitism (2), uniform crossover (0.8), bit-flip mutation (0.02), repair to keep ≥ 10 symptoms, fitness = 3-fold NB accuracy − 0.1 × fraction kept |
| Predict the disease | MLP (128, 64), ReLU, Adam, early stopping, softmax output |
| Evaluate | accuracy, macro precision, macro recall, confusion matrix |

## Project structure

```
main.py                     entry point: python main.py
data/                       the seven CSV files
models/                     saved model and best GA result (not committed)
src/data/loader.py          load, clean, dedupe, split, disease info lookup
src/ai_engine/naive_bayes.py        Bernoulli Naive Bayes (GA fitness)
src/ai_engine/genetic_algorithm.py  step-able Genetic Algorithm
src/ai_engine/mlp_model.py          MLP train / predict / top-3 / save / load
src/analysis/compare.py     all vs GA vs random experiment
src/analysis/charts.py      Matplotlib figures used by the GUI
src/gui/                    main window and the four tabs
tests/                      unittest tests (39 tests)
docs/                       proposal, results, course mapping, screenshots
```

## Team

| Member | Reg. ID | Module |
|---|---|---|
| Muhammad Zain (leader) | 242863 | Tkinter GUI, data loading (`loader.py`, `app.py`, `diagnose_tab.py`, `data_tab.py`), integration, final report |
| Sharf Udeen | 243689 | Genetic Algorithm and Naive Bayes fitness (`genetic_algorithm.py`, `naive_bayes.py`), fitness-curve visualisation, GA Lab tab |
| Ahmad Murtaza | 243653 | MLP classifier (`mlp_model.py`), info viewer, comparison (`compare.py`), testing, charts (`charts.py`, `compare_tab.py`) |

## Course mapping

Every part of the project uses only course topics. See [`docs/course_mapping.md`](docs/course_mapping.md) for the full table and the PEAS description. In short: intelligent agents (W2), local search and optimisation (CLO-1), Genetic Algorithm (W8), neural networks (W11), machine learning evaluation (W14), Bayesian methods (W15), and modern tools (CLO-2).

## Credits

- **Data:** the public Kaggle symptom-disease prediction dataset (`Training.csv`, and the description, precautions, medications, diets, workout and symptoms files).
- **Reference:** an earlier student project on the same dataset was used as a reference for the disease-information lookup and the MLP settings (128-64, ReLU, Adam). Its Flask web app, saved models and leaky data split were not reused.
- Approved proposal: [`docs/proposal.pdf`](docs/proposal.pdf). Presentation slides: [`docs/presentation.pptx`](docs/presentation.pptx).
- AI tools: Claude (Anthropic) helped write and document the code. The group reviewed it.

## License

MIT License. See [`LICENSE`](LICENSE).
