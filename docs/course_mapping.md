# Course mapping (CS344L Artificial Intelligence Lab)

Every part of the project uses only topics from the 15-week course guide ("W") and the instructor's course log ("log W"). No technique or library outside this list is used.

| Project part | Where in the code | Course topic | Week |
|---|---|---|---|
| Diagnosis system as an intelligent agent (PEAS below) | whole app | Intelligent agents, PEAS, agent types | W2 / log W5 |
| Search for the best symptom subset among 2^132 subsets | `src/ai_engine/genetic_algorithm.py` | Search as optimisation, local search | CLO-1, W3-W4 |
| Genetic Algorithm: population, tournament selection, uniform crossover, bit-flip mutation, elitism, fitness | `genetic_algorithm.py` | Genetic Algorithm | W8 |
| Bernoulli Naive Bayes fitness (Bayes' rule, prior, likelihood, Laplace smoothing, log space) | `src/ai_engine/naive_bayes.py` | Bayesian methods | W15 |
| MLP 128-64 with ReLU, softmax output, backpropagation, Adam (a gradient-descent variant) | `src/ai_engine/mlp_model.py` | Neural networks: Perceptron, MLP, gradient descent, backpropagation | W11 |
| Cleaning names, removing duplicates, stratified 70/30 train/test split, validation slice | `src/data/loader.py` | Data preprocessing, train/test split | W14 |
| Accuracy, macro precision, macro recall, confusion matrix, comparison of three approaches | `src/analysis/compare.py` | Evaluation, classification | W14 |
| Fitness cache (`dict` keyed by the individual's bytes), symptom lists, sets for fast lookups, disease-info dicts | `genetic_algorithm.py`, `loader.py`, `test_loader.py` | Lists, dicts, sets | W1 / log W2-W4 |
| NumPy arrays for individuals and Naive Bayes; Matplotlib charts | all AI modules, `src/analysis/charts.py` | Python, NumPy, Matplotlib | W1 |
| Tkinter GUI, scikit-learn, joblib, Git and GitHub | `src/gui/`, repository | Modern tools | CLO-2 |

## PEAS description of the diagnosis agent

| PEAS | Description |
|---|---|
| **Performance measure** | Accuracy, macro precision and macro recall of the predicted disease; number of symptoms the user must answer (fewer is better) |
| **Environment** | A user with some symptoms; the symptom-disease data files; fully offline desktop |
| **Actuators** | The screen: top 3 diseases with confidence, warnings, description, precautions, medications, diet and workout |
| **Sensors** | The symptom check boxes and search box (keyboard and mouse input) |

Agent type: a **learning agent**. Its performance element (the MLP) is trained from examples, and the GA acts as a problem generator that searches for a better, smaller set of questions to ask. When it predicts, it behaves like a simple reflex agent: it maps the current symptoms to a disease without keeping any memory between users.

## Libraries used and why each is allowed

| Library | Used for | Allowed because |
|---|---|---|
| `tkinter` / `ttk` | GUI | Python standard library |
| `ast`, `json`, `os`, `time` | parsing list strings, saving the GA result, files, timing | Python standard library |
| `unittest` | tests | Python standard library |
| `numpy` | GA, Naive Bayes, data arrays | W1 |
| `pandas` | reading the CSV files | Data preprocessing, W14 |
| `matplotlib` (with `FigureCanvasTkAgg`) | charts inside the window | W1 |
| `scikit-learn` | **only** `MLPClassifier`, `train_test_split` and `sklearn.metrics` | W11, W14 |
| `joblib` | saving the trained model | Saving the model is in the proposal |

The GA and Naive Bayes are written by the group. No GA library (DEAP, PyGAD), no `sklearn.naive_bayes` or `sklearn.feature_selection`, no deep-learning framework, no web framework, no threads and no internet access are used.
