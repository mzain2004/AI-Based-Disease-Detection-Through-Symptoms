# Results

All numbers below come from this repository's code with fixed seeds, so anyone can reproduce them. The main table is printed by:

```bash
python -m src.analysis.compare
```

## 1. Data and evaluation protocol

| Item | Value |
|---|---|
| Records in `Training.csv` | 4,920 |
| Unique symptom patterns | **304** (the other 4,616 rows are exact duplicates) |
| Diseases / symptoms | 41 / 132 |
| Unique rows per disease | 5 to 10 |
| Training part (70%, stratified, seed 42) | 212 rows |
| Test part (30%) | 92 rows, never seen by the GA or during training |

**Why we remove duplicates first.** If the 4,920 rows are split directly, the same symptom pattern lands in both train and test, so every model scores 100% and the comparison means nothing. The earlier student project had this problem. We remove duplicates first, then split.

**Two tests.**
- *Clean*: the 92 test rows as they are.
- *50% hidden*: in every test row, half of the symptoms that are present are hidden (set to 0, seeded). Real patients rarely report every symptom. The full model is close to 100% on the clean test, so this harder test shows the real differences between the symptom sets.

## 2. Genetic Algorithm run (proposal settings)

Population 30, tournament size 3, elitism 2, uniform crossover 0.8, bit-flip mutation 0.02, penalty 0.1, at least 10 symptoms, 40 generations or 10 without improvement, seed 42.

| Result | Value |
|---|---|
| Generations run | 40 (the best fitness was still improving slowly, so the patience rule never triggered) |
| Symptoms kept | **51 of 132** (39%) |
| Best fitness | 0.8924 |
| Naive Bayes accuracy (3-fold, inside training part) | 93.1% |
| Run time | about 3 seconds (about 1,100 Naive Bayes fits; repeated individuals come from the fitness cache) |

![GA Lab](screenshots/ga_lab.png)

## 3. Main comparison (MLP 128-64, ReLU, Adam, early stopping)

Every MLP is trained on the same 212 training rows and tested on the same 92 test rows. Random rows are the mean ± standard deviation of 5 random symptom sets of the same size as the GA set (seeds 0 to 4).

| Test | Approach | Symptoms | Accuracy | Macro precision | Macro recall | Train time |
|---|---|---|---|---|---|---|
| Clean | All symptoms | 132 | **100.0%** | 100.0% | 100.0% | 0.26 s |
| Clean | GA-selected | 51 | **97.8%** | 98.6% | 98.0% | 0.23 s |
| Clean | Random (5 seeds) | 51 | 86.5% ± 2.2 | 84.4% ± 4.4 | 84.6% ± 2.3 | 0.28 s |
| 50% hidden | All symptoms | 132 | **92.4%** | 92.0% | 92.7% | 0.26 s |
| 50% hidden | GA-selected | 51 | **66.3%** | 72.0% | 69.9% | 0.23 s |
| 50% hidden | Random (5 seeds) | 51 | 53.5% ± 4.2 | 58.6% ± 7.7 | 53.5% ± 4.7 | 0.28 s |

Training times are measured on the development machine and change a little between runs.

![Compare tab](screenshots/compare.png)

### What this shows

1. **The GA chooses well.** With the same number of symptoms (51), the GA set beats random sets by **+11.3 points** on the clean test and **+12.8 points** with half the symptoms hidden. The GA set is above the random mean by more than 5 standard deviations on the clean test.
2. **The GA keeps almost all the accuracy with 39% of the symptoms**: 97.8% against 100% for all 132 symptoms on the clean test.
3. **Where it struggles: missing symptoms.** When half of a patient's symptoms are hidden, the GA set drops to 66.3% while all symptoms still give 92.4%. A smaller symptom set has fewer "backup" clues: if the patient does not report one of the kept symptoms, there are fewer others to replace it. So the GA set is best for a quick first check (Quick Check mode), and the full list is better for the final prediction. That is why the Diagnose tab uses the all-symptom model.

## 4. Early stopping: with and without

| Setting | Clean: all / GA / random | 50% hidden: all / GA / random | Train time (all) |
|---|---|---|---|
| `early_stopping=True` (proposal) | 100.0 / 97.8 / 86.5 ± 2.2 | 92.4 / 66.3 / 53.5 ± 4.2 | 0.26 s |
| `early_stopping=False` | 100.0 / 94.6 / 83.3 ± 4.1 | 95.7 / 63.0 / 48.7 ± 8.5 | 0.64 s |

Over 5 different MLP seeds on all symptoms, the clean test accuracy was 98.3% on average with early stopping (94.6% to 100%) and 100% without it.

**Decision: keep early stopping** (the proposal's setting). The drop is small (about 1.7 points on average on the clean test, 3.3 points on the hidden test for the full model). Training is about 2.5 times faster, and the GA and random sets do as well or better. Early stopping holds back 20% of the only 212 training rows, which explains the small loss.

## 5. GA fitness: validation slice vs 3-fold

The proposal measures fitness on a validation slice: 25% of the training part, about 53 rows, so only 1 or 2 rows per disease. We ran the GA both ways with 5 seeds and then tested an MLP on the GA set (clean test).

| Fitness measured by | Seeds | Symptoms kept | Fitness accuracy (inside training) | MLP test accuracy on GA set |
|---|---|---|---|---|
| Validation slice (53 rows) | 42, 1, 2, 3, 4 | 36 to 48 | 92.5% to 96.2% | 83.7% to 94.6% (mean 88.5%) |
| 3-fold inside training part (212 rows) | 42, 1, 2, 3, 4 | 49 to 55 | 92.2% to 93.8% | 89.1% to 97.8% (mean 95.2%) |

With the small validation slice the GA *over-fits* those 53 rows: its fitness says 96% but the chosen set scores lower on unseen data, and the result depends strongly on the seed. Following the build plan, **we switched the default fitness to 3-fold stratified accuracy inside the training part**. The test set is still never used. The validation-slice mode is still available in the GA Lab tab ("Fitness measured by"), so both can be demonstrated.

## 6. Effect of the size penalty (3-fold fitness, seed 42)

| Penalty | Symptoms kept | GA set: clean / hidden | Random same size: clean / hidden |
|---|---|---|---|
| 0.1 (proposal) | 51 | 97.8% / 66.3% | 84.6% / 55.4% |
| 0.3 | 44 | 92.4% / 58.7% | 82.4% / 49.3% |
| 0.5 | 37 | 82.6% / 47.8% | 77.4% / 46.3% |
| 1.0 | 28 | 85.9% / 45.7% | 55.4% / 30.4% |

A higher penalty gives a smaller set, and accuracy goes down. At every size the GA set beats random sets of the same size. For reference, random sets of 20 symptoms give 36.5% and random sets of 10 give 22.8% on the clean test (5 seeds).

## 7. Confusion matrix

The confusion matrix of the all-symptom MLP on the 50%-hidden test is shown in the Compare tab. Most mistakes are between diseases with overlapping symptoms, for example the hepatitis types and jaundice.

![Confusion matrix](screenshots/confusion_matrix.png)

## 8. Limitations and honest notes

- 304 unique rows is a small dataset: one test row is worth about 1.1 accuracy points, so differences of 1 to 2 points are within noise.
- The GA reached the 40-generation limit in every run while still improving slowly; more generations would give a slightly better set.
- `fluid_overload` is a column that is 0 in every row (the real symptom is the duplicate column `fluid_overload.1`). The GA sometimes keeps this useless column because the size penalty for one symptom (0.1/132 ≈ 0.0008) is tiny. A stronger penalty removes it.
- This is a teaching project on a public dataset. **It is not a medical diagnosis.**
