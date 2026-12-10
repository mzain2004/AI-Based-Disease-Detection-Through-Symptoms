"""
Genetic Algorithm for symptom (feature) selection, written with NumPy only.

Owner: Sharf Udeen (core technique).

The search problem (course Week 8 + CLO-1 local search / optimisation)
---------------------------------------------------------------------
There are 132 symptoms, so there are 2^132 possible symptom subsets. We
cannot try them all. A GA keeps a POPULATION of candidate subsets and
improves it generation by generation, like natural selection:

    1. initialise   - random individuals (each with >= 10 symptoms on)
    2. evaluate     - fitness of every individual
    3. select       - tournament selection picks good parents
    4. crossover    - uniform crossover mixes two parents
    5. mutate       - bit-flip mutation makes small random changes
    6. repair       - make sure at least 10 symptoms stay on
    7. elitism      - the best 2 individuals are copied unchanged
    8. repeat until 40 generations, or 10 generations without improvement

Individual: a NumPy array of 0/1 genes, one gene per symptom; 1 = keep it.

Fitness:
    fitness = Naive Bayes accuracy using only the kept symptoms
              - penalty * (number kept / 132)
So two subsets with the same accuracy: the smaller one wins.

The class is "step-able": the GUI calls step() once per timer tick, so the
window never freezes and the user can Run, Pause or Step.
"""

import numpy as np

from src.ai_engine.naive_bayes import BernoulliNaiveBayes

# Settings from the project proposal (all can be changed in the GA Lab tab)
# Chance that a gene is 1 in a new random individual (about 20 of 132)
INIT_DENSITY = 0.15

DEFAULT_SETTINGS = {
    "population_size": 30,
    "generations": 40,
    "patience": 10,           # stop after 10 generations without improvement
    "tournament_size": 3,
    "elitism": 2,
    "crossover_rate": 0.8,
    "mutation_rate": 0.02,    # chance to flip each gene
    "penalty": 0.1,           # weight of the "fraction of symptoms kept" penalty
    "min_genes": 10,          # at least 10 symptoms must stay on
    "seed": 42,
    "folds": 3,               # used only when no validation slice is given
}


def validate_settings(settings, num_genes=132):
    """Return a list of error messages (an empty list means the settings are fine)."""
    errors = []

    def is_int(value):
        return isinstance(value, (int, np.integer)) and not isinstance(value, bool)

    if not is_int(settings.get("population_size")) or settings["population_size"] < 4:
        errors.append("Population size must be a whole number of at least 4.")
    if not is_int(settings.get("generations")) or settings["generations"] < 1:
        errors.append("Generations must be a whole number of at least 1.")
    if not is_int(settings.get("patience")) or settings["patience"] < 1:
        errors.append("Patience must be a whole number of at least 1.")
    for key, label in [("crossover_rate", "Crossover rate"), ("mutation_rate", "Mutation rate"),
                       ("penalty", "Penalty")]:
        value = settings.get(key)
        if not isinstance(value, (int, float)) or not (0.0 <= value <= 1.0):
            errors.append(label + " must be a number between 0 and 1.")
    if not is_int(settings.get("seed")) or settings["seed"] < 0:
        errors.append("Seed must be a whole number of 0 or more.")
    if not is_int(settings.get("min_genes")) or not (1 <= settings["min_genes"] <= num_genes):
        errors.append("Minimum symptoms must be between 1 and %d." % num_genes)
    if not errors:
        if settings["tournament_size"] > settings["population_size"]:
            errors.append("Tournament size cannot be larger than the population.")
        if settings["elitism"] >= settings["population_size"]:
            errors.append("Elitism must be smaller than the population.")
    return errors


def stratified_folds(y, k, rng):
    """Give every row a fold number 0..k-1 so each disease is spread over the folds."""
    y = np.asarray(y)
    folds = np.zeros(len(y), dtype=int)
    for disease in np.unique(y):
        rows = np.where(y == disease)[0]
        rng.shuffle(rows)
        for position, row in enumerate(rows):
            folds[row] = position % k
    return folds


class GeneticAlgorithm:

    def __init__(self, X_tr, y_tr, X_val=None, y_val=None, settings=None, symptom_names=None):
        """
        X_tr, y_tr   : training rows used to fit Naive Bayes
        X_val, y_val : validation rows used to score it (never the test set!)
                       If X_val is None, fitness is k-fold accuracy inside X_tr.
        """
        self.settings = dict(DEFAULT_SETTINGS)
        if settings:
            self.settings.update(settings)
        self.num_genes = X_tr.shape[1]
        errors = validate_settings(self.settings, self.num_genes)
        if errors:
            raise ValueError(" ".join(errors))

        self.X_tr = np.asarray(X_tr)
        self.y_tr = np.asarray(y_tr)
        self.X_val = None if X_val is None else np.asarray(X_val)
        self.y_val = None if y_val is None else np.asarray(y_val)
        if symptom_names is None:
            symptom_names = ["symptom_%d" % i for i in range(self.num_genes)]
        self.symptom_names = list(symptom_names)

        # Seeded random number generator -> same seed gives the same run
        self.rng = np.random.default_rng(self.settings["seed"])
        self.folds = None
        if self.X_val is None:
            self.folds = stratified_folds(self.y_tr, self.settings["folds"], self.rng)

        # Fitness cache: a dictionary from the individual's bytes to its
        # (fitness, accuracy). The same subset is never scored twice.
        self.cache = {}
        self.evaluations = 0       # how many times Naive Bayes was really trained

        self.population = None
        self.fitness = None
        self.generation = 0
        self.history = []          # one stats dict per generation
        self.best_individual = None
        self.best_fitness = -np.inf
        self.best_accuracy = 0.0
        self.stall = 0             # generations without improvement

    # ------------------------------------------------------------------
    # Fitness
    # ------------------------------------------------------------------
    def accuracy_of(self, individual):
        """Naive Bayes accuracy using only the genes that are 1."""
        kept = np.flatnonzero(individual)
        if self.X_val is not None:
            model = BernoulliNaiveBayes().fit(self.X_tr[:, kept], self.y_tr)
            return model.score(self.X_val[:, kept], self.y_val)
        # k-fold: train on k-1 folds, test on the remaining fold, average
        scores = []
        for fold in range(self.settings["folds"]):
            test = self.folds == fold
            model = BernoulliNaiveBayes().fit(self.X_tr[~test][:, kept], self.y_tr[~test])
            scores.append(model.score(self.X_tr[test][:, kept], self.y_tr[test]))
        return float(np.mean(scores))

    def evaluate(self, individual):
        """fitness = accuracy - penalty * fraction kept (cached by individual bytes)."""
        key = individual.tobytes()
        if key not in self.cache:
            accuracy = self.accuracy_of(individual)
            fraction_kept = individual.sum() / self.num_genes
            fitness = accuracy - self.settings["penalty"] * fraction_kept
            self.cache[key] = (fitness, accuracy)
            self.evaluations += 1
        return self.cache[key]

    # ------------------------------------------------------------------
    # GA operators (named after the textbook steps)
    # ------------------------------------------------------------------
    def repair(self, individual):
        """Turn on random genes until at least min_genes are on."""
        missing = self.settings["min_genes"] - int(individual.sum())
        if missing > 0:
            off_genes = np.flatnonzero(individual == 0)
            chosen = self.rng.choice(off_genes, size=missing, replace=False)
            individual[chosen] = 1
        return individual

    def random_individual(self):
        """Random 0/1 genes. About 25% on, then repaired to have >= min_genes."""
        individual = (self.rng.random(self.num_genes) < INIT_DENSITY).astype(np.int8)
        return self.repair(individual)

    def tournament_select(self):
        """Pick tournament_size random individuals; the fittest one wins."""
        contestants = self.rng.choice(len(self.population),
                                      size=self.settings["tournament_size"], replace=False)
        winner = contestants[np.argmax(self.fitness[contestants])]
        return self.population[winner]

    def uniform_crossover(self, parent_a, parent_b):
        """Each gene comes from parent A or B with a 50/50 coin flip."""
        if self.rng.random() >= self.settings["crossover_rate"]:
            return parent_a.copy(), parent_b.copy()     # no crossover this time
        mask = self.rng.random(self.num_genes) < 0.5
        child_a = np.where(mask, parent_a, parent_b).astype(np.int8)
        child_b = np.where(mask, parent_b, parent_a).astype(np.int8)
        return child_a, child_b

    def bit_flip_mutation(self, individual):
        """Flip each gene (0 <-> 1) with probability mutation_rate."""
        flips = self.rng.random(self.num_genes) < self.settings["mutation_rate"]
        individual[flips] = 1 - individual[flips]
        return individual

    # ------------------------------------------------------------------
    # Running the GA one generation at a time
    # ------------------------------------------------------------------
    def evaluate_population(self):
        results = [self.evaluate(individual) for individual in self.population]
        self.fitness = np.array([fitness for fitness, _ in results])
        self.accuracies = np.array([accuracy for _, accuracy in results])

    def initialise(self):
        """Generation 0: a random population."""
        size = self.settings["population_size"]
        self.population = [self.random_individual() for _ in range(size)]
        self.generation = 0
        self.evaluate_population()
        return self._record()

    def step(self):
        """Run ONE generation and return its stats (or start the GA if needed)."""
        if self.population is None:
            return self.initialise()
        if self.is_finished():
            return self.history[-1]

        size = self.settings["population_size"]
        # Elitism: copy the best individuals unchanged
        order = np.argsort(self.fitness)[::-1]
        new_population = [self.population[i].copy() for i in order[:self.settings["elitism"]]]

        # Fill the rest with children
        while len(new_population) < size:
            parent_a = self.tournament_select()
            parent_b = self.tournament_select()
            child_a, child_b = self.uniform_crossover(parent_a, parent_b)
            for child in (child_a, child_b):
                child = self.repair(self.bit_flip_mutation(child))
                if len(new_population) < size:
                    new_population.append(child)

        self.population = new_population
        self.generation += 1
        self.evaluate_population()
        return self._record()

    def _record(self):
        """Update the best-so-far and save the stats of this generation."""
        best_index = int(np.argmax(self.fitness))
        if self.fitness[best_index] > self.best_fitness + 1e-12:
            self.best_fitness = float(self.fitness[best_index])
            self.best_accuracy = float(self.accuracies[best_index])
            self.best_individual = self.population[best_index].copy()
            self.stall = 0
        elif self.generation > 0:
            self.stall += 1

        kept = self.kept_indices()
        stats = {
            "generation": self.generation,
            "best_fitness": self.best_fitness,
            "average_fitness": float(np.mean(self.fitness)),
            "best_accuracy": self.best_accuracy,
            "num_kept": len(kept),
            "kept_symptoms": [self.symptom_names[i] for i in kept],
            "evaluations": self.evaluations,
        }
        self.history.append(stats)
        return stats

    def is_finished(self):
        if self.population is None:
            return False
        return (self.generation >= self.settings["generations"]
                or self.stall >= self.settings["patience"])

    def run(self):
        """Run to the end (used by tests and the comparison script)."""
        if self.population is None:
            self.initialise()
        while not self.is_finished():
            self.step()
        return self.best_individual

    def kept_indices(self):
        if self.best_individual is None:
            return []
        return [int(i) for i in np.flatnonzero(self.best_individual)]

    def result(self):
        """The best result as a plain dict (saved to models/best_ga.json)."""
        kept = self.kept_indices()
        return {
            "kept_symptoms": [self.symptom_names[i] for i in kept],
            "kept_idx": kept,
            "num_kept": len(kept),
            "best_fitness": self.best_fitness,
            "best_accuracy": self.best_accuracy,
            "generations_run": self.generation,
            "settings": {k: (int(v) if isinstance(v, (np.integer,)) else v)
                         for k, v in self.settings.items()},
            "fitness_mode": "validation" if self.X_val is not None
                            else "%d-fold" % self.settings["folds"],
        }
