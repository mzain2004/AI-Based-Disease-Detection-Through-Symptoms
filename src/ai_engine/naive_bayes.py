"""
Bernoulli Naive Bayes classifier written with NumPy only.

Owner: Sharf Udeen (used as the GA fitness function).

Why we need it
--------------
The GA must score thousands of symptom subsets. Training an MLP for each
one would be far too slow, so the fitness uses this tiny, fast model.

Bayes' rule (course Week 15, Bayesian methods)
----------------------------------------------
    P(disease | symptoms) = P(symptoms | disease) * P(disease) / P(symptoms)

- P(disease)            : the PRIOR, how common the disease is in training.
- P(symptoms | disease) : the LIKELIHOOD.
- P(symptoms)           : the same for every disease, so we can ignore it
                          when we only want the most likely disease.

The "naive" assumption: given the disease, each symptom is independent,
so the likelihood is a product over symptoms:

    P(symptoms | c) = product over j of  p_jc^x_j * (1 - p_jc)^(1 - x_j)

where x_j is 1 if symptom j is present and p_jc = P(x_j = 1 | c).
This is the BERNOULLI version because each symptom is a yes/no value.

Multiplying many small numbers underflows to 0, so we add LOGARITHMS:

    log P(c | x) = log P(c) + sum_j [ x_j*log(p_jc) + (1-x_j)*log(1-p_jc) ] + const

Laplace smoothing stops a probability from being exactly 0 or 1 (log(0)
is minus infinity):

    p_jc = (count of rows of class c with symptom j + alpha) / (N_c + 2*alpha)
"""

import numpy as np


class BernoulliNaiveBayes:

    def __init__(self, alpha=1.0):
        self.alpha = alpha               # Laplace smoothing strength
        self.classes_ = None             # disease names
        self.log_prior_ = None           # log P(c), shape (classes,)
        self.log_p_ = None               # log p_jc, shape (classes, features)
        self.log_not_p_ = None           # log (1 - p_jc)

    def fit(self, X, y):
        """Learn the prior and the per-symptom probabilities from X (0/1) and y."""
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        num_classes = len(self.classes_)
        num_features = X.shape[1]

        counts = np.zeros((num_classes, num_features))   # count_jc
        class_sizes = np.zeros(num_classes)              # N_c
        for k, disease in enumerate(self.classes_):
            rows = X[y == disease]
            counts[k] = rows.sum(axis=0)
            class_sizes[k] = len(rows)

        # Prior: P(c) = N_c / N
        self.log_prior_ = np.log(class_sizes / class_sizes.sum())

        # Likelihood with Laplace smoothing: (count_jc + alpha) / (N_c + 2*alpha)
        p = (counts + self.alpha) / (class_sizes[:, None] + 2 * self.alpha)
        self.log_p_ = np.log(p)
        self.log_not_p_ = np.log(1 - p)
        return self

    def joint_log_likelihood(self, X):
        """log P(c) + sum_j [x_j log p_jc + (1 - x_j) log(1 - p_jc)] for every row and class."""
        X = np.atleast_2d(np.asarray(X, dtype=float))
        # Matrix products do the sum over j for all rows and classes at once:
        # (rows x features) @ (features x classes) -> (rows x classes)
        present = X @ self.log_p_.T
        absent = (1 - X) @ self.log_not_p_.T
        return self.log_prior_ + present + absent

    def predict_log_proba(self, X):
        """Normalised log P(c | x): subtract log-sum-exp so probabilities add to 1."""
        joint = self.joint_log_likelihood(X)
        biggest = joint.max(axis=1, keepdims=True)       # for numerical stability
        log_total = biggest + np.log(np.exp(joint - biggest).sum(axis=1, keepdims=True))
        return joint - log_total

    def predict_proba(self, X):
        return np.exp(self.predict_log_proba(X))

    def predict(self, X):
        """The disease with the highest posterior (the MAP decision)."""
        joint = self.joint_log_likelihood(X)
        return self.classes_[np.argmax(joint, axis=1)]

    def score(self, X, y):
        """Accuracy: fraction of rows predicted correctly."""
        return float(np.mean(self.predict(X) == np.asarray(y)))
