"""Median regression and participant-disjoint offsets."""

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor


def tree(loss="absolute_error"):
    return HistGradientBoostingRegressor(
        loss=loss,
        max_iter=120,
        learning_rate=0.05,
        max_leaf_nodes=12,
        min_samples_leaf=65,
        l2_regularization=2,
        early_stopping=False,
        random_state=2026,
    )


from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_curve
from scipy.special import logit


def fit_pair(x, y, slow):
    good = np.isfinite(slow)
    if np.unique(slow[good]).size < 2:
        raise ValueError("Both slow and ordinary responses are needed for training")
    classifier = HistGradientBoostingClassifier(
        max_iter=100,
        learning_rate=0.05,
        min_samples_leaf=65,
        max_leaf_nodes=12,
        l2_regularization=2,
        early_stopping=False,
        random_state=2026,
    )
    return tree().fit(x, y), classifier.fit(x[good], slow[good])


def apply_pair(models, x):
    reg, clf = models
    return np.column_stack(
        (reg.predict(x), logit(np.clip(clf.predict_proba(x)[:, 1], 0.001, 0.999)))
    )


def crossfit(x, y, slow, people):
    pred = np.empty((len(x), 2))
    k = min(5, len(np.unique(people)))
    for a, b in GroupKFold(k).split(x, groups=people):
        pred[b] = apply_pair(fit_pair(x[a], y[a], slow[a]), x[b])
    return pred, fit_pair(x, y, slow)


def cutoff(y, score):
    ok = np.isfinite(y)
    if np.unique(y[ok]).size < 2:
        raise ValueError("Insufficient classes to choose the training threshold")
    fp, tp, threshold = roc_curve(y[ok], score[ok])
    return float(threshold[1 + np.argmax((tp - fp)[1:])])
