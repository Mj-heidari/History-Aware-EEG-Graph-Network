"""Median regression and participant-disjoint offsets."""

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold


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


def offsets(features, y, groups):
    k = min(5, len(np.unique(groups)))
    if k < 2:
        raise ValueError("At least two training participants required")
    result = np.empty(len(y))
    for fit, valid in GroupKFold(k).split(features, y, groups):
        result[valid] = tree().fit(features[fit], y[fit]).predict(features[valid])
    return result, tree().fit(features, y)
