"""Filter feature-selection methods and their cross-validation helpers."""

import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_score

from common import CV, SEED, make_pipeline


def remove_correlated(X, y, threshold):
    """Drop a correlated feature, retaining the one with stronger target correlation."""
    corr = X.corr().abs()
    target_corr = X.apply(lambda col: abs(np.corrcoef(col, y)[0, 1]))
    keep = list(X.columns)
    while True:
        current = corr.loc[keep, keep]
        upper = current.where(np.triu(np.ones(current.shape), k=1).astype(bool))
        pairs = [
            (upper.loc[a, b], a, b)
            for i, a in enumerate(keep)
            for b in keep[i + 1 :]
            if upper.loc[a, b] > threshold
        ]
        if not pairs:
            break
        _, first, second = max(pairs)
        drop = first if target_corr[first] < target_corr[second] else second
        keep.remove(drop)
    return keep


def select_k_curve(X, y, selector_factory, values, label):
    """Return mean and standard deviation of CV accuracy for each k."""
    rows = []
    for k in values:
        scores = cross_val_score(
            make_pipeline(selector_factory(k)),
            X,
            y,
            cv=CV,
            scoring="accuracy",
            n_jobs=-1,
        )
        rows.append(
            {
                "score": label,
                "k": k,
                "mean_accuracy": scores.mean(),
                "std_accuracy": scores.std(),
            }
        )
    return pd.DataFrame(rows)
