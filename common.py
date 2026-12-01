"""Shared configuration and helpers for the feature-selection practical."""

from pathlib import Path

import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
MODEL = LogisticRegression(max_iter=1000, random_state=SEED)
OUT = Path(__file__).resolve().parent / "outputs"
OUT.mkdir(exist_ok=True)


def make_pipeline(selector=None, estimator=None):
    """Scale, optionally select features, then fit the requested estimator."""
    steps = [("scale", StandardScaler())]
    if selector is not None:
        steps.append(("select", selector))
    steps.append(
        ("model", estimator or LogisticRegression(max_iter=1000, random_state=SEED))
    )
    return Pipeline(steps)


def save_figure(name):
    plt.tight_layout()
    plt.savefig(OUT / name, dpi=160, bbox_inches="tight")
    plt.close()
