"""Greedy wrapper searches used in Parts C and D."""

from sklearn.model_selection import cross_val_score

from common import CV, make_pipeline


def greedy_forward(X, y, k=10, epsilon=0.001):
    """Add the best CV feature at each step, optionally stopping on a small gain."""
    chosen, remaining, scores = [], list(range(X.shape[1])), []
    for _ in range(min(k, X.shape[1])):
        trials = [
            (
                cross_val_score(
                    make_pipeline(),
                    X.iloc[:, chosen + [index]],
                    y,
                    cv=CV,
                    scoring="accuracy",
                    n_jobs=-1,
                ).mean(),
                index,
            )
            for index in remaining
        ]
        score, best = max(trials)
        if scores and score - scores[-1] < epsilon:
            break
        chosen.append(best)
        remaining.remove(best)
        scores.append(score)
    return chosen, scores


def greedy_backward(X, y, k=10):
    """Remove the feature whose removal gives the best CV accuracy at each step."""
    chosen, scores = list(range(X.shape[1])), []
    while len(chosen) >= k:
        score = cross_val_score(
            make_pipeline(),
            X.iloc[:, chosen],
            y,
            cv=CV,
            scoring="accuracy",
            n_jobs=-1,
        ).mean()
        scores.append((len(chosen), score))
        if len(chosen) == k:
            break
        trials = [
            (
                cross_val_score(
                    make_pipeline(),
                    X.iloc[:, [i for i in chosen if i != remove]],
                    y,
                    cv=CV,
                    scoring="accuracy",
                    n_jobs=-1,
                ).mean(),
                remove,
            )
            for remove in chosen
        ]
        _, removed = max(trials)
        chosen.remove(removed)
    return chosen, scores
