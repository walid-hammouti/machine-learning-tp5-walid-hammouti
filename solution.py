"""Runnable solution: Machine Learning Practical Session 5, feature selection."""

import math
import time
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import spearmanr
from sklearn.datasets import load_breast_cancer
from sklearn.dummy import DummyClassifier
from sklearn.feature_selection import (
    RFE,
    RFECV,
    SelectKBest,
    SequentialFeatureSelector,
    VarianceThreshold,
    f_classif,
    mutual_info_classif,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from common import CV, MODEL, OUT, SEED
from common import make_pipeline as pipe
from common import save_figure as savefig
from filters import remove_correlated
from filters import select_k_curve as cv_curve
from wrappers import greedy_backward, greedy_forward

warnings.filterwarnings("ignore", category=FutureWarning)


def main():
    data = load_breast_cancer(as_frame=True)
    X, y = data.data.copy(), data.target.copy()
    # Dataset inspection
    (X.describe().T).to_csv(OUT / "descriptive_statistics.csv")
    pd.DataFrame({"dtype": X.dtypes.astype(str), "missing": X.isna().sum()}).to_csv(
        OUT / "data_inspection.csv"
    )
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=SEED
    )
    dummy = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
    baseline_pipe = pipe()
    start = time.perf_counter()
    baseline_pipe.fit(X_train, y_train)
    baseline_time = time.perf_counter() - start
    base_train = baseline_pipe.predict(X_train)
    base_test = baseline_pipe.predict(X_test)
    baseline = {
        "method": "Baseline (all features)",
        "n_features": 30,
        "test_accuracy": accuracy_score(y_test, base_test),
        "test_f1": f1_score(y_test, base_test),
        "selection_time_s": np.nan,
        "train_accuracy": accuracy_score(y_train, base_train),
        "train_f1": f1_score(y_train, base_train),
        "fit_time_s": baseline_time,
    }
    pd.DataFrame(
        {"dummy_test_accuracy": [accuracy_score(y_test, dummy.predict(X_test))]}
    ).to_csv(OUT / "dummy_baseline.csv", index=False)
    pd.DataFrame([baseline]).to_csv(OUT / "baseline.csv", index=False)
    sns.countplot(x=y)
    plt.title("Target distribution (0 malignant, 1 benign)")
    savefig("target_distribution.png")
    plt.figure(figsize=(12, 10))
    sns.heatmap(X_train.corr(), cmap="coolwarm", center=0)
    plt.title("Training feature correlation")
    savefig("correlation_heatmap.png")

    # B1 variance on raw training data
    variance_rows = []
    for threshold in [0, 0.01, 0.1]:
        selector = VarianceThreshold(threshold=threshold).fit(X_train)
        variance_rows.append(
            {
                "threshold": threshold,
                "removed": int(X_train.shape[1] - selector.get_support().sum()),
                "remaining": int(selector.get_support().sum()),
            }
        )
    pd.DataFrame(variance_rows).to_csv(OUT / "variance_threshold.csv", index=False)

    # B2 correlation filter (selection is based on train only)
    corr_rows = []
    corr_features = {}
    for threshold in [0.95, 0.90, 0.80]:
        start = time.perf_counter()
        features = remove_correlated(X_train, y_train, threshold)
        elapsed = time.perf_counter() - start
        model = pipe().fit(X_train[features], y_train)
        pred = model.predict(X_test[features])
        corr_features[threshold] = features
        corr_rows.append(
            {
                "threshold": threshold,
                "n_features": len(features),
                "test_accuracy": accuracy_score(y_test, pred),
                "test_f1": f1_score(y_test, pred),
                "selection_time_s": elapsed,
            }
        )
    pd.DataFrame(corr_rows).to_csv(OUT / "correlation_filter.csv", index=False)

    # B3 univariate scores and charts
    f_scores, f_p = f_classif(X_train, y_train)
    mi = mutual_info_classif(X_train, y_train, random_state=SEED)
    scores = pd.DataFrame(
        {
            "feature": X.columns,
            "f_score": f_scores,
            "p_value": f_p,
            "mutual_information": mi,
        }
    )
    scores.to_csv(OUT / "univariate_scores.csv", index=False)
    for col, title in [
        ("f_score", "ANOVA F scores"),
        ("mutual_information", "Mutual information"),
    ]:
        scores.sort_values(col).plot.barh(
            x="feature", y=col, figsize=(9, 10), legend=False
        )
        plt.title(title)
        savefig(f"{col}.png")
    spearman = spearmanr(scores.f_score, scores.mutual_information).statistic
    ks = [2, 5, 10, 15, 20, 25, 30]
    curve = pd.concat(
        [
            cv_curve(
                X_train, y_train, lambda k: SelectKBest(f_classif, k=k), ks, "F-score"
            ),
            cv_curve(
                X_train,
                y_train,
                lambda k: SelectKBest(
                    lambda a, b: mutual_info_classif(a, b, random_state=SEED), k=k
                ),
                ks,
                "Mutual information",
            ),
        ]
    )
    curve.to_csv(OUT / "selectkbest_cv.csv", index=False)
    for name, group in curve.groupby("score"):
        plt.errorbar(
            group.k,
            group.mean_accuracy,
            yerr=group.std_accuracy,
            marker="o",
            label=name,
            capsize=3,
        )
    plt.xlabel("Number of selected features")
    plt.ylabel("5-fold CV accuracy")
    plt.legend()
    savefig("selectkbest_accuracy.png")

    # C wrappers on original 30 features
    wrapper_features = {}
    wrapper_rows = []
    sfs_f = SequentialFeatureSelector(
        MODEL,
        n_features_to_select=10,
        direction="forward",
        scoring="accuracy",
        cv=CV,
        n_jobs=-1,
    ).fit(StandardScaler().fit_transform(X_train), y_train)
    wrapper_features["Forward Selection"] = [
        X.columns[i] for i in np.where(sfs_f.get_support())[0]
    ]
    start = time.perf_counter()
    manual_f, manual_f_scores = greedy_forward(X_train, y_train, 10)
    manual_forward_time = time.perf_counter() - start
    pd.DataFrame(
        {
            "n_features": range(1, len(manual_f_scores) + 1),
            "cv_accuracy": manual_f_scores,
        }
    ).to_csv(OUT / "forward_curve.csv", index=False)
    plt.plot(range(1, len(manual_f_scores) + 1), manual_f_scores, marker="o")
    plt.xlabel("Selected features")
    plt.ylabel("CV accuracy")
    plt.title("Forward selection")
    savefig("forward_curve.png")
    sfs_b = SequentialFeatureSelector(
        MODEL,
        n_features_to_select=10,
        direction="backward",
        scoring="accuracy",
        cv=CV,
        n_jobs=-1,
    ).fit(StandardScaler().fit_transform(X_train), y_train)
    wrapper_features["Backward Elimination"] = [
        X.columns[i] for i in np.where(sfs_b.get_support())[0]
    ]
    start = time.perf_counter()
    manual_b, manual_b_curve = greedy_backward(X_train, y_train, 10)
    manual_backward_time = time.perf_counter() - start
    pd.DataFrame(manual_b_curve, columns=["n_features", "cv_accuracy"]).to_csv(
        OUT / "backward_curve.csv", index=False
    )
    xx, yy = zip(*manual_b_curve)
    plt.plot(xx, yy, marker="o")
    plt.xlabel("Remaining features")
    plt.ylabel("CV accuracy")
    plt.title("Backward elimination")
    savefig("backward_curve.png")
    scaled = StandardScaler().fit_transform(X_train)
    rfe = RFE(MODEL, n_features_to_select=10).fit(scaled, y_train)
    wrapper_features["RFE"] = [X.columns[i] for i in np.where(rfe.support_)[0]]
    pd.DataFrame(
        {"feature": X.columns, "selected": rfe.support_, "ranking": rfe.ranking_}
    ).to_csv(OUT / "rfe_ranking.csv", index=False)
    rfecv = RFECV(MODEL, step=1, cv=CV, scoring="accuracy", n_jobs=-1).fit(
        scaled, y_train
    )
    wrapper_features["RFECV"] = [X.columns[i] for i in np.where(rfecv.support_)[0]]
    pd.DataFrame(
        {
            "n_features": range(1, len(rfecv.cv_results_["mean_test_score"]) + 1),
            "cv_accuracy": rfecv.cv_results_["mean_test_score"],
        }
    ).to_csv(OUT / "rfecv_curve.csv", index=False)
    plt.plot(
        range(1, len(rfecv.cv_results_["mean_test_score"]) + 1),
        rfecv.cv_results_["mean_test_score"],
        marker="o",
    )
    plt.xlabel("Features")
    plt.ylabel("CV accuracy")
    plt.title("RFECV")
    savefig("rfecv_curve.png")
    svc_rfe = RFE(SVC(kernel="linear"), n_features_to_select=10).fit(scaled, y_train)
    wrapper_features["RFE linear SVC"] = [
        X.columns[i] for i in np.where(svc_rfe.support_)[0]
    ]
    pd.DataFrame(
        [{"method": k, "features": ", ".join(v)} for k, v in wrapper_features.items()]
    ).to_csv(OUT / "wrapper_selected_features.csv", index=False)
    # Model count for forward selection: p + (p-1) + ... + (p-k+1)
    p, k = 30, 10
    forward_count = sum(p - i for i in range(k))
    exhaustive = sum(math.comb(p, i) for i in range(1, k + 1))

    # D1 add independent seeded noise to both partitions (one joint draw preserves row assignment).
    noise_names = [f"noise_{i:02d}" for i in range(20)]
    rng = np.random.default_rng(SEED)
    noise = rng.normal(size=(len(X), 20))
    noise_df = pd.DataFrame(noise, index=X.index, columns=noise_names)
    Xn = pd.concat([X, noise_df], axis=1)
    Xn_train, Xn_test = Xn.loc[X_train.index], Xn.loc[X_test.index]
    noise_results = {}
    # SelectKBest
    kbest = SelectKBest(f_classif, k=10).fit(Xn_train, y_train)
    noise_results["Filter: SelectKBest F-score"] = [
        Xn.columns[i] for i in np.where(kbest.get_support())[0]
    ]
    # Wrapper searches at 50 columns; requested exact 10 features (epsilon disabled for fixed size).
    nf, _ = greedy_forward(Xn_train, y_train, 10, epsilon=-1)
    noise_results["Wrapper: Forward Selection"] = [Xn.columns[i] for i in nf]
    nb, _ = greedy_backward(Xn_train, y_train, 10)
    noise_results["Wrapper: Backward Elimination"] = [Xn.columns[i] for i in nb]
    rn = RFE(MODEL, n_features_to_select=10).fit(
        StandardScaler().fit_transform(Xn_train), y_train
    )
    noise_results["Wrapper: RFE"] = [Xn.columns[i] for i in np.where(rn.support_)[0]]
    pd.DataFrame(
        [
            {
                "method": m,
                "selected_count": 10,
                "noise_count": sum(f.startswith("noise_") for f in fs),
                "features": ", ".join(fs),
            }
            for m, fs in noise_results.items()
        ]
    ).to_csv(OUT / "noise_selection.csv", index=False)

    # D2 leakage comparison; test remains untouched.
    selected = kbest.get_support()
    leakage_wrong = cross_val_score(
        pipe(), Xn_train.loc[:, selected], y_train, cv=CV, scoring="accuracy", n_jobs=-1
    )
    leakage_right = cross_val_score(
        pipe(SelectKBest(f_classif, k=10)),
        Xn_train,
        y_train,
        cv=CV,
        scoring="accuracy",
        n_jobs=-1,
    )
    pd.DataFrame(
        [
            {
                "procedure": "Leaky preselection",
                "mean_cv_accuracy": leakage_wrong.mean(),
                "std": leakage_wrong.std(),
            },
            {
                "procedure": "Pipeline selection inside CV",
                "mean_cv_accuracy": leakage_right.mean(),
                "std": leakage_right.std(),
            },
        ]
    ).to_csv(OUT / "leakage_comparison.csv", index=False)

    # D3 final test comparison, validation-selected sizes; choose best k within 1 SD.
    result_rows = [baseline.copy()]
    best_groups = curve.groupby("score").apply(
        lambda g: g.loc[
            g.mean_accuracy
            >= g.mean_accuracy.max() - g.loc[g.mean_accuracy.idxmax(), "std_accuracy"],
            "k",
        ].min()
    )
    # Best correlation threshold by CV training accuracy; retain all choices from B2 validation only.
    corr_cv = []
    for th, features in corr_features.items():
        vals = cross_val_score(
            pipe(), X_train[features], y_train, cv=CV, scoring="accuracy", n_jobs=-1
        )
        corr_cv.append((vals.mean(), th))
    chosen_corr = corr_features[max(corr_cv)[1]]
    final_selectors = {
        "Filter: correlation": (None, chosen_corr),
        "Filter: SelectKBest F-score": (
            SelectKBest(f_classif, k=int(best_groups["F-score"])),
            None,
        ),
        "Filter: SelectKBest mutual information": (
            SelectKBest(
                lambda a, b: mutual_info_classif(a, b, random_state=SEED),
                k=int(best_groups["Mutual information"]),
            ),
            None,
        ),
        "Wrapper: Forward Selection": (None, wrapper_features["Forward Selection"]),
        "Wrapper: Backward Elimination": (
            None,
            wrapper_features["Backward Elimination"],
        ),
        "Wrapper: RFE": (None, wrapper_features["RFE"]),
        "Wrapper: RFECV": (None, wrapper_features["RFECV"]),
    }
    for method, (selector, features) in final_selectors.items():
        start = time.perf_counter()
        if features is not None:
            model = pipe().fit(X_train[features], y_train)
            used = features
        else:
            model = pipe(selector).fit(X_train, y_train)
            used = list(X_train.columns[selector.get_support()])
        elapsed = time.perf_counter() - start
        pred = model.predict(X_test[used] if features is not None else X_test)
        result_rows.append(
            {
                "method": method,
                "n_features": len(used),
                "test_accuracy": accuracy_score(y_test, pred),
                "test_f1": f1_score(y_test, pred),
                "selection_time_s": elapsed,
            }
        )
    final = pd.DataFrame(result_rows)
    final.to_csv(OUT / "final_test_comparison.csv", index=False)
    # Presence matrix among the final methods.
    presence = {"Baseline (all features)": list(X.columns)}
    for method, (_, features) in final_selectors.items():
        if features is None:
            # recover the selector's feature names using the corresponding validation score k
            sel = final_selectors[method][0]
            presence[method] = list(X.columns[sel.get_support()])
        else:
            presence[method] = features
    matrix = pd.DataFrame(
        {m: ["✓" if f in fs else "" for f in X.columns] for m, fs in presence.items()},
        index=X.columns,
    )
    matrix.to_csv(OUT / "feature_presence_matrix.csv", index_label="feature")
    common = set.intersection(*(set(v) for v in presence.values()))
    report = [
        "# Results and discussion",
        "",
        f"Dummy most-frequent test accuracy: {accuracy_score(y_test, dummy.predict(X_test)):.3f}.",
        f"Baseline test accuracy/F1: {baseline['test_accuracy']:.3f}/{baseline['test_f1']:.3f}; train accuracy/F1: {baseline['train_accuracy']:.3f}/{baseline['train_f1']:.3f}.",
        "",
        "## Interpretation",
        "- The dataset is a good selection candidate because it has 30 measurements for 569 cases, several highly correlated measurement families, and plausible redundant summaries (radius/perimeter/area).",
        "- Variance thresholding is limited because the measurements are continuous and generally have nonzero variance; after standardization every column has unit variance, so the filter is uninformative.",
        f"- ANOVA and mutual-information ranking Spearman correlation: {spearman:.3f}. Univariate rankings can retain multiple correlated proxies because each variable is scored independently.",
        f"- Manual forward selection evaluates {forward_count} candidate subsets for p=30,k=10 (sum p-i); exhaustive subset search through size 10 would evaluate {exhaustive:,} nonempty subsets. Greedy wrappers are path-dependent and do not guarantee a global optimum.",
        "- Forward and backward searches can differ because each greedy step is conditioned on a different current subset; SFS implementations and the manual search can also diverge on ties or due to scaling details.",
        "- RFE removes the least important coefficient-based feature at each stage, while backward elimination removes the feature whose removal least harms cross-validated accuracy. With step=1, RFE fits about p-k+1 ranking models per fit; backward elimination evaluates many candidate removals at each step.",
        "- Leakage occurs when validation-fold labels influence feature selection before CV. A Pipeline refits scaling and selection on each fold's training partition. The gap is often modest here because n=398 training observations and p=50 are not extremely high dimensional; it grows with many candidate features and few samples.",
        "- Filters are fast and model-independent but may ignore redundancy/interactions; wrappers optimize a chosen model's CV score but cost many fits. For thousands of features, use fast filters first; for limited compute use filters or embedded regularization; for a small interpretable subset use wrappers when data and compute permit.",
        f"- Features selected by every final method: {', '.join(sorted(common)) if common else 'none'}.",
        "- Test-set accuracy differences should be interpreted cautiously: there are only 171 patients, and small differences are not evidence of statistical significance without paired uncertainty analysis.",
        "",
        "Generated tables and figures are in this folder's `outputs/` directory.",
    ]
    (OUT / "discussion.md").write_text("\n".join(report), encoding="utf-8")
    print(f"Finished. Results saved to {OUT}")
    print(final.to_string(index=False))


if __name__ == "__main__":
    main()
