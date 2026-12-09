"""
train.py
--------
Breast cancer classification (educational project).

What this script does, in order:
  1. Load the data and look at it (head, shape, summary stats, missing values, duplicates)
  2. Split into train/test (80/20, stratified) BEFORE any learning or feature analysis
  3. Plot the class distribution and correlation heatmap, pick 5 informative features
  4. Compare Dummy, Logistic Regression and Random Forest with 5-fold stratified CV
     (training data only)
  5. Choose the best model (malignant recall first, benign false alarms second)
  6. Evaluate that model once on the untouched test set
  7. Save model.joblib, metrics.json and the figures

Run:  python train.py
"""

import json
import platform
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # we only save figures, so no window is needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn
from sklearn.datasets import load_breast_cancer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).parent
FIG_DIR = BASE_DIR / "figures"
MODEL_PATH = BASE_DIR / "model.joblib"
METRICS_PATH = BASE_DIR / "metrics.json"

RANDOM_STATE = 42
# In this dataset 0 = malignant and 1 = benign, so the list index is the label
CLASS_NAMES = ["malignant", "benign"]
# A model counts as "as good as the best" on malignant recall if it is within this margin
RECALL_TOLERANCE = 0.01

# make the printed tables easier to read
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)


def section(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


# ----------------------------------------------------------------------
# Task 1: data loading and EDA
# ----------------------------------------------------------------------
def load_data():
    data = load_breast_cancer(as_frame=True)
    df = data.data.copy()
    df["target"] = data.target
    return df, list(data.target_names)


def explore_data(df, target_names):
    section("1. DATA OVERVIEW")
    print("First 10 rows:")
    print(df.head(10))

    print("\nShape (rows, columns):", df.shape)

    print("\nSummary statistics of the 30 features:")
    print(df.drop(columns="target").describe().T.round(3))

    print("\nTarget labels:")
    print(f"  0 = {target_names[0]}, 1 = {target_names[1]}")
    counts = df["target"].value_counts().sort_index()
    for label, count in counts.items():
        print(f"  {label} ({target_names[label]}): {count} samples ({count / len(df):.1%})")


def check_data_quality(df):
    """Check for missing values and duplicates and handle them if found."""
    section("2. DATA QUALITY CHECK")
    n_missing = int(df.isnull().sum().sum())
    n_duplicates = int(df.duplicated().sum())
    print("Missing values:", n_missing)
    print("Duplicate rows:", n_duplicates)

    # Handling:
    # - Missing values: none are expected in this dataset. If some ever appear we stop,
    #   because the right fix is a SimpleImputer inside the pipelines (fitted on train only).
    # - Duplicates: dropped BEFORE the split, so the same row cannot end up in both
    #   the training and the test set.
    if n_missing > 0:
        raise ValueError("Missing values found - add a SimpleImputer to the pipelines.")
    if n_duplicates > 0:
        df = df.drop_duplicates().reset_index(drop=True)
        print("Duplicates dropped, new shape:", df.shape)
    else:
        print("Nothing to fix: no missing values and no duplicates.")
    return df, n_missing, n_duplicates


def plot_class_distribution(y_all, y_train, y_test):
    counts = pd.DataFrame(
        {
            "Full data": y_all.value_counts().sort_index(),
            "Train (80%)": y_train.value_counts().sort_index(),
            "Test (20%)": y_test.value_counts().sort_index(),
        }
    )
    counts.index = ["Malignant (0)", "Benign (1)"]

    ax = counts.plot(kind="bar", figsize=(7, 5), rot=0, color=["#4c72b0", "#dd8452", "#55a868"])
    for container in ax.containers:
        ax.bar_label(container, padding=2)
    ax.set_title("Class distribution")
    ax.set_xlabel("Class")
    ax.set_ylabel("Number of samples")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "class_distribution.png", dpi=150)
    plt.close()


def plot_correlation_heatmap(X_train):
    # only training data is used, so nothing from the test set influences the EDA
    corr = X_train.corr()
    plt.figure(figsize=(14, 12))
    sns.heatmap(
        corr,
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.2,
        cbar_kws={"label": "Pearson correlation"},
    )
    plt.title("Feature correlation heatmap (training data)")
    plt.xticks(fontsize=8)
    plt.yticks(fontsize=8)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "correlation_heatmap.png", dpi=150)
    plt.close()
    return corr


def find_informative_features(X_train, y_train, corr):
    """Rank features by |correlation with the target| using training data only."""
    target_corr = X_train.corrwith(y_train)
    ranking = target_corr.abs().sort_values(ascending=False)
    top5 = ranking.head(5).index.tolist()

    table = pd.DataFrame(
        {
            "corr_with_target": target_corr[top5],
            "mean_malignant": X_train.loc[y_train == 0, top5].mean(),
            "mean_benign": X_train.loc[y_train == 1, top5].mean(),
        }
    )

    # Observation 1: how strongly the top features separate the two classes
    best = top5[0]
    obs1 = (
        f"The five features most correlated with the diagnosis are {', '.join(top5)} "
        f"(|r| between {ranking[top5].min():.2f} and {ranking[top5].max():.2f}). "
        f"For example, '{best}' averages {table.loc[best, 'mean_malignant']:.3f} in malignant "
        f"cases and {table.loc[best, 'mean_benign']:.3f} in benign cases (training data)."
    )

    # Observation 2: many features are highly correlated with each other
    upper = corr.abs().where(np.triu(np.ones(corr.shape, dtype=bool), k=1))
    pairs = upper.stack().dropna()
    n_high = int((pairs > 0.9).sum())
    (feat_a, feat_b), top_r = pairs.idxmax(), pairs.max()
    obs2 = (
        f"{n_high} of the {len(pairs)} feature pairs have |correlation| above 0.9 in the "
        f"training data. The strongest pair is '{feat_a}' and '{feat_b}' (r = {top_r:.3f}), "
        f"so many features carry almost the same information."
    )

    print("\nTop 5 informative features (training data):")
    print(table.round(3))
    print("\nObservation 1:", obs1)
    print("Observation 2:", obs2)

    return {
        "method": "absolute Pearson correlation with the target, training data only",
        "top_5_features": table.round(4).reset_index(names="feature").to_dict(orient="records"),
        "observations": [obs1, obs2],
    }


# ----------------------------------------------------------------------
# Task 3: models and cross-validation
# ----------------------------------------------------------------------
def benign_false_alarm_rate(y_true, y_pred):
    """Share of benign cases that were wrongly predicted as malignant (lower is better)."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    benign = y_true == 1
    return float(np.mean(y_pred[benign] == 0))


def build_models():
    # Every model is a Pipeline so the saved file always has the same shape.
    # The scaler is only used for Logistic Regression: it needs scaled features,
    # while the Dummy model and Random Forest do not.
    return {
        "DummyClassifier": Pipeline([("model", DummyClassifier(strategy="most_frequent"))]),
        "LogisticRegression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", LogisticRegression(max_iter=1000)),
            ]
        ),
        "RandomForestClassifier": Pipeline(
            [("model", RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE))]
        ),
    }


def run_cross_validation(models, X_train, y_train):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    # precision / recall / f1 use the default positive class (1 = benign).
    # The "malignant_*" scorers use pos_label=0, i.e. malignant is the class we care about.
    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "malignant_recall": make_scorer(recall_score, pos_label=0),
        "malignant_precision": make_scorer(precision_score, pos_label=0, zero_division=0),
        "benign_false_alarm_rate": make_scorer(benign_false_alarm_rate),
    }

    summary = {}
    for name, pipeline in models.items():
        # the scaler (if any) is re-fitted on each training fold, so no leakage inside CV
        scores = cross_validate(pipeline, X_train, y_train, cv=cv, scoring=scoring)
        summary[name] = {
            metric: {
                "mean": float(scores[f"test_{metric}"].mean()),
                "std": float(scores[f"test_{metric}"].std()),
            }
            for metric in scoring
        }
    return summary


def print_cv_table(summary):
    table = pd.DataFrame(
        {
            name: {m: f"{v['mean']:.4f} +/- {v['std']:.4f}" for m, v in metrics.items()}
            for name, metrics in summary.items()
        }
    ).T
    print("5-fold stratified CV on the training set (mean +/- std over the 5 folds)")
    print("precision/recall/f1 = benign as positive class; malignant_* = pos_label=0\n")
    print(table.to_string())


def select_best_model(summary):
    """
    Selection rule (written down before looking at the results):
      1. DummyClassifier is just a baseline, so it is never selected.
      2. Find the best mean malignant recall among the real models.
      3. Keep every model within 1 percentage point of that best recall.
      4. From those, pick the one with the lowest benign false alarm rate.
    Only the training CV results are used here, never the test set.
    """
    candidates = {name: m for name, m in summary.items() if name != "DummyClassifier"}
    best_recall = max(m["malignant_recall"]["mean"] for m in candidates.values())
    shortlist = [
        name
        for name, m in candidates.items()
        if m["malignant_recall"]["mean"] >= best_recall - RECALL_TOLERANCE
    ]
    chosen = min(shortlist, key=lambda n: candidates[n]["benign_false_alarm_rate"]["mean"])

    info = {
        "rule": (
            "Exclude the Dummy baseline, keep models whose mean CV malignant recall is within "
            f"{RECALL_TOLERANCE:.2f} of the best, then pick the lowest CV benign false alarm rate."
        ),
        "best_malignant_recall": best_recall,
        "shortlist": shortlist,
        "selected_model": chosen,
    }
    return chosen, info


# ----------------------------------------------------------------------
# Task 4: test set evaluation
# ----------------------------------------------------------------------
def evaluate_on_test(model, X_test, y_test):
    y_pred = model.predict(X_test)

    # labels=[0, 1] -> rows are the true class, columns the predicted class
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    malignant_total = int(cm[0].sum())
    benign_total = int(cm[1].sum())
    missed_malignant = int(cm[0, 1])  # malignant predicted as benign (dangerous)
    false_alarms = int(cm[1, 0])  # benign predicted as malignant

    results = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision_benign": float(precision_score(y_test, y_pred)),
        "recall_benign": float(recall_score(y_test, y_pred)),
        "f1_benign": float(f1_score(y_test, y_pred)),
        "malignant_recall": float(recall_score(y_test, y_pred, pos_label=0)),
        "malignant_precision": float(precision_score(y_test, y_pred, pos_label=0)),
        "malignant_cases_total": malignant_total,
        "malignant_predicted_as_benign": missed_malignant,
        "benign_cases_total": benign_total,
        "benign_predicted_as_malignant": false_alarms,
        "confusion_matrix": {
            "labels": ["malignant (0)", "benign (1)"],
            "rows": "true class",
            "columns": "predicted class",
            "matrix": cm.tolist(),
        },
        "classification_report": classification_report(
            y_test, y_pred, target_names=CLASS_NAMES, output_dict=True
        ),
    }

    print(f"Accuracy:           {results['accuracy']:.4f}")
    print(f"Precision (benign): {results['precision_benign']:.4f}")
    print(f"Recall (benign):    {results['recall_benign']:.4f}")
    print(f"F1 (benign):        {results['f1_benign']:.4f}")
    print("\nClassification report:")
    print(classification_report(y_test, y_pred, target_names=CLASS_NAMES))
    print("Confusion matrix (rows = true, columns = predicted; order: malignant, benign):")
    print(cm)
    print(f"\nMalignant recall (pos_label=0): {results['malignant_recall']:.4f}")
    print(f"Malignant cases predicted as benign: {missed_malignant} out of {malignant_total}")
    print(f"Benign cases predicted as malignant (false alarms): {false_alarms} out of {benign_total}")
    return results, cm


def plot_confusion_matrix(cm, model_name):
    fig, ax = plt.subplots(figsize=(6, 5))
    display = ConfusionMatrixDisplay(cm, display_labels=["Malignant (0)", "Benign (1)"])
    display.plot(ax=ax, cmap="Blues", values_format="d", colorbar=False)
    ax.set_title(f"Confusion matrix - {model_name} (test set)")
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "confusion_matrix.png", dpi=150)
    plt.close()


def to_builtin(obj):
    """Lets json.dump handle numpy numbers."""
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    raise TypeError(f"Cannot save {type(obj)} to JSON")


# ----------------------------------------------------------------------
def main():
    FIG_DIR.mkdir(exist_ok=True)

    # --- Task 1: load + EDA (descriptive checks only, nothing is learned from the data) ---
    df, target_names = load_data()
    explore_data(df, target_names)
    df, n_missing, n_duplicates = check_data_quality(df)

    X = df.drop(columns="target")
    y = df["target"]

    # --- Task 2: split first, so every later step only ever sees the training data ---
    section("3. TRAIN / TEST SPLIT")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )
    print(f"Train: {X_train.shape[0]} samples, Test: {X_test.shape[0]} samples")
    print(f"Malignant share  - train: {(y_train == 0).mean():.3f}, test: {(y_test == 0).mean():.3f}")

    # --- Task 1 (continued): plots and informative features, training data only ---
    section("4. EDA ON TRAINING DATA")
    plot_class_distribution(y, y_train, y_test)
    corr = plot_correlation_heatmap(X_train)
    eda_info = find_informative_features(X_train, y_train, corr)
    print("\nSaved figures/class_distribution.png and figures/correlation_heatmap.png")

    # --- Task 3: compare models with cross-validation on the training set ---
    section("5. MODEL COMPARISON (cross-validation)")
    models = build_models()
    cv_summary = run_cross_validation(models, X_train, y_train)
    print_cv_table(cv_summary)

    best_name, selection_info = select_best_model(cv_summary)
    print("\nModel selection:")
    print("  Rule:", selection_info["rule"])
    print(f"  Best mean malignant recall: {selection_info['best_malignant_recall']:.4f}")
    print("  Models within the tolerance:", ", ".join(selection_info["shortlist"]))
    print("  Selected model:", best_name)

    # --- Task 4: fit the chosen pipeline on the training set, test it once ---
    section(f"6. TEST SET EVALUATION - {best_name}")
    best_model = models[best_name]
    best_model.fit(X_train, y_train)
    test_results, cm = evaluate_on_test(best_model, X_test, y_test)
    plot_confusion_matrix(cm, best_name)
    print("\nSaved figures/confusion_matrix.png")

    # --- Task 5: save the fitted pipeline and all the numbers ---
    joblib.dump(best_model, MODEL_PATH)

    metrics = {
        "dataset": {
            "source": "sklearn.datasets.load_breast_cancer()",
            "n_samples": int(len(df)),
            "n_features": int(X.shape[1]),
            "class_counts": {
                "malignant (0)": int((y == 0).sum()),
                "benign (1)": int((y == 1).sum()),
            },
            "missing_values": n_missing,
            "duplicate_rows": n_duplicates,
            "train_size": int(len(X_train)),
            "test_size": int(len(X_test)),
            "split": "80/20, stratified, random_state=42",
        },
        "eda": eda_info,
        "cross_validation": {
            "setup": "StratifiedKFold(n_splits=5, shuffle=True, random_state=42) on the training set",
            "note": "precision/recall/f1 use benign (1) as positive class; malignant_* use pos_label=0",
            "results": cv_summary,
        },
        "model_selection": selection_info,
        "test_set": test_results,
        "environment": {
            "python": platform.python_version(),
            "scikit-learn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
    }
    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=2, default=to_builtin)

    section("DONE")
    print(f"Saved {MODEL_PATH.name} and {METRICS_PATH.name}")


if __name__ == "__main__":
    main()
