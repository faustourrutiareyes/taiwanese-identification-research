"""Step 6: how well can flexible models predict party identification?

Compares a logit with tree-based learners on one stratified 80/20 train/test
split, for the covariates of models (3) and (4) in covariate_blocks.py. The
comparison without past vote is the informative one: past vote predicts party
so well that it would hide any interaction between class and identity.

    * a single decision tree, unpruned and pruned by cost-complexity with
      5-fold CV (one-standard-error rule)
    * random forest, gradient boosting, XGBoost and CatBoost, each tuned by
      randomized search with 5-fold CV on the training set only

The test set is used only for the final scores. Each AUC is compared with the
logit's by a paired bootstrap over test respondents. The model shown in the
importance figure is the one with the best cross-validated AUC on the training
set, so the test set plays no part in choosing it. Importance is measured by
grouped permutation on the test set: all dummy columns that come from one
survey question are shuffled together, so a question with many categories is
not split across many small importances.

Outputs: output/tables/model_comparison.{csv,tex,md},
         output/tables/permutation_importance.csv and
         output/figures/permutation_importance_{without,with}_vote.png

Run from the repository root:  python -m src.ml_models   (add --fast for a
quick run with fewer search iterations)
"""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from scipy.stats import loguniform
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.build_sample import load_partisans
from src.config import FIGURE_DIR, N_FOLDS, SEED, TABLE_DIR, ensure_output_dirs
from src.tables import latex_row, markdown_header, markdown_row, write_latex, write_lines

# Survey questions used as predictors, grouped as in covariate_blocks.py.
CATEGORICAL = ["education", "marital_status", "identity", "independence", "wave"]
# Name of each covariate set -> (output suffix, categorical predictors).
SPECIFICATIONS = {
    "Model (3) covariates": ("without_vote", CATEGORICAL),
    "Model (4) covariates": ("with_vote", [*CATEGORICAL, "vote_2012"]),
}
LOGIT = "Logit"
NUMERIC = [
    "age",
    "female",
    "income_personal",
    "income_personal_missing",
    "income_household",
    "income_household_missing",
]
VARIABLE_LABELS = {
    "age": "Age",
    "female": "Sex",
    "education": "Education",
    "marital_status": "Marital status",
    "income_personal": "Personal income",
    "income_household": "Household income",
    "identity": "National identity",
    "independence": "Independence stance",
    "vote_2012": "2012 presidential vote",
    "wave": "Survey wave",
}


def design_matrix(
    data: pd.DataFrame, categorical: list[str]
) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """One-hot encode predictors; map each survey question to its columns."""
    X = pd.get_dummies(data[NUMERIC + categorical].astype({"wave": str}), columns=categorical)
    X = X.astype(float)
    groups: dict[str, list[str]] = {}
    for variable in VARIABLE_LABELS:
        columns = [
            column
            for column in X.columns
            if column == variable or column.startswith(f"{variable}_")
        ]
        if columns:
            groups[variable] = columns
    return X, groups


def search(estimator, distributions: dict, n_iter: int, cv) -> RandomizedSearchCV:
    return RandomizedSearchCV(
        estimator,
        distributions,
        n_iter=n_iter,
        cv=cv,
        scoring="roc_auc",
        random_state=SEED,
        n_jobs=-1,
    )


def pruned_tree(X_train: pd.DataFrame, y_train: pd.Series, cv) -> DecisionTreeClassifier:
    """Cost-complexity pruning, choosing the simplest tree within 1 SE of the best."""
    path = DecisionTreeClassifier(random_state=SEED).cost_complexity_pruning_path(X_train, y_train)
    alphas = np.unique(path.ccp_alphas)[:-1]  # the largest alpha leaves only the root
    scores = []
    for alpha in alphas:
        tree = DecisionTreeClassifier(random_state=SEED, ccp_alpha=float(alpha))
        fold_scores = cross_val_score(tree, X_train, y_train, cv=cv, scoring="accuracy", n_jobs=-1)
        scores.append((alpha, fold_scores.mean(), fold_scores.std() / np.sqrt(len(fold_scores))))
    scores = pd.DataFrame(scores, columns=["alpha", "mean", "se"])
    best = scores.loc[scores["mean"].idxmax()]
    eligible = scores[scores["mean"] >= best["mean"] - best["se"]]
    alpha = float(eligible["alpha"].max())
    return DecisionTreeClassifier(random_state=SEED, ccp_alpha=alpha)


def candidate_models(n_iter: int, cv, X_train, y_train) -> dict:
    return {
        # Scaling leaves an unpenalized logit's predictions unchanged but makes the optimizer
        # converge to the same digits on every machine.
        LOGIT: make_pipeline(StandardScaler(), LogisticRegression(C=1e6, max_iter=10_000)),
        "Decision tree (unpruned)": DecisionTreeClassifier(random_state=SEED),
        "Decision tree (pruned, CV)": pruned_tree(X_train, y_train, cv),
        "Random forest": search(
            RandomForestClassifier(random_state=SEED),
            {
                "n_estimators": [200, 400, 700],
                "max_depth": [None, 5, 10, 20],
                "min_samples_leaf": [1, 2, 5, 10],
                "max_features": ["sqrt", "log2", None],
            },
            n_iter,
            cv,
        ),
        "Gradient boosting": search(
            GradientBoostingClassifier(random_state=SEED),
            {
                "n_estimators": [100, 200, 300],
                "learning_rate": loguniform(0.01, 0.3),
                "max_depth": [1, 2, 3, 4],
                "subsample": [0.6, 0.8, 1.0],
            },
            n_iter,
            cv,
        ),
        "XGBoost": search(
            XGBClassifier(eval_metric="logloss", random_state=SEED, n_jobs=1),
            {
                "n_estimators": [100, 200, 400],
                "learning_rate": loguniform(0.01, 0.3),
                "max_depth": [2, 3, 4, 6],
                "subsample": [0.6, 0.8, 1.0],
                "colsample_bytree": [0.6, 0.8, 1.0],
                "min_child_weight": [1, 3, 5],
            },
            n_iter,
            cv,
        ),
        "CatBoost": search(
            CatBoostClassifier(
                random_state=SEED, verbose=0, allow_writing_files=False, thread_count=1
            ),
            {
                "iterations": [200, 400],
                "learning_rate": loguniform(0.01, 0.3),
                "depth": [3, 4, 6],
                "l2_leaf_reg": [1, 3, 5, 7],
            },
            n_iter,
            cv,
        ),
    }


def grouped_permutation_importance(
    model, X_test: pd.DataFrame, y_test: pd.Series, groups: dict, repeats: int = 30
) -> pd.DataFrame:
    """Mean drop in test AUC when all columns of one question are shuffled together."""
    rng = np.random.default_rng(SEED)
    baseline = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
    rows = []
    for variable, columns in groups.items():
        drops = []
        for _ in range(repeats):
            shuffled = X_test.copy()
            order = rng.permutation(len(X_test))
            shuffled[columns] = X_test[columns].to_numpy()[order]
            drops.append(baseline - roc_auc_score(y_test, model.predict_proba(shuffled)[:, 1]))
        rows.append(
            {"variable": VARIABLE_LABELS[variable], "auc_drop": np.mean(drops), "sd": np.std(drops)}
        )
    return pd.DataFrame(rows).sort_values("auc_drop", ascending=False)


def auc_difference_interval(
    y: np.ndarray, probability: np.ndarray, reference: np.ndarray, draws: int = 2_000
) -> tuple[float, float]:
    """95% interval for AUC(probability) - AUC(reference), resampling test respondents in pairs."""
    rng = np.random.default_rng(SEED)
    differences = []
    while len(differences) < draws:
        rows = rng.integers(0, len(y), len(y))
        if y[rows].min() == y[rows].max():  # AUC needs both parties
            continue
        differences.append(
            roc_auc_score(y[rows], probability[rows]) - roc_auc_score(y[rows], reference[rows])
        )
    low, high = np.percentile(differences, [2.5, 97.5])
    return float(low), float(high)


def write_tables(results: pd.DataFrame) -> None:
    results.to_csv(TABLE_DIR / "model_comparison.csv", index=False)
    columns = ["CV AUC (training set)", "Test accuracy", "Test F1 (DPP)", "Test AUC"]
    md = markdown_header([*columns, "Test AUC minus logit [95% CI]"], corner="Model")
    tex = []
    for specification, rows in results.groupby("specification", sort=False):
        md.append(f"| *{specification}* | | | | | |")
        tex.append(f"\\multicolumn{{6}}{{l}}{{\\textit{{{specification}}}}} \\\\")
        for row in rows.itertuples():
            cells = [f"{v:.3f}" for v in (row.cv_auc, row.accuracy, row.f1_dpp, row.auc)]
            if row.model == LOGIT:
                cells.append("")
            else:
                cells.append(f"{row.auc_diff:+.3f} [{row.diff_low:+.3f}, {row.diff_high:+.3f}]")
            md.append(markdown_row(row.model, cells))
            tex.append(latex_row(row.model, cells))
    write_lines(TABLE_DIR / "model_comparison.md", md)
    write_latex(
        TABLE_DIR / "model_comparison.tex",
        caption="Out-of-sample performance on the held-out 20\\% test set",
        label="tab:model_comparison",
        n_columns=5,
        header="Model & CV AUC (training set) & Accuracy & F1 (DPP) & AUC & AUC minus logit [95\\% CI] \\\\",
        body=tex,
        small=False,
    )


def plot_importance(importance: pd.DataFrame, title: str, suffix: str) -> None:
    ordered = importance.iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.barh(ordered["variable"], ordered["auc_drop"], xerr=ordered["sd"], color="#3b6ea5")
    ax.axvline(0, color="grey", linewidth=0.8)
    ax.set_xlabel("Drop in test AUC when the variable is shuffled")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / f"permutation_importance_{suffix}.png", dpi=200)
    plt.close(fig)


def compare_models(data: pd.DataFrame, categorical: list[str], n_iter: int):
    """Tune and score every model on one covariate set; also return its importance table."""
    X, groups = design_matrix(data, categorical)
    y = data["dpp"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED
    )
    cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)

    rows, fitted, probabilities = [], {}, {}
    for name, model in candidate_models(n_iter, cv, X_train, y_train).items():
        model = clone(model).fit(X_train, y_train)
        best = getattr(model, "best_estimator_", model)
        if isinstance(model, RandomizedSearchCV):
            cv_auc = model.best_score_
        else:
            cv_auc = cross_val_score(model, X_train, y_train, cv=cv, scoring="roc_auc").mean()
        fitted[name] = best
        probabilities[name] = best.predict_proba(X_test)[:, 1]
        prediction = (probabilities[name] >= 0.5).astype(int)
        auc = roc_auc_score(y_test, probabilities[name])
        low, high = auc_difference_interval(
            y_test.to_numpy(), probabilities[name], probabilities[LOGIT]
        )
        rows.append(
            {
                "model": name,
                "cv_auc": cv_auc,
                "accuracy": accuracy_score(y_test, prediction),
                "f1_dpp": f1_score(y_test, prediction),
                "auc": auc,
                "auc_diff": auc - roc_auc_score(y_test, probabilities[LOGIT]),
                "diff_low": low,
                "diff_high": high,
            }
        )

    results = pd.DataFrame(rows)
    best_name = results.loc[results["cv_auc"].idxmax(), "model"]
    importance = grouped_permutation_importance(fitted[best_name], X_test, y_test, groups)
    return results, best_name, importance


def main(fast: bool = False) -> pd.DataFrame:
    ensure_output_dirs()
    data = load_partisans()
    tables, importances = [], []
    for specification, (suffix, categorical) in SPECIFICATIONS.items():
        results, best_name, importance = compare_models(data, categorical, 5 if fast else 30)
        results.insert(0, "specification", specification)
        importance.insert(0, "specification", specification)
        tables.append(results)
        importances.append(importance)
        plot_importance(importance, f"Grouped permutation importance, {best_name}", suffix)
        print(f"\n{specification}")
        print(results.iloc[:, 1:].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
        print(f"\nGrouped permutation importance ({best_name}):")
        print(importance.iloc[:, 1:].to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    results = pd.concat(tables, ignore_index=True)
    write_tables(results)
    pd.concat(importances).to_csv(TABLE_DIR / "permutation_importance.csv", index=False)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--fast", action="store_true", help="fewer search iterations")
    main(fast=parser.parse_args().fast)
