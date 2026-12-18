"""Step 3: how much does each block of covariates explain?

Estimates four nested logit models of DPP (versus KMT) identification among
partisans, adding one block of covariates at a time:

    1. Socioeconomic and demographic (age, sex, education, marital status,
       personal and household income, survey wave)
    2. + National self-identification (Taiwanese / Chinese / both)
    3. + Stance on independence versus unification
    4. + Vote in the 2012 presidential election

For each model it reports average marginal effects (marginal_effects.py) with
heteroskedasticity-robust standard errors, McFadden's pseudo R-squared, and the out-of-sample
AUC from stratified 5-fold cross-validation. The question is "identity or
class?", so the comparison of interest is how much fit each block adds.

Outputs: output/tables/covariate_blocks.{tex,md} and
         output/figures/roc_covariate_blocks.png

Run from the repository root:  python -m src.covariate_blocks
"""

from __future__ import annotations

import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold
from statsmodels.tools.sm_exceptions import ConvergenceWarning

from src.build_sample import load_partisans
from src.config import FIGURE_DIR, N_FOLDS, SEED, TABLE_DIR, ensure_output_dirs
from src.marginal_effects import average_marginal_effects
from src.tables import (
    latex_row,
    markdown_header,
    markdown_row,
    stars,
    write_latex,
    write_lines,
)

SES_TERMS = [
    "age_decades",
    "female",
    "C(education, Treatment('Senior high'))",
    "C(marital_status, Treatment('Married or cohabiting'))",
    "income_personal",
    "income_personal_missing",
    "income_household",
    "income_household_missing",
    "C(wave)",
]
IDENTITY_TERM = "C(identity, Treatment('Both'))"
INDEPENDENCE_TERM = "C(independence, Treatment('Status quo'))"
VOTE_TERM = "C(vote_2012, Treatment('Ma (KMT)'))"

BLOCKS = {
    "(1) Socioeconomic": SES_TERMS,
    "(2) + Identity": SES_TERMS + [IDENTITY_TERM],
    "(3) + Independence": SES_TERMS + [IDENTITY_TERM, INDEPENDENCE_TERM],
    "(4) + 2012 vote": SES_TERMS + [IDENTITY_TERM, INDEPENDENCE_TERM, VOTE_TERM],
}

# Rows shown in the table, in order: (design-matrix column, label).
# Marital status, wave dummies and income-missing flags are controls.
DISPLAY_ROWS = [
    ("age_decades", "Age (10 years)"),
    ("female", "Female"),
    ("C(education, Treatment('Senior high'))[T.Primary or less]", "Primary or less"),
    ("C(education, Treatment('Senior high'))[T.Junior high]", "Junior high"),
    ("C(education, Treatment('Senior high'))[T.Junior college]", "Junior college"),
    ("C(education, Treatment('Senior high'))[T.University]", "University"),
    ("C(education, Treatment('Senior high'))[T.Graduate]", "Graduate degree"),
    ("income_personal", "Personal income (NT\\$10k/month)"),
    ("income_household", "Household income (NT\\$10k/month)"),
    ("C(identity, Treatment('Both'))[T.Taiwanese]", "Identifies as Taiwanese"),
    ("C(identity, Treatment('Both'))[T.Chinese]", "Identifies as Chinese"),
    ("C(identity, Treatment('Both'))[T.Other or no answer]", "Identity: other or no answer"),
    ("C(independence, Treatment('Status quo'))[T.Independence]", "Favors independence"),
    ("C(independence, Treatment('Status quo'))[T.Unification]", "Favors unification"),
    ("C(independence, Treatment('Status quo'))[T.No answer]", "Independence: no answer"),
    ("C(vote_2012, Treatment('Ma (KMT)'))[T.Tsai (DPP)]", "Voted Tsai (DPP) in 2012"),
    ("C(vote_2012, Treatment('Ma (KMT)'))[T.Soong or blank]", "Voted Soong or blank"),
    ("C(vote_2012, Treatment('Ma (KMT)'))[T.Did not vote]", "Did not vote"),
    ("C(vote_2012, Treatment('Ma (KMT)'))[T.No answer]", "Vote: no answer"),
]
# Color-blind safe colors, with a dash pattern each so the curves also read in greyscale.
ROC_STYLES = [
    {"color": "#777777", "linestyle": ":"},
    {"color": "#D55E00", "linestyle": "--"},
    {"color": "#0072B2", "linestyle": "-."},
    {"color": "#000000", "linestyle": "-"},
]
GROUP_HEADERS = {
    "Primary or less": "Education (vs. senior high)",
    "Identifies as Taiwanese": "National identity (vs. both)",
    "Favors independence": "Independence stance (vs. status quo)",
    "Voted Tsai (DPP) in 2012": "2012 presidential vote (vs. Ma)",
}


def formula(terms: list[str]) -> str:
    return "dpp ~ " + " + ".join(terms)


def fit_block(data: pd.DataFrame, terms: list[str]):
    return smf.logit(formula(terms), data=data).fit(disp=False, cov_type="HC1")


def cross_validated_predictions(data: pd.DataFrame, terms: list[str]) -> np.ndarray:
    """Out-of-fold predicted probabilities from stratified K-fold CV."""
    folds = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    predictions = np.empty(len(data))
    for train_idx, test_idx in folds.split(data, data["dpp"]):
        with warnings.catch_warnings():
            # In the small single-wave samples (robustness.py) a rare category can
            # be perfectly separated within one training fold. The fit then stops
            # at a large finite coefficient, which only affects that category's
            # few test predictions. Full-sample fits are not affected.
            warnings.simplefilter("ignore", ConvergenceWarning)
            model = smf.logit(formula(terms), data=data.iloc[train_idx]).fit(disp=False)
        predictions[test_idx] = model.predict(data.iloc[test_idx])
    return predictions


def fold_aucs(data: pd.DataFrame, predictions: np.ndarray) -> np.ndarray:
    folds = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    return np.array(
        [
            roc_auc_score(data["dpp"].iloc[test_idx], predictions[test_idx])
            for _, test_idx in folds.split(data, data["dpp"])
        ]
    )


def summarize(data: pd.DataFrame) -> tuple[dict, pd.DataFrame, dict]:
    """Fit every block; return AME estimates, fit statistics and OOF predictions."""
    effects, fit_rows, oof = {}, [], {}
    for name, terms in BLOCKS.items():
        result = fit_block(data, terms)
        effects[name] = average_marginal_effects(result)
        oof[name] = cross_validated_predictions(data, terms)
        aucs = fold_aucs(data, oof[name])
        fit_rows.append(
            {
                "model": name,
                "n": int(result.nobs),
                "pseudo_r2": result.prsquared,
                "cv_auc": aucs.mean(),
                "cv_auc_sd": aucs.std(),
            }
        )
    return effects, pd.DataFrame(fit_rows), oof


def table_cells(effects: dict, fit: pd.DataFrame) -> list[tuple[str, list[str]]]:
    """Rows of (label, cells) shared by the LaTeX and Markdown writers."""
    rows: list[tuple[str, list[str]]] = []
    for column, label in DISPLAY_ROWS:
        if label in GROUP_HEADERS:
            rows.append((f"__header__{GROUP_HEADERS[label]}", []))
        estimates, errors = [], []
        for name in BLOCKS:
            frame = effects[name]
            if column in frame.index:
                row = frame.loc[column]
                estimates.append(f"{row['ame']:.3f}{stars(row['p'])}")
                errors.append(f"({row['se']:.3f})")
            else:
                estimates.append("")
                errors.append("")
        rows.append((label, estimates))
        rows.append(("", errors))
    rows.append(("__rule__", []))
    rows.append(("Marital status and wave controls", ["Yes"] * len(BLOCKS)))
    rows.append(("Observations", [f"{n:,}" for n in fit["n"]]))
    rows.append(("McFadden pseudo $R^2$", [f"{v:.3f}" for v in fit["pseudo_r2"]]))
    rows.append(
        (
            f"Out-of-sample AUC ({N_FOLDS}-fold CV)",
            [f"{m:.3f} ({s:.3f})" for m, s in zip(fit["cv_auc"], fit["cv_auc_sd"], strict=True)],
        )
    )
    return rows


def write_tables(rows: list[tuple[str, list[str]]]) -> None:
    tex, md = [], markdown_header(list(BLOCKS))
    for label, cells in rows:
        if label.startswith("__header__"):
            title = label.removeprefix("__header__")
            tex.append(f"\\multicolumn{{{len(BLOCKS) + 1}}}{{l}}{{\\textit{{{title}}}}} \\\\")
            md.append(f"| *{title}* |" + " |" * len(BLOCKS))
        elif label == "__rule__":
            tex.append("\\midrule")
        else:
            tex.append(latex_row(label, cells))
            md.append(markdown_row(label.replace("\\$", "$").replace("$R^2$", "R²"), cells))
    write_lines(TABLE_DIR / "covariate_blocks.md", md)
    write_latex(
        TABLE_DIR / "covariate_blocks.tex",
        caption="Nested logit models of DPP versus KMT identification: average marginal effects",
        label="tab:covariate_blocks",
        n_columns=len(BLOCKS),
        header=" & " + " & ".join(BLOCKS) + " \\\\",
        body=tex,
        notes=[
            "Sample is respondents to the 2012--2014 Taiwan Social Change Survey who",
            "identify with or lean toward the DPP or KMT. The outcome is 1 for the DPP. Entries are average",
            "marginal effects with heteroskedasticity-robust (HC1) standard errors in parentheses. For a",
            "category, the effect is the mean change in predicted probability from assigning everyone to it",
            "instead of the reference category. Income missing indicators are included. AUC is the mean",
            "(standard deviation) across folds of out-of-fold predictions.",
            "$^{*}p<0.1$, $^{**}p<0.05$, $^{***}p<0.01$.",
        ],
    )


def plot_roc(data: pd.DataFrame, oof: dict, fit: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(6, 5.5))
    for (name, predictions), auc, style in zip(oof.items(), fit["cv_auc"], ROC_STYLES, strict=True):
        fpr, tpr, _ = roc_curve(data["dpp"], predictions)
        ax.plot(fpr, tpr, linewidth=2, label=f"{name}  (AUC {auc:.3f})", **style)
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", linewidth=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("Out-of-fold ROC curves, DPP vs. KMT identification")
    ax.legend(loc="lower right", frameon=False)
    ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "roc_covariate_blocks.png", dpi=200)
    plt.close(fig)


def main() -> pd.DataFrame:
    ensure_output_dirs()
    data = load_partisans()
    effects, fit, oof = summarize(data)
    rows = table_cells(effects, fit)
    write_tables(rows)
    plot_roc(data, oof, fit)
    print(fit.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    return fit


if __name__ == "__main__":
    main()
