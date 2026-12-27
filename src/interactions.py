"""Step 5: does class matter differently for Taiwanese identifiers and everyone else?

Adds interactions with Taiwanese identity to model (3) of covariate_blocks.py,
one set at a time, and reports the likelihood-ratio test of each set and the
cross-validated AUC with it included. A second table gives the DPP share by age
group and identity, the one interaction the tests pick up.

Outputs: output/tables/interactions.{tex,md} and output/tables/age_identity.md

Run from the repository root:  python -m src.interactions
"""

from __future__ import annotations

import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import chi2

from src.build_sample import load_partisans
from src.config import TABLE_DIR, ensure_output_dirs
from src.covariate_blocks import BLOCKS, cross_validated_predictions, fold_aucs, formula
from src.tables import (
    format_p_value,
    latex_row,
    markdown_header,
    markdown_row,
    write_latex,
    write_lines,
)

MODEL_3 = BLOCKS["(3) + Independence"]
EDUCATION_LEVELS = ["Primary or less", "Junior high", "Junior college", "University", "Graduate"]

INCOME = [
    "taiwanese:income_personal",
    "taiwanese:income_personal_missing",
    "taiwanese:income_household",
    "taiwanese:income_household_missing",
]
# Explicit dummies keep senior high as the reference and the design matrix at full rank.
EDUCATION = [f"taiwanese:I((education == '{level}') * 1)" for level in EDUCATION_LEVELS]

INTERACTIONS = {
    "Income": INCOME,
    "Education": EDUCATION,
    "Income and education": INCOME + EDUCATION,
    "Sex": ["taiwanese:female"],
    "Age": ["taiwanese:age_decades"],
}
AGE_BINS = [0, 35, 50, 65, 120]
AGE_LABELS = ["35 or younger", "36 to 50", "51 to 65", "Over 65"]


def interaction_tests(data: pd.DataFrame) -> pd.DataFrame:
    base = smf.logit(formula(MODEL_3), data=data).fit(disp=False, maxiter=200)
    rows = {
        "None (model 3)": {
            "lr": None,
            "df": None,
            "p": None,
            "cv_auc": fold_aucs(data, cross_validated_predictions(data, MODEL_3)).mean(),
        }
    }
    for name, terms in INTERACTIONS.items():
        model = smf.logit(formula(MODEL_3 + terms), data=data).fit(disp=False, maxiter=200)
        statistic, df = 2 * (model.llf - base.llf), len(terms)
        rows[name] = {
            "lr": statistic,
            "df": df,
            "p": chi2.sf(statistic, df),
            "cv_auc": fold_aucs(data, cross_validated_predictions(data, MODEL_3 + terms)).mean(),
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def age_by_identity(data: pd.DataFrame) -> pd.DataFrame:
    """DPP share and group size by age group, for Taiwanese and "both" identifiers."""
    kept = data[data["identity"].isin(["Taiwanese", "Both"])]
    groups = pd.cut(kept["age"], AGE_BINS, labels=AGE_LABELS)
    return kept.groupby([groups, "identity"], observed=True)["dpp"].agg(["mean", "size"]).unstack()


def write_tables(tests: pd.DataFrame, shares: pd.DataFrame) -> None:
    columns = ["LR statistic", "Degrees of freedom", "p-value", "Out-of-sample AUC"]
    md, tex = markdown_header(columns, corner="Interacted with Taiwanese identity"), []
    for name, row in tests.iterrows():
        if pd.isna(row["lr"]):
            cells = ["", "", "", f"{row['cv_auc']:.3f}"]
        else:
            cells = [
                f"{row['lr']:.2f}",
                f"{row['df']:.0f}",
                format_p_value(row["p"]),
                f"{row['cv_auc']:.3f}",
            ]
        md.append(markdown_row(name, cells))
        tex.append(latex_row(name, [cell.replace("<0.001", "$<$0.001") for cell in cells]))
    write_lines(TABLE_DIR / "interactions.md", md)
    write_latex(
        TABLE_DIR / "interactions.tex",
        caption="Does the role of each variable differ for Taiwanese identifiers?",
        label="tab:interactions",
        n_columns=4,
        header="Interacted with Taiwanese identity & LR statistic & d.f. & $p$-value & AUC \\\\",
        body=tex,
        notes=[
            "Each row adds interactions between Taiwanese identity and the named variables to model (3).",
            "Likelihood-ratio tests against model (3). AUC from 5-fold cross-validation.",
        ],
    )

    md = markdown_header(["Taiwanese", "Both Taiwanese and Chinese"], corner="Age")
    for age, row in shares.iterrows():
        cells = [
            f"{row[('mean', identity)]:.1%} (n = {row[('size', identity)]:.0f})"
            for identity in ("Taiwanese", "Both")
        ]
        md.append(markdown_row(age, cells))
    write_lines(TABLE_DIR / "age_identity.md", md)


def main() -> pd.DataFrame:
    ensure_output_dirs()
    data = load_partisans()
    data["taiwanese"] = (data["identity"] == "Taiwanese").astype(int)
    tests, shares = interaction_tests(data), age_by_identity(data)
    write_tables(tests, shares)
    print(tests.to_string(float_format=lambda v: f"{v:.3f}"))
    print(shares.to_string(float_format=lambda v: f"{v:.3f}"))
    return tests


if __name__ == "__main__":
    main()
