"""Step 7: the remaining figures quoted in the text of the paper.

Everything the paper cites that is not already in another table: group shares,
the joint test of the two income measures, and the out-of-sample AUC of income
and education alone and of national identity alone.

Output: output/tables/text_numbers.md

Run from the repository root:  python -m src.text_numbers
"""

from __future__ import annotations

import pandas as pd
import statsmodels.formula.api as smf

from src.build_sample import load_partisans
from src.config import SAMPLE_PATH, TABLE_DIR, ensure_output_dirs
from src.covariate_blocks import BLOCKS, cross_validated_predictions, fold_aucs, formula
from src.interactions import AGE_BINS, AGE_LABELS
from src.tables import format_p_value, markdown_header, markdown_row, write_lines

INCOME_AND_EDUCATION = [
    "C(education, Treatment('Senior high'))",
    "income_personal",
    "income_personal_missing",
    "income_household",
    "income_household_missing",
]
IDENTITY_ONLY = ["C(identity, Treatment('Both'))"]


def group_shares(data: pd.DataFrame) -> pd.DataFrame:
    """Size, DPP share and Taiwanese-identifier share of each group named in the text."""
    reports_income = data[data["income_household_missing"] == 0]
    groupings = {
        "National identity": (data, data["identity"]),
        "Independence stance": (data, data["independence"]),
        "Education": (data, data["education"]),
        "Age": (data, pd.cut(data["age"], AGE_BINS, labels=AGE_LABELS)),
        "Sex": (data, data["female"].map({0: "Men", 1: "Women"})),
        "Household income tercile": (
            reports_income,
            pd.qcut(reports_income["income_household"], 3, labels=["Low", "Middle", "High"]),
        ),
    }
    rows = []
    for name, (sample, groups) in groupings.items():
        for group, members in sample.groupby(groups, observed=True):
            rows.append(
                {
                    "group": f"{name}: {group}",
                    "n": len(members),
                    "share": len(members) / len(sample),
                    "dpp": members["dpp"].mean(),
                    "taiwanese": (members["identity"] == "Taiwanese").mean(),
                }
            )
    return pd.DataFrame(rows)


def joint_income_p_value(data: pd.DataFrame) -> float:
    model = smf.logit(formula(BLOCKS["(1) Socioeconomic"]), data=data).fit(
        disp=False, maxiter=200, cov_type="HC1"
    )
    return float(model.wald_test("income_personal = 0, income_household = 0", scalar=True).pvalue)


def main() -> pd.DataFrame:
    ensure_output_dirs()
    data = load_partisans()
    shares = group_shares(data)
    aucs = {
        "Income and education only": INCOME_AND_EDUCATION,
        "National identity only": IDENTITY_ONLY,
    }

    lines = markdown_header(["n", "Share", "DPP share", "Identify as Taiwanese"], corner="Group")
    for _, row in shares.iterrows():
        lines.append(
            markdown_row(
                row["group"],
                [
                    f"{row['n']:,}",
                    f"{row['share']:.1%}",
                    f"{row['dpp']:.1%}",
                    f"{row['taiwanese']:.1%}",
                ],
            )
        )
    lines += ["", "| Quantity | Value |", "| --- | ---: |"]
    everyone = pd.read_csv(SAMPLE_PATH)
    lines.append(
        markdown_row(
            "Respondents in the waves of the main sample",
            [f"{everyone['wave'].isin(data['wave'].unique()).sum():,}"],
        )
    )
    lines.append(
        markdown_row(
            "Joint test of personal and household income, model (1), p-value",
            [format_p_value(joint_income_p_value(data))],
        )
    )
    for name, terms in aucs.items():
        auc = fold_aucs(data, cross_validated_predictions(data, terms)).mean()
        lines.append(markdown_row(f"Out-of-sample AUC, {name.lower()} (with wave)", [f"{auc:.3f}"]))
    write_lines(TABLE_DIR / "text_numbers.md", lines)
    print("\n".join(lines))
    return shares


if __name__ == "__main__":
    main()
