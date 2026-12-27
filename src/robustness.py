"""Step 4: does the identity result hold wave by wave and among party leaners?

Re-estimates model (3) of covariate_blocks.py (socioeconomic controls,
national identity and independence stance) separately for each survey wave of
the main sample, for the 2013 leaners, and for everyone together. The leaners
are kept apart because they were asked a different question: which way they
lean, after naming no specific party (see PARTY_RULES in recode.py). For each
sample it reports the main average marginal effects and the cross-validated
AUC of the socioeconomic-only model and of model (3).

Outputs: output/tables/robustness.{tex,md}

Run from the repository root:  python -m src.robustness
"""

from __future__ import annotations

import pandas as pd

from src.build_sample import load_partisans
from src.config import N_FOLDS, TABLE_DIR, ensure_output_dirs
from src.covariate_blocks import BLOCKS, cross_validated_predictions, fit_block, fold_aucs
from src.marginal_effects import average_marginal_effects
from src.tables import (
    latex_row,
    markdown_header,
    markdown_row,
    stars,
    write_latex,
    write_lines,
)

SES_ONLY = BLOCKS["(1) Socioeconomic"]
MODEL_3 = BLOCKS["(3) + Independence"]

ROWS = [
    ("C(identity, Treatment('Both'))[T.Taiwanese]", "Identifies as Taiwanese (vs. both)"),
    ("C(identity, Treatment('Both'))[T.Chinese]", "Identifies as Chinese (vs. both)"),
    (
        "C(independence, Treatment('Status quo'))[T.Independence]",
        "Favors independence (vs. status quo)",
    ),
    (
        "C(independence, Treatment('Status quo'))[T.Unification]",
        "Favors unification (vs. status quo)",
    ),
]


def samples(data: pd.DataFrame) -> dict[str, tuple[pd.DataFrame, bool]]:
    """Name -> (sample, whether wave dummies apply)."""
    supporters = data[data["leaner"] == 0].reset_index(drop=True)
    out = {"Main sample": (supporters, True)}
    for wave in sorted(supporters["wave"].unique()):
        out[str(wave)] = (supporters[supporters["wave"] == wave].reset_index(drop=True), False)
    out["2013 leaners"] = (data[data["leaner"] == 1].reset_index(drop=True), False)
    out["Supporters and leaners"] = (data, True)
    return out


CATEGORICAL = ["identity", "independence", "education", "marital_status"]


def drop_perfect_predictors(sample: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Drop categories in which every respondent backs the same party.

    Such a category predicts the outcome perfectly, so its coefficient is not
    identified and the logit fails to converge. As Stata's logit does, the
    affected respondents are dropped and the omission is reported.
    """
    notes = []
    for column in CATEGORICAL:
        for level, group in sample.groupby(column):
            if group["dpp"].nunique() == 1:
                party = "DPP" if group["dpp"].iat[0] == 1 else "KMT"
                notes.append(f"{column} = {level} (all {len(group)} {party})")
                sample = sample[sample[column] != level]
    return sample.reset_index(drop=True), notes


def without_wave(terms: list[str]) -> list[str]:
    return [term for term in terms if term != "C(wave)"]


def cv_auc(data: pd.DataFrame, terms: list[str]) -> tuple[float, float]:
    aucs = fold_aucs(data, cross_validated_predictions(data, terms))
    return aucs.mean(), aucs.std()


def estimate(data: pd.DataFrame) -> pd.DataFrame:
    columns, dropped = {}, {}
    for name, (sample, pooled) in samples(data).items():
        sample, notes = drop_perfect_predictors(sample)
        if notes:
            dropped[name] = notes
        ses = SES_ONLY if pooled else without_wave(SES_ONLY)
        full = MODEL_3 if pooled else without_wave(MODEL_3)
        effects = average_marginal_effects(fit_block(sample, full))
        column = {}
        for key, label in ROWS:
            if key not in effects.index:  # category dropped as a perfect predictor
                column[label], column[f"{label} se"] = "n.i.", ""
                continue
            row = effects.loc[key]
            column[label] = f"{row['ame']:.3f}{stars(row['p'])}"
            column[f"{label} se"] = f"({row['se']:.3f})"
        ses_auc, full_auc = cv_auc(sample, ses), cv_auc(sample, full)
        column["AUC, socioeconomic only"] = f"{ses_auc[0]:.3f} ({ses_auc[1]:.3f})"
        column["AUC, model (3)"] = f"{full_auc[0]:.3f} ({full_auc[1]:.3f})"
        column["Observations"] = f"{len(sample):,}"
        columns[name] = column
    table = pd.DataFrame(columns)
    table.attrs["dropped"] = dropped
    return table


def write_tables(table: pd.DataFrame) -> None:
    names = list(table.columns)
    dropped = [
        f"n.i.: not identified. Dropped as perfect predictors in {name}: {'; '.join(notes)}."
        for name, notes in table.attrs["dropped"].items()
    ]
    md, tex = markdown_header(names), []
    for label in table.index:
        shown, cells = "" if label.endswith(" se") else label, list(table.loc[label])
        if label == "AUC, socioeconomic only":
            tex.append("\\midrule")
            tex.append(
                f"\\multicolumn{{{len(names) + 1}}}{{l}}"
                f"{{\\textit{{Out-of-sample AUC ({N_FOLDS}-fold CV)}}}} \\\\"
            )
        md.append(markdown_row(shown, cells))
        tex.append(latex_row(shown, cells))
    write_lines(TABLE_DIR / "robustness.md", [*md, "", *dropped])
    write_latex(
        TABLE_DIR / "robustness.tex",
        caption="Robustness of model (3): by survey wave and among party leaners",
        label="tab:robustness",
        n_columns=len(names),
        header=" & " + " & ".join(names) + " \\\\",
        body=tex,
        notes=[
            "Average marginal effects on the probability of DPP (versus KMT)",
            "identification from model (3), with HC1 standard errors in parentheses. All columns control for",
            "age, sex, education, marital status and income; pooled columns add wave fixed effects.",
            "The main sample holds respondents who named a side in the support question. Leaners named one",
            "only when asked which way they lean.",
            "$^{*}p<0.1$, $^{**}p<0.05$, $^{***}p<0.01$.",
            *dropped,
        ],
    )


def main() -> pd.DataFrame:
    ensure_output_dirs()
    table = estimate(load_partisans(include_leaners=True))
    write_tables(table)
    print(table.to_string())
    return table


if __name__ == "__main__":
    main()
