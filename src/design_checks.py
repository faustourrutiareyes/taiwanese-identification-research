"""Step 8: how sure are we of the main results, given how the survey was drawn?

The survey first samples townships and then people within them, so
neighbors can resemble each other and the HC1 standard errors of the main table
could be too small. This step recomputes the effect of Taiwanese identity with
standard errors clustered by township, with and without the survey's
selection weight. It also gives a 95% interval for how much each group of
variables adds to the out-of-sample AUC, from a bootstrap that redraws whole
townships and keeps the cross-validated predictions fixed.

Output: output/tables/design_checks.md

Run from the repository root:  python -m src.design_checks
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import patsy
from scipy.special import expit
from scipy.stats import norm
from sklearn.metrics import roc_auc_score

from src.build_sample import load_partisans
from src.config import SEED, TABLE_DIR, ensure_output_dirs
from src.covariate_blocks import BLOCKS, cross_validated_predictions, fit_block
from src.marginal_effects import average_marginal_effects
from src.tables import markdown_header, markdown_row, write_lines
from src.text_numbers import IDENTITY_ONLY, INCOME_AND_EDUCATION

TAIWANESE = "C(identity, Treatment('Both'))[T.Taiwanese]"
N_BOOTSTRAP = 2000


def weighted_logit(X: np.ndarray, y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Coefficients of a weighted logit by Newton's method."""
    beta = np.zeros(X.shape[1])
    for _ in range(100):
        p = expit(X @ beta)
        step = np.linalg.solve((X * (w * p * (1 - p))[:, None]).T @ X, X.T @ (w * (y - p)))
        beta += step
        if np.abs(step).max() < 1e-10:
            return beta
    raise RuntimeError("The weighted logit did not converge")


def clustered_effect(
    data: pd.DataFrame, terms: list[str], weights: np.ndarray
) -> tuple[float, float]:
    """Average marginal effect of Taiwanese identity and its clustered standard error."""
    design = patsy.dmatrix(" + ".join(terms), data, return_type="dataframe")
    X, y = design.to_numpy(), data["dpp"].to_numpy()
    beta = weighted_logit(X, y, weights)
    p = expit(X @ beta)
    bread = np.linalg.inv((X * (weights * p * (1 - p))[:, None]).T @ X)
    scores = (
        pd.DataFrame(X * (weights * (y - p))[:, None]).groupby(data["township"].to_numpy()).sum()
    )
    groups, n, k = len(scores), *X.shape
    correction = groups / (groups - 1) * (n - 1) / (n - k)
    covariance = correction * bread @ (scores.T.to_numpy() @ scores.to_numpy()) @ bread

    identity = [j for j, name in enumerate(design.columns) if name.startswith("C(identity")]
    low = X.copy()
    low[:, identity] = 0.0
    high = low.copy()
    high[:, design.columns.get_loc(TAIWANESE)] = 1.0
    p_high, p_low = expit(high @ beta), expit(low @ beta)
    gradient = np.average(
        high * (p_high * (1 - p_high))[:, None] - low * (p_low * (1 - p_low))[:, None],
        axis=0,
        weights=weights,
    )
    effect = np.average(p_high - p_low, weights=weights)
    return float(effect), float(np.sqrt(gradient @ covariance @ gradient))


def auc_gains(data: pd.DataFrame) -> pd.DataFrame:
    """Pooled out-of-fold AUC differences with percentile intervals."""
    models = {
        "class": INCOME_AND_EDUCATION,
        "identity": IDENTITY_ONLY,
        **{str(k): terms for k, terms in enumerate(BLOCKS.values(), start=1)},
    }
    scores = {name: cross_validated_predictions(data, terms) for name, terms in models.items()}
    comparisons = {
        "National identity alone, minus income and education alone": ("identity", "class"),
        "Model (2) minus model (1): adding identity": ("2", "1"),
        "Model (3) minus model (2): adding independence stance": ("3", "2"),
        "Model (4) minus model (3): adding the 2012 vote": ("4", "3"),
    }
    y = data["dpp"].to_numpy()
    members = list(data.groupby("township").indices.values())
    rng = np.random.default_rng(SEED)
    draws = {name: [] for name in models}
    for _ in range(N_BOOTSTRAP):
        chosen = rng.integers(0, len(members), len(members))
        rows = np.concatenate([members[i] for i in chosen])
        for name, score in scores.items():
            draws[name].append(roc_auc_score(y[rows], score[rows]))
    table = {}
    for label, (more, less) in comparisons.items():
        gap = np.array(draws[more]) - np.array(draws[less])
        low, high = np.percentile(gap, [2.5, 97.5])
        table[label] = {
            "gain": roc_auc_score(y, scores[more]) - roc_auc_score(y, scores[less]),
            "low": low,
            "high": high,
        }
    return pd.DataFrame.from_dict(table, orient="index")


def main() -> None:
    ensure_output_dirs()
    data = load_partisans()
    path = TABLE_DIR / "design_checks.md"
    if data["township"].isna().any():
        write_lines(path, ["The extracts do not hold the township of the respondents."])
        print("Skipped: no townships in the extracts.")
        return

    lines = markdown_header(["Effect", "Std. error", "95% CI"], corner="Taiwanese vs. both")
    specifications = {"HC1, unweighted (main table)": None, "Clustered": np.ones(len(data))}
    if (data["weight"] > 0).all():
        # Each wave counts as much as its number of supporters.
        weight = data["weight"] / data.groupby("wave")["weight"].transform("mean")
        specifications["Clustered, with the selection weight"] = weight.to_numpy()
    for model in ("(2) + Identity", "(3) + Independence"):
        for name, weights in specifications.items():
            if weights is None:
                row = average_marginal_effects(fit_block(data, BLOCKS[model])).loc[TAIWANESE]
                effect, se = row["ame"], row["se"]
            else:
                effect, se = clustered_effect(data, BLOCKS[model], weights)
            margin = norm.ppf(0.975) * se
            interval = f"[{effect - margin:.3f}, {effect + margin:.3f}]"
            cells = [f"{effect:.3f}", f"{se:.3f}", interval]
            lines.append(markdown_row(f"Model {model}: {name}", cells))
    if "Clustered, with the selection weight" not in specifications:
        lines += ["", "The selection weight is missing for some respondents, so it is not used."]

    counts = data.groupby("wave")["township"].nunique()
    by_wave = ", ".join(f"{count} in {wave}" for wave, count in counts.items())
    lines += ["", *markdown_header(["Gain", "95% CI"], corner="Out-of-sample AUC")]
    for label, row in auc_gains(data).iterrows():
        interval = f"[{row['low']:.3f}, {row['high']:.3f}]"
        lines.append(markdown_row(label, [f"{row['gain']:.3f}", interval]))
    lines += [
        "",
        f"Townships by wave: {by_wave}. Gains compare",
        "the pooled out-of-fold predictions, so they can differ slightly from the gaps between the",
        "fold averages in the main table.",
    ]
    write_lines(path, lines)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
