"""Does national identity separate DPP from KMT supporters more in 2023 than in 2003?

Runs the models of covariate_blocks.py separately in each of eight survey years
(waves.py). Every year gets its own models because the questions are not
identical: a change between two years that asked the party question differently
can come from the wording. The comparisons over time therefore stay within years
that asked it the same way.

For each year the step reports

* who the supporters are, and how they and all adults answer on identity,
* the out-of-sample AUC of income and education, of all socioeconomic variables,
  and the gain from adding identity and then the stance on independence,
* average marginal effects with standard errors clustered by township, and the same
  effects as odds ratios, which do not move with the DPP's overall share,
* one test per measure of a steady change over the eight years,
* the DPP's share of supporters by identity and by education,
* whether income and education add to model (3), and whether they matter differently
  for people who identify as Taiwanese,
* the same gains when small parties join their camp and when leaners are added.

The AUC comes from 5-fold cross-validation repeated with different folds, with
predictions averaged over the repeats. Intervals come from a bootstrap that
redraws whole townships and keeps the predictions fixed.

Outputs: output/tables/trend.md and output/figures/trend.png

Run from the repository root, with the original files in Data/srda/:
    python -m src.trend
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import patsy
import statsmodels.formula.api as smf
from scipy.stats import chi2, norm, rankdata, t
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.config import FIGURE_DIR, N_FOLDS, SEED, TABLE_DIR, ensure_output_dirs
from src.covariate_blocks import BLOCKS, formula
from src.interactions import EDUCATION, INCOME
from src.marginal_effects import average_marginal_effects
from src.robustness import drop_perfect_predictors, without_wave
from src.tables import format_p_value, markdown_header, markdown_row, write_lines
from src.text_numbers import INCOME_AND_EDUCATION
from src.waves import WAVES, load_all, partisans, usable

N_REPEATS = 20
N_BOOTSTRAP = 2000

MODELS = {
    "class": INCOME_AND_EDUCATION,
    "ses": without_wave(BLOCKS["(1) Socioeconomic"]),
    "identity": without_wave(BLOCKS["(2) + Identity"]),
    "independence": without_wave(BLOCKS["(3) + Independence"]),
}
GAINS = {"identity_gain": ("identity", "ses"), "independence_gain": ("independence", "identity")}

TAIWANESE = "C(identity, Treatment('Both'))[T.Taiwanese]"
INDEPENDENCE = "C(independence, Treatment('Status quo'))[T.Independence]"
EFFECTS = {
    "taiwanese_2": ("identity", TAIWANESE),
    "taiwanese_3": ("independence", TAIWANESE),
    "independence_3": ("independence", INDEPENDENCE),
}

# The same effects as log odds. An effect in points also moves with the DPP's overall
# share, because it has little room to grow where support is already rare or common.
LOG_ODDS = {"log_odds_2": "taiwanese_2", "log_odds_3": "taiwanese_3"}

# Pairs of years that asked the party question the same way.
COMPARISONS = [(2003, 2013), (2013, 2023), (2003, 2023), (2010, 2015), (2015, 2020), (2010, 2020)]


def auc(dpp: np.ndarray, score: np.ndarray) -> float:
    """Chance that a random DPP supporter scores above a random KMT supporter."""
    n_dpp = dpp.sum()
    ranks = rankdata(score)
    return (ranks[dpp == 1].sum() - n_dpp * (n_dpp + 1) / 2) / (n_dpp * (len(dpp) - n_dpp))


def out_of_fold(data: pd.DataFrame, terms: list[str]) -> np.ndarray:
    """Cross-validated probabilities, averaged over the repeats.

    The logit carries a very small ridge penalty. In one year a rare answer can
    belong to one party only, and a plain logit then has no finite solution.
    """
    X = patsy.dmatrix(" + ".join(terms), data, return_type="dataframe").drop(columns="Intercept")
    X, y = X.to_numpy(), data["dpp"].to_numpy()
    folds = RepeatedStratifiedKFold(n_splits=N_FOLDS, n_repeats=N_REPEATS, random_state=SEED)
    total = np.zeros(len(y))
    for train, test in folds.split(X, y):
        model = make_pipeline(StandardScaler(), LogisticRegression(C=100.0, max_iter=1000))
        total[test] += model.fit(X[train], y[train]).predict_proba(X[test])[:, 1]
    return total / N_REPEATS


def auc_with_draws(data: pd.DataFrame) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    """AUC of each model and each gain, and their values in the township bootstrap."""
    y = data["dpp"].to_numpy()
    scores = {name: out_of_fold(data, terms) for name, terms in MODELS.items()}
    members = list(data.groupby("township").indices.values())
    rng = np.random.default_rng(SEED)
    draws: dict[str, list[float]] = {name: [] for name in MODELS}
    for _ in range(N_BOOTSTRAP):
        rows = np.concatenate([members[i] for i in rng.integers(0, len(members), len(members))])
        for name, score in scores.items():
            draws[name].append(auc(y[rows], score[rows]))
    point = {name: auc(y, score) for name, score in scores.items()}
    values = {name: np.array(value) for name, value in draws.items()}
    for gain, (more, less) in GAINS.items():
        point[gain] = point[more] - point[less]
        values[gain] = values[more] - values[less]
    return point, values


def varying(terms: list[str], data: pd.DataFrame) -> list[str]:
    """Without the flags for missing income that are the same for everyone in this year."""
    return [t for t in terms if t not in data.columns or data[t].nunique() > 1]


def clustered_effects(data: pd.DataFrame) -> tuple[dict[str, tuple[float, float]], list[str]]:
    """Average marginal effects and log odds as (effect, standard error), by township."""
    data, dropped = drop_perfect_predictors(data)
    groups = pd.factorize(data["township"])[0]
    fits = {
        model: smf.logit(formula(varying(MODELS[model], data)), data=data).fit(
            disp=False, maxiter=200, cov_type="cluster", cov_kwds={"groups": groups}
        )
        for model in ("identity", "independence")
    }
    tables = {model: average_marginal_effects(fit) for model, fit in fits.items()}
    effects = {
        name: (tables[model].loc[term, "ame"], tables[model].loc[term, "se"])
        for name, (model, term) in EFFECTS.items()
    }
    for name, effect in LOG_ODDS.items():
        model, term = EFFECTS[effect]
        effects[name] = (fits[model].params[term], fits[model].bse[term])
    return effects, dropped


def shares(answers: pd.Series, weight: pd.Series | None = None) -> dict[str, float]:
    weight = pd.Series(1.0, index=answers.index) if weight is None else weight
    return (weight.groupby(answers).sum() / weight.sum()).to_dict()


def interval(values: np.ndarray) -> str:
    low, high = np.percentile(values, [2.5, 97.5])
    return f"[{low:.3f}, {high:.3f}]"


def normal_interval(effect: float, se: float) -> str:
    margin = norm.ppf(0.975) * se
    return f"[{effect - margin:.3f}, {effect + margin:.3f}]"


def sample_table(years: dict[int, pd.DataFrame]) -> list[str]:
    columns = [
        "Party question",
        "Independence question",
        "Respondents",
        "DPP",
        "KMT",
        "Share DPP",
        "Townships",
        "Taiwanese, all adults",
        "Taiwanese, DPP",
        "Taiwanese, KMT",
    ]
    lines = markdown_header(columns, corner="Year")
    for year, sample in years.items():
        data, adults = partisans(sample), sample[usable(sample)]
        dpp, kmt = data[data["dpp"] == 1], data[data["dpp"] == 0]
        cells = [
            "Supporter" if WAVES[year].supporter_question else "Support more",
            "Detailed" if WAVES[year].detailed_independence else "Three options",
            f"{len(sample):,}",
            f"{len(dpp):,}",
            f"{len(kmt):,}",
            f"{len(dpp) / len(data):.1%}",
            f"{data['township'].nunique()}",
            f"{shares(adults['identity'], adults['weight'])['Taiwanese']:.1%}",
            f"{(dpp['identity'] == 'Taiwanese').mean():.1%}",
            f"{(kmt['identity'] == 'Taiwanese').mean():.1%}",
        ]
        lines.append(markdown_row(str(year), cells))
    return lines


def auc_table(results: dict[int, tuple[dict, dict]]) -> list[str]:
    names = {
        "class": "Income and education",
        "ses": "(1) Socioeconomic",
        "identity": "(2) + Identity",
        "independence": "(3) + Independence",
        "identity_gain": "Gain from identity",
        "independence_gain": "Gain from independence",
    }
    lines = markdown_header(list(names.values()), corner="Year")
    for year, (point, draws) in results.items():
        cells = [
            f"{point[name]:.3f}"
            + (f" {interval(draws[name])}" if name in GAINS or name == "class" else "")
            for name in names
        ]
        lines.append(markdown_row(str(year), cells))
    return lines


def effect_table(effects: dict[int, tuple[dict, list[str]]]) -> list[str]:
    names = {
        "taiwanese_2": "Taiwanese vs. both, model (2)",
        "taiwanese_3": "Taiwanese vs. both, model (3)",
        "independence_3": "Independence vs. status quo, model (3)",
    }
    lines = markdown_header(list(names.values()), corner="Year")
    for year, (values, _) in effects.items():
        cells = [f"{values[name][0]:.3f} {normal_interval(*values[name])}" for name in names]
        lines.append(markdown_row(str(year), cells))
    notes = [f"{year}: {'; '.join(dropped)}" for year, (_, dropped) in effects.items() if dropped]
    if notes:
        lines += ["", "Dropped because the answer belongs to one party only: " + ". ".join(notes)]
    return lines


def odds_table(effects: dict[int, tuple[dict, list[str]]]) -> list[str]:
    """Odds ratios, which do not move with the DPP's overall share."""
    lines = markdown_header(["Model (2)", "Model (3)"], corner="Odds ratio, Taiwanese vs. both")
    for year, (values, _) in effects.items():
        cells = []
        for name in LOG_ODDS:
            effect, se = values[name]
            low, high = np.exp([effect - norm.ppf(0.975) * se, effect + norm.ppf(0.975) * se])
            cells.append(f"{np.exp(effect):.1f} [{low:.1f}, {high:.1f}]")
        lines.append(markdown_row(str(year), cells))
    return lines


def change_table(results: dict, effects: dict) -> list[str]:
    """Later year minus earlier year, for years with the same party question."""
    columns = [
        "AUC, income and education",
        "AUC, model (3)",
        "AUC gain from identity",
        "Taiwanese vs. both, model (2)",
        "Taiwanese vs. both, model (3)",
        "Log odds, model (2)",
        "Log odds, model (3)",
    ]
    lines = markdown_header(columns, corner="Change")
    for first, last in COMPARISONS:
        cells = []
        for name in ("class", "independence", "identity_gain"):
            change = results[last][0][name] - results[first][0][name]
            # Draws of two years are independent, and the seeds must not pair them up.
            order = np.random.default_rng(SEED).permutation(N_BOOTSTRAP)
            spread = results[last][1][name] - results[first][1][name][order]
            cells.append(f"{change:+.3f} {interval(spread)}")
        for name in ("taiwanese_2", "taiwanese_3", *LOG_ODDS):
            (late, late_se), (early, early_se) = effects[last][0][name], effects[first][0][name]
            change, se = late - early, float(np.hypot(late_se, early_se))
            cells.append(f"{change:+.3f} {normal_interval(change, se)}")
        lines.append(markdown_row(f"{first} to {last}", cells))
    return lines


def yearly_trend(
    years: list[int], estimates: np.ndarray, errors: np.ndarray, supporter_question: np.ndarray
) -> tuple[float, float, float]:
    """Change per decade, its standard error and p-value, from one line through every year.

    Each year counts by its precision, and years with the other party question may
    sit higher or lower. When the years scatter more around the line than their own
    standard errors explain, the standard error grows to match.
    """
    decades = (np.array(years) - np.mean(years)) / 10
    X = np.column_stack([np.ones(len(years)), decades, supporter_question.astype(float)])
    precision = 1 / errors**2
    covariance = np.linalg.inv((X * precision[:, None]).T @ X)
    line = covariance @ (X.T @ (precision * estimates))
    spare = len(years) - X.shape[1]
    scatter = (precision * (estimates - X @ line) ** 2).sum() / spare
    se = float(np.sqrt(covariance[1, 1] * max(1.0, scatter)))
    return float(line[1]), se, float(2 * t.sf(abs(line[1] / se), spare))


def trend_table(results: dict, effects: dict) -> list[str]:
    years = list(results)
    same = np.array([WAVES[year].supporter_question for year in years])
    measures = {
        "AUC, income and education": [
            (results[y][0]["class"], results[y][1]["class"].std()) for y in years
        ],
        "AUC, model (3)": [
            (results[y][0]["independence"], results[y][1]["independence"].std()) for y in years
        ],
        "AUC gain from identity": [
            (results[y][0]["identity_gain"], results[y][1]["identity_gain"].std()) for y in years
        ],
        "Taiwanese vs. both, model (2)": [effects[y][0]["taiwanese_2"] for y in years],
        "Taiwanese vs. both, model (3)": [effects[y][0]["taiwanese_3"] for y in years],
        "Log odds, model (2)": [effects[y][0]["log_odds_2"] for y in years],
        "Log odds, model (3)": [effects[y][0]["log_odds_3"] for y in years],
    }
    lines = markdown_header(["Change per decade", "95% interval", "p-value"], corner="Measure")
    for name, pairs in measures.items():
        estimates, errors = np.array(pairs, dtype=float).T
        slope, se, p_value = yearly_trend(years, estimates, errors, same)
        margin = t.ppf(0.975, len(years) - 3) * se
        cells = [f"{slope:+.3f}", f"[{slope - margin:.3f}, {slope + margin:.3f}]"]
        lines.append(markdown_row(name, [*cells, format_p_value(p_value)]))
    return lines


def dpp_share_table(years: dict[int, pd.DataFrame]) -> list[str]:
    groups = [
        ("identity", "Taiwanese"),
        ("identity", "Both"),
        ("education", "Primary or less"),
        ("education", "Senior high"),
        ("education", "University"),
    ]
    lines = markdown_header([group for _, group in groups], corner="DPP share among")
    for year, sample in years.items():
        data = partisans(sample)
        cells = []
        for column, group in groups:
            dpp = data.loc[data[column] == group, "dpp"]
            cells.append(f"{dpp.mean():.1%} (n = {len(dpp):,})")
        lines.append(markdown_row(str(year), cells))
    return lines


def likelihood_ratio(data: pd.DataFrame, fewer: list[str], more: list[str]) -> tuple[float, int]:
    """Statistic and degrees of freedom for adding terms to a logit.

    A rare combination of answers can belong to one party only. Its coefficient then
    grows without limit while the likelihood settles, so the fit only has to reach
    that limit, and the small ridge penalty that gets it there is negligible.
    """

    def fit(terms: list[str]) -> tuple[float, int]:
        X = patsy.dmatrix(" + ".join(terms), data, return_type="dataframe")
        scaled = StandardScaler().fit_transform(X.drop(columns="Intercept"))
        model = LogisticRegression(C=1e6, max_iter=20000, tol=1e-8).fit(scaled, data["dpp"])
        p = model.predict_proba(scaled)[np.arange(len(data)), data["dpp"].to_numpy(dtype=int)]
        return float(np.log(p).sum()), int(np.linalg.matrix_rank(X.to_numpy()))

    (small, small_rank), (large, large_rank) = fit(fewer), fit(more)
    return 2 * (large - small), large_rank - small_rank


def class_tests(data: pd.DataFrame) -> dict[str, tuple[float, int]]:
    """Does class add to identity and independence, and does it depend on identity?"""
    data = data.assign(taiwanese=(data["identity"] == "Taiwanese").astype(int))
    model_3 = MODELS["independence"]
    without_class = [term for term in model_3 if term not in INCOME_AND_EDUCATION]
    return {
        "added": likelihood_ratio(data, without_class, model_3),
        "interacted": likelihood_ratio(data, model_3, model_3 + INCOME + EDUCATION),
    }


def class_table(tests: dict[int, dict[str, tuple[float, int]]]) -> list[str]:
    """One test per year, and one for all years together, whose samples are independent."""
    columns = ["Income and education added", "Income and education times Taiwanese"]
    lines = markdown_header(columns, corner="Likelihood-ratio tests in model (3)")
    together = {
        name: tuple(sum(tests[year][name][i] for year in tests) for i in (0, 1))
        for name in ("added", "interacted")
    }
    for label, row in [*((str(year), tests[year]) for year in tests), ("All years", together)]:
        cells = [
            f"{statistic:.1f} (df = {df}, p-value {format_p_value(chi2.sf(statistic, df))})"
            for statistic, df in (row["added"], row["interacted"])
        ]
        lines.append(markdown_row(label, cells))
    return lines


def robustness_table(years: dict[int, pd.DataFrame], main: dict) -> list[str]:
    definitions = {"camp": "Small parties join their camp", "party_or_lean": "Leaners added"}
    columns = ["Main definition", *definitions.values()]
    lines = markdown_header(columns, corner="AUC gain from identity")
    for year, sample in years.items():
        point, draws = main[year]
        cells = [f"{point['identity_gain']:.3f} {interval(draws['identity_gain'])}"]
        for side in definitions:
            if side == "party_or_lean" and "lean" not in WAVES[year].columns:
                cells.append("Not asked")
                continue
            data = partisans(sample, side)
            point, draws = auc_with_draws(data)
            cells.append(
                f"{point['identity_gain']:.3f} {interval(draws['identity_gain'])}, N = {len(data):,}"
            )
        lines.append(markdown_row(str(year), cells))
    return lines


def plot(results: dict, effects: dict) -> None:
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4.3), sharex=True)
    years = list(results)
    series = [
        ("class", "Income and education", "#777777", "s"),
        ("ses", "(1) Socioeconomic", "#D55E00", "^"),
        ("identity", "(2) + Identity", "#0072B2", "o"),
        ("independence", "(3) + Independence", "#000000", "D"),
    ]
    for name, text, color, marker in series:
        values = [results[year][0][name] for year in years]
        left.plot(years, values, color=color, marker=marker, label=text)
    left.axhline(0.5, color="grey", linewidth=1, linestyle=":")
    left.set_ylabel("Out-of-sample AUC")
    left.set_ylim(0.45, 0.95)
    left.set_title("How well each model separates DPP from KMT", fontsize=10)
    left.legend(frameon=False, fontsize=8, loc="upper left", ncols=2)

    for same, face, text in (
        (True, "#0072B2", "Supporter of a party or camp"),
        (False, "white", "Supports which party more"),
    ):
        chosen = [year for year in years if WAVES[year].supporter_question is same]
        points = [effects[year][0]["taiwanese_2"] for year in chosen]
        right.errorbar(
            chosen,
            [effect for effect, _ in points],
            yerr=[norm.ppf(0.975) * se for _, se in points],
            fmt="o",
            color="#0072B2",
            markerfacecolor=face,
            capsize=3,
            label=text,
        )
    right.set_ylim(0, 0.8)
    right.set_ylabel("Effect on the probability of supporting the DPP")
    right.set_title("Taiwanese versus both, model (2)", fontsize=10)
    right.legend(
        frameon=False, fontsize=8, loc="lower right", title="Party question", title_fontsize=8
    )
    for axis in (left, right):
        axis.set_xticks(years, [f"'{year % 100:02d}" for year in years])
        axis.set_xlabel("Survey year")
        axis.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "trend.png", dpi=200)
    plt.close(fig)


def main() -> None:
    ensure_output_dirs()
    years = load_all()
    results = {year: auc_with_draws(partisans(sample)) for year, sample in years.items()}
    effects = {year: clustered_effects(partisans(sample)) for year, sample in years.items()}
    lines = [
        "# Party support in eight survey years, 2003 to 2023",
        "",
        "Supporters of the DPP or the KMT (or their camps, where the survey accepts a camp) with known",
        "age, education and marital status. Brackets hold 95% intervals.",
        "",
        "## Samples",
        "",
        *sample_table(years),
        "",
        "## Out-of-sample AUC",
        "",
        *auc_table(results),
        "",
        "## Average marginal effects on supporting the DPP",
        "",
        *effect_table(effects),
        "",
        "## The same effects as odds ratios",
        "",
        *odds_table(effects),
        "",
        "## Changes between years with the same party question",
        "",
        *change_table(results, effects),
        "",
        "## Steady change over the eight years",
        "",
        *trend_table(results, effects),
        "",
        "## DPP share by identity and education",
        "",
        *dpp_share_table(years),
        "",
        "## Is class hiding inside identity?",
        "",
        *class_table({year: class_tests(partisans(sample)) for year, sample in years.items()}),
        "",
        "## Other definitions of a supporter",
        "",
        *robustness_table(years, results),
    ]
    write_lines(TABLE_DIR / "trend.md", lines)
    plot(results, effects)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
