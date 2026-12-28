# Identity versus Class in the Taiwanese Electorate

[![Tests and reproducibility](https://github.com/faustourrutiareyes/taiwanese-identification-research/actions/workflows/tests.yml/badge.svg)](https://github.com/faustourrutiareyes/taiwanese-identification-research/actions/workflows/tests.yml)

Does national self-identification or socioeconomic position better explain which of Taiwan's two main parties a voter supports? Using the Taiwan Social Change Survey, this project compares nested models of DPP versus KMT support among 2,251 supporters of the two parties interviewed in 2012, 2013 and 2014.

**Main result.** Socioeconomic and demographic variables barely separate DPP from KMT supporters (out-of-sample AUC 0.62). Adding national identity raises the AUC to 0.755, and adding the respondent's stance on independence raises it to 0.81. Identifying as "Taiwanese" rather than "both Taiwanese and Chinese" is associated with a 45 percentage point higher probability of DPP support, holding class and demographics fixed. The identity gap holds in each survey wave (39 points in 2012, 33 in 2013 and 33 in 2014 in model 3) and, more weakly, among people who only lean toward a party (21 points). Flexible machine learning models (random forest, gradient boosting, XGBoost, CatBoost) do not clearly beat a logit with the same covariates, with or without past vote. The results also hold with standard errors clustered by township and with the survey's selection weights. Income and education play the same small role whichever way people identify; age is the exception, since older people who feel both Taiwanese and Chinese support the KMT more than younger ones do.

| Covariates | McFadden pseudo R² | Out-of-sample AUC (5-fold CV) |
| --- | ---: | ---: |
| (1) Socioeconomic and demographic | 0.040 | 0.621 |
| (2) + National identity | 0.189 | 0.755 |
| (3) + Independence stance | 0.256 | 0.814 |
| (4) + 2012 presidential vote | 0.744 | 0.974 |

![Out-of-fold ROC curves by covariate block](output/figures/roc_covariate_blocks.png)

Full tables: [descriptive statistics](output/tables/descriptives.md), [nested logits with marginal effects](output/tables/covariate_blocks.md), [robustness by wave](output/tables/robustness.md), [clustered errors, weights and AUC intervals](output/tables/design_checks.md), [model comparison](output/tables/model_comparison.md). LaTeX versions sit next to each.

## Reproducing the results

The survey files are not in this repository, because the archive does not allow members to pass them on. With the three files in `Data/` (see [Data](#data)), Python 3.14 and [uv](https://docs.astral.sh/uv/), run from the repository root:

```bash
uv sync                          # create the environment from uv.lock
uv run python run_all.py         # rebuild every table, figure and the codebook (about four minutes)
uv run python run_all.py --fast  # quicker check with fewer tuning iterations
uv run pytest                    # tests for the recoding rules and the sample
```

Each step can also be run on its own, for example `uv run python -m src.covariate_blocks`. All randomness (CV folds, train/test split, hyperparameter search) is seeded in `src/config.py`. GitHub Actions runs the linter and the tests that do not need the survey files. The checks on the survey files run where `Data/` is present.

## Repository layout

| Path | What it does |
| --- | --- |
| `src/recode.py` | Every coding decision, written as ordered (pattern, label) rules that map the Chinese answer labels of each wave to common English categories |
| `src/build_sample.py` | Step 1: loads the three waves, harmonizes them and writes the pooled analysis sample plus a sample construction log |
| `src/codebook.py` | Step 1: writes [`docs/codebook.md`](docs/codebook.md), every raw answer with its recoded category and counts by wave |
| `src/descriptives.py` | Step 2: characteristics of DPP and KMT partisans with difference-in-means tests |
| `src/covariate_blocks.py` | Step 3: four nested logits with average marginal effects, robust standard errors and cross-validated AUC; writes the main table and the ROC figure |
| `src/robustness.py` | Step 4: model (3) re-estimated for each wave, for the 2013 leaners, and for everyone together |
| `src/interactions.py` | Step 5: tests whether income, education, sex and age matter differently for Taiwanese identifiers |
| `src/ml_models.py` | Step 6: logit versus tuned tree ensembles on a held-out test set, with and without past vote, plus grouped permutation importance |
| `src/text_numbers.py` | Step 7: group shares and other figures quoted in the text of the paper |
| `src/design_checks.py` | Step 8: standard errors clustered by township, the survey's selection weight, and intervals for the AUC gains |
| `src/add_q95.py` | Optional: adds the 2013 support question (Q95) from the original survey file |
| `src/marginal_effects.py` | Average marginal effects that move all categories of a question together, with delta-method standard errors |
| `src/tables.py` | Shared LaTeX and Markdown table writers |
| `src/config.py` | Paths, seeds and constants |
| `run_all.py` | Runs every step in order |
| `tests/` | Unit tests for the recoding rules and the marginal effects, and checks on the constructed sample |
| `Data/` | Not in the repository: put `2012_cleaned.csv`, `2013_cleaned.csv` and `2014_cleaned.csv` here to run the code |
| `output/tables/` | Markdown and LaTeX tables: `descriptives`, `covariate_blocks` (main table), `robustness`, `interactions`, `model_comparison`, plus `age_identity.md`, `text_numbers.md` and `permutation_importance.csv` |
| `output/figures/` | `roc_covariate_blocks.png`, `permutation_importance_without_vote.png`, `permutation_importance_with_vote.png` |
| `output/logs/` | `sample_construction.md`: respondents kept at each step, by wave |
| `notebooks/` | The original exploratory notebook and a PDF of it, kept for the record |
| `index.html` | The [project page](https://faustourrutiareyes.github.io/taiwanese-identification-research/), a short summary of the results |

## Data

The data come from three questionnaires of the Taiwan Social Change Survey (TSCS), run by the Institute of Sociology, Academia Sinica, and distributed by the Survey Research Data Archive (SRDA). They are used because they all ask respondents whether they consider themselves Taiwanese, Chinese, or both.

- 2012, Gender: Chang, Ying-hwa (2016), C00223_2, https://doi.org/10.6141/TW-SRDA-C00223_2-1
- 2013, National Identity: Fu, Yang-chih (2016), C00224_2, https://doi.org/10.6141/TW-SRDA-C00224_2-1
- 2014, Citizenship: Fu, Yang-chih (2015), C00310_1, https://doi.org/10.6141/TW-SRDA-C00310_1-1

SRDA gives the files to its [members](https://srda.sinica.edu.tw/user/registration), who agree not to share them. The code reads CSV versions with the variables used here renamed, and the column names each step expects are in `src/build_sample.py` and `docs/codebook.md`. A classmate converted the original Stata files to CSV; everything else in this repository is my own work.

## Coding decisions worth knowing

The [codebook](docs/codebook.md) lists every raw answer and the category it was coded to. The decisions that matter most:

- **Outcome.** Respondents who support the DPP (民進黨) or its camp (泛綠) are coded 1 and those who support the KMT (國民黨) or its camp (泛藍) are coded 0. Everyone else (no party, small parties, refusals) is outside the estimation sample.
- **The 2013 party question is different.** The 2012 and 2014 columns hold the question on which party the respondent supports. The 2013 column holds only the follow-up, which party the respondent leans toward (Q96; its counts match the [published table](https://www2.ios.sinica.edu.tw/sc/cht/download-tscs13.pdf) exactly). The 749 respondents who had already named a party in Q95 skipped it, so on its own it leaves out the wave's firmest partisans. The results here use Q95, added from the original file (next point). People who named no side in Q95 and only lean toward one in Q96 appear in the robustness table and not in the main sample.
- **Adding Q95.** SRDA members can download the [original 2013 file](https://srda.sinica.edu.tw/search/metadata/detail/C00224_2) in Stata format. `uv run python -m src.add_q95 path/to/file.dta` checks it against the published counts and the skip pattern, and `run_all.py` then adds the 2013 supporters to the main sample. The archive does not allow members to pass its data on, so the added file stays out of git. Without this step the code still runs, but the main sample falls to the 1,400 supporters of 2012 and 2014 and the numbers differ from the ones shown here.
- **Independence stance.** The six-point independence/unification scale is collapsed to direction: independence (now or eventually), unification (now or eventually), and status quo (indefinitely, or "decide later", an option only 2014 offers).
- **2012 vote non-answers.** "Forgot whether I voted" and "refused to say whether I voted" contain the Chinese words for "did not vote", so they are matched first and coded as no answer.
- **2008 presidential vote is not used.** In 2014 the variable that holds the 2008 vote in other waves records whether the respondent took a referendum ballot instead, so it cannot be compared across waves. The 2012 vote is asked consistently and is used instead.
- **Religion is not used.** It was not asked in 2013 (99.8% missing).
- **Income.** Bracketed monthly income is converted to bracket midpoints in NT$10,000, with an indicator for refusals and "don't know" (21% of the main sample for household income).
- **Weights and clusters.** The main estimates are unweighted, with heteroskedasticity-robust standard errors. `output/tables/design_checks.md` repeats them with standard errors clustered by township and with the survey's selection weight (`wsel`).
- **Marginal effects.** The effect of a category compares everyone assigned to it with everyone assigned to the reference category, as Stata's `margins` does. The built-in `get_margeff(dummy=True)` in statsmodels switches one dummy at a time and leaves the question's other dummies on, which distorts the effects in either direction: the gap for not voting in 2012 came out too small, and the gap for identifying as Chinese too large.

## Interpretation and limitations

The models describe and predict; they do not identify causal effects. Past vote is best read as a summary of earlier partisanship (and is itself shaped by identity), so model (4) shows how much of identity's association with party runs through prior behavior rather than an independent effect of voting. The main sample covers 2012 to 2014 only, so it says nothing about later shifts such as the 2016 DPP victory.

## Differences from the original notebook

`src/` is a cleaned, scripted version of `notebooks/exploratory_analysis.ipynb`. Rebuilding it fixed several issues, so its numbers differ from the notebook's:

- The notebook's independence recode mapped "status quo, then independence" and "status quo, then unification" to "status quo"; they are now coded by direction.
- The notebook's gender variable became missing for 2012 because the category list used different labels; it is now coded for all waves.
- The notebook used the 2014 referendum-ballot question as if it were the 2008 vote, and included township dummies; both are dropped.
- The notebook coded "forgot whether I voted" as not voting; it is now coded as no answer.
- Model comparisons now use a stratified split, AUC alongside accuracy, and tuning on the training set only. The notebook reported 94.7% accuracy for XGBoost on a different sample, which included the 2013 leaners; that figure does not reproduce and should not be compared with the table here.
