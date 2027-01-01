"""Checks on the coding of the eight survey years, on made-up answers."""

import numpy as np
import pandas as pd
import pytest
import statsmodels.formula.api as smf
from scipy.stats import chi2

from src import trend, waves
from src.covariate_blocks import formula
from src.waves import WAVES, check_against_report, harmonize, partisans, read_columns


def answers(year: int, **changes) -> pd.DataFrame:
    """One respondent who supports the KMT, with any answer replaced."""
    row = dict.fromkeys(WAVES[year].columns, 1) | {"birth_year": 50, "zip": 100, "cohabiting": 2}
    row = {name: value for name, value in row.items() if name in WAVES[year].columns}
    return pd.DataFrame([row | changes]).astype(float)


def coded(year: int, column: str, **changes):
    return harmonize(answers(year, **changes), year)[column].iat[0]


@pytest.mark.parametrize("year", WAVES)
def test_codes_do_not_overlap(year):
    wave = WAVES[year]
    camps = waves.merge_codes(wave.party, wave.small_parties)
    for meaning in (camps, wave.identity, wave.independence, wave.education, wave.marital):
        codes = [code for members in meaning.values() for code in members]
        assert len(codes) == len(set(codes))


@pytest.mark.parametrize("year", WAVES)
def test_published_counts_cover_every_coded_answer(year):
    wave = WAVES[year]
    for question in ("party", "identity", "independence"):
        coded_answers = {c for members in getattr(wave, question).values() for c in members}
        assert coded_answers - {92} <= set(wave.published[question])


@pytest.mark.parametrize(
    ("year", "code", "expected"),
    [
        (2003, 2, "Independence"),
        (2003, 4, "Unification"),
        (2010, 1, "Unification"),
        (2010, 4, "Status quo"),
        (2012, 1, "Independence"),
        (2014, 1, "Unification"),
        (2014, 4, "Independence"),
        (2014, 5, "Status quo"),
        (2020, 2, "Independence"),
        (2023, 3, "Unification"),
        (2023, -8, "No answer"),
    ],
)
def test_independence_codes_change_direction_between_years(year, code, expected):
    assert coded(year, "independence", independence=code) == expected


@pytest.mark.parametrize(
    ("year", "code", "party", "camp"),
    [
        (2003, 8, "KMT", "KMT"),
        (2003, 3, "Other or none", "KMT"),
        (2010, 2, "DPP", "DPP"),
        (2012, 3, "Other or none", "KMT"),
        (2012, 5, "Other or none", "DPP"),
        (2020, 7, "Other or none", "Other or none"),
        (2023, 12, "DPP", "DPP"),
        (2023, 9, "Other or none", "Other or none"),
    ],
)
def test_party_and_camp(year, code, party, camp):
    assert coded(year, "party", party=code) == party
    assert coded(year, "camp", party=code) == camp


def test_leaners_count_only_without_a_party():
    assert coded(2013, "party_or_lean", party=11, lean=2) == "DPP"
    assert coded(2013, "party_or_lean", party=1, lean=96) == "KMT"
    assert coded(2013, "party_or_lean", party=3, lean=1) == "Other or none"


def test_marital_status():
    assert coded(2003, "marital_status", marital=5) == "Never married"
    assert coded(2003, "marital_status", marital=5, cohabiting=1) == "Married or cohabiting"
    assert coded(2010, "marital_status", married=1, marital=99) == "Never married"
    assert coded(2010, "marital_status", married=2, marital=5).startswith("Divorced")
    assert coded(2010, "marital_status", married=2, marital=4) == "Married or cohabiting"
    assert coded(2023, "marital_status", marital=4).startswith("Divorced")


def test_income_and_age():
    assert coded(2023, "income_personal", income_personal=4) == 2.5
    assert coded(2023, "income_household", income_household=26) == 125.0
    assert coded(2023, "income_household_missing", income_household=-8) == 1
    assert coded(2015, "income_personal_missing", income_personal=24) == 0
    assert coded(2010, "income_personal_missing", income_personal=24) == 1
    assert coded(2023, "age", birth_year=50) == 62
    assert np.isnan(coded(2023, "age", birth_year=-7))
    assert np.isnan(coded(2012, "age", birth_year=0))
    assert np.isnan(coded(2010, "age", birth_year=97))


def test_report_check_stops_on_a_wrong_column():
    published = WAVES[2012].published
    size = max(sum(counts.values()) for counts in published.values())
    raw = pd.DataFrame(
        {
            question: np.r_[
                np.repeat(list(counts), list(counts.values())),
                np.full(size - sum(counts.values()), 98),
            ]
            for question, counts in published.items()
        }
    )
    check_against_report(raw, 2012)
    raw["party"] = raw["identity"]
    with pytest.raises(ValueError, match="2012, party"):
        check_against_report(raw, 2012)


def test_read_columns_returns_codes_under_our_names(tmp_path):
    frame = pd.DataFrame({"h4": pd.Categorical(["a", "b"]), "a1": [1, 2], "other": [5, 6]})
    frame.to_stata(tmp_path / "x.dta", write_index=False)
    out = read_columns(tmp_path / "x.dta", {"party": "h4", "sex": "a1"})
    assert list(out.columns) == ["party", "sex"]
    assert out["sex"].tolist() == [1, 2]


@pytest.mark.parametrize("year", WAVES)
def test_files_with_one_byte_columns_can_be_coded(tmp_path, year):
    wave = WAVES[year]
    frame = answers(year).rename(columns=wave.columns).astype("int8")
    frame.to_stata(tmp_path / "x.dta", write_index=False)
    sample = harmonize(read_columns(tmp_path / "x.dta", wave.columns), year)
    assert sample["age"].tolist() == [year - 1961]


def made_up_year(year: int, pull: float, seed: int, n: int = 1500) -> pd.DataFrame:
    """Answers where Taiwanese identity moves party support by `pull` logits."""
    rng = np.random.default_rng(seed)
    wave = WAVES[year]
    raw = pd.DataFrame({name: rng.integers(1, 4, n) for name in wave.columns})
    raw["id"], raw["zip"] = np.arange(n), rng.integers(100, 150, n)
    raw["birth_year"], raw["weight"] = rng.integers(20, 80, n), 1.0
    for question in ("education", "independence"):
        codes = [code for members in getattr(wave, question).values() for code in members]
        raw[question] = rng.choice(codes, n)
    raw["income_household"] = rng.integers(1, 23, n)
    dpp = rng.random(n) < 1 / (1 + np.exp(-pull * ((raw["identity"] == 1) - 0.33)))
    raw["party"] = np.where(rng.random(n) < 0.6, np.where(dpp, 2, 1), 99)
    return harmonize(raw.astype(float), year)


def test_trend_finds_a_stronger_identity_effect(monkeypatch):
    monkeypatch.setattr(trend, "N_REPEATS", 2)
    monkeypatch.setattr(trend, "N_BOOTSTRAP", 50)
    weak = partisans(made_up_year(2013, 0.5, 1))
    strong = partisans(made_up_year(2023, 3.0, 2))
    gains = [trend.auc_with_draws(data)[0]["identity_gain"] for data in (weak, strong)]
    assert gains[1] > gains[0] + 0.1
    effects = [trend.clustered_effects(data)[0]["taiwanese_2"] for data in (weak, strong)]
    assert effects[1][0] - effects[0][0] > 0.2
    assert all(se > 0 for _, se in effects)


def test_log_odds_recover_the_pull_of_identity():
    """The fake data moves support by 2 logits, whatever the other answers are."""
    effects, _ = trend.clustered_effects(partisans(made_up_year(2013, 2.0, 5, n=6000)))
    for name in trend.LOG_ODDS:
        effect, se = effects[name]
        assert abs(effect - 2.0) < 3 * se < 0.6


def test_auc_matches_scikit_learn():
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(0)
    y, score = rng.integers(0, 2, 200), rng.integers(0, 20, 200) / 20
    assert trend.auc(y, score) == pytest.approx(roc_auc_score(y, score))


def test_likelihood_ratio_matches_statsmodels():
    data = partisans(made_up_year(2013, 1.0, 3))
    fewer, more = (trend.varying(trend.MODELS[name], data) for name in ("ses", "identity"))
    data["constant"] = 0  # a flag that never varies must not count as a degree of freedom
    fits = [
        smf.logit(formula(terms), data=data).fit(disp=False, maxiter=200) for terms in (fewer, more)
    ]
    statistic, df = trend.likelihood_ratio(data, fewer, [*more, "constant"])
    assert statistic == pytest.approx(2 * (fits[1].llf - fits[0].llf), abs=0.01)
    assert df == data["identity"].nunique() - 1


def test_class_tests_find_an_income_effect_only_among_taiwanese():
    data = partisans(made_up_year(2023, 0.0, 4, n=3000))
    assert chi2.sf(*trend.class_tests(data)["interacted"]) > 0.01
    rich = (data["identity"] == "Taiwanese") & (data["income_household"] > 10)
    data.loc[rich, "dpp"] = 1
    tests = trend.class_tests(data)
    assert chi2.sf(*tests["interacted"]) < 1e-6
    assert chi2.sf(*tests["added"]) < 1e-6


def test_full_run_writes_every_table(monkeypatch, tmp_path):
    monkeypatch.setattr(trend, "N_REPEATS", 1)
    monkeypatch.setattr(trend, "N_BOOTSTRAP", 20)
    monkeypatch.setattr(trend, "TABLE_DIR", tmp_path)
    monkeypatch.setattr(trend, "FIGURE_DIR", tmp_path)
    fake = {year: made_up_year(year, 1.5, year, n=700) for year in WAVES}
    monkeypatch.setattr(trend, "load_all", lambda: fake)
    trend.main()
    text = (tmp_path / "trend.md").read_text(encoding="utf-8")
    assert "2003 to 2023" in text and "Not asked" in text and "nan" not in text
    assert (tmp_path / "trend.png").stat().st_size > 10_000


def test_differences_from_extracts_counts_each_column(monkeypatch):
    sample = harmonize(pd.concat([answers(2014, id=1), answers(2014, id=2, identity=2)]), 2014)
    extract = pd.DataFrame(
        {
            "id": ["1", "2"],
            "wave": 2014,
            "zip": ["100", "100"],
            "wsel": ["1", "1"],
            "birth_year": ["50", "50"],
            "gender": ["男性", "女性"],
            "political_party": ["國民黨(跳答h7)", "國民黨(跳答h7)"],
            "taiwanese_or_chinese": ["台灣人", "中國人"],
            "taiwan_indep": ["儘快統一", "儘快統一"],
            "pre_ele_101": ["拒答", "拒答"],
            "pre_ele_97": ["拒答", "拒答"],
            "edu": ["無/不識字", "無/不識字"],
            "marriage": ["單身且從沒結過婚", "單身且從沒結過婚"],
            "month_income": ["無收入", "無收入"],
            "mothe_house_income": ["無收入", "無收入"],
        }
    )
    monkeypatch.setattr("src.build_sample.load_wave", lambda year: extract)
    counts = waves.differences_from_extracts(2014, sample.reset_index(drop=True))
    assert {name for name, n in counts.items() if n} == {"female"}
    assert counts["female"] == 1


def test_yearly_trend_recovers_a_known_slope():
    years = list(WAVES)
    same = np.array([WAVES[year].supporter_question for year in years])
    estimates = 0.4 + 0.1 * (np.array(years) - 2013) / 10 + 0.05 * same
    slope, se, p_value = trend.yearly_trend(years, estimates, np.full(len(years), 0.01), same)
    assert slope == pytest.approx(0.1)
    assert 0 < se < 0.02 and p_value < 0.01
    flat = trend.yearly_trend(years, estimates, np.full(len(years), 1.0), same)
    assert flat[2] > 0.5
