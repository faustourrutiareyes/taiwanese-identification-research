"""Eight survey years, 2003 to 2023, read from SRDA's original files.

run_all.py analyzes 2012 to 2014. This module prepares the longer comparison in
trend.py. Each year has its own variable names and answer codes, so each gets
one entry in WAVES that says which code means what. Before a year is used, its
answers on party, identity and independence are counted and compared with the
frequency tables in the published survey reports. A wrong column or a shifted
code stops the program.

The files come from https://srda.sinica.edu.tw (direct download for members).
Unpack each one in Data/srda/, which git ignores. Members may not pass the
files on.

Four questions differ between years:

* Party. 2003, 2013, 2014 and 2023 ask "which party are you a supporter of?"
  and accept a camp (pan-blue, pan-green). 2010, 2012, 2015 and 2020 ask which
  party the respondent supports more, and offer parties only.
* Identity. 2010, 2015 and 2020 ask which label fits the respondent best. The
  other years ask whether the respondent is Taiwanese, Chinese or both.
* Personal income. 2010 and 2015 ask about income from work. The other years
  ask about all income, and 2003 does not say.
* Independence. 2010, 2015 and 2020 offer independence, unification, the status
  quo or "it depends". The other years also offer "status quo now, independence
  later" and the same for unification, which are counted with the side they
  move toward.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import DATA_DIR, ROC_OFFSET

SRDA_DIR = DATA_DIR / "srda"
ADULT_AGE = 18

Codes = Mapping[str, tuple[int, ...]]

# Monthly income brackets, as midpoints in NT$10,000. Code 1 is no income, 2 is
# below 10,000, and 3 to 21 rise in steps of 10,000. The open top bracket counts
# as 1.25 times its floor, as in recode.income_midpoint.
_SHARED_BRACKETS = {1: 0.0, 2: 0.5, **{code: code - 1.5 for code in range(3, 22)}, 22: 25.0}
PERSONAL_BRACKETS = {**_SHARED_BRACKETS, 23: 37.5}
HOUSEHOLD_BRACKETS = {**_SHARED_BRACKETS, 23: 35.0, 24: 45.0, 25: 75.0, 26: 125.0}

# 2010 to 2023 share the codes for education. 2003 has its own.
EDUCATION: Codes = {
    "Primary or less": (1, 2, 3),
    "Junior high": (4, 5),
    "Senior high": (6, 7, 8),
    "Junior college": (9, 10, 11, 12, 13, 14, 15),
    "University": (16, 17, 18, 19),
    "Graduate": (20, 21),
}
EDUCATION_2003: Codes = {
    "Primary or less": (0, 1, 2, 3),
    "Junior high": (4,),
    "Senior high": (5,),
    "Junior college": (6, 7, 8, 9, 10),
    "University": (11, 12),
    "Graduate": (13, 14),
}

NEVER, MARRIED, FORMERLY = (
    "Never married",
    "Married or cohabiting",
    "Divorced, separated or widowed",
)

IDENTITY_ONE_BOTH: Codes = {"Taiwanese": (1,), "Chinese": (2,), "Both": (3,)}
IDENTITY_TWO_BOTH: Codes = {"Taiwanese": (1,), "Chinese": (2,), "Both": (3, 4)}

# "Status quo" includes those who would decide later or say that it depends.
FROM_INDEPENDENCE: Codes = {"Independence": (1, 2), "Status quo": (3,), "Unification": (4, 5)}
FROM_UNIFICATION: Codes = {"Independence": (2, 4), "Status quo": (5, 6), "Unification": (1, 3)}
THREE_WAY: Codes = {"Independence": (2,), "Status quo": (3, 4), "Unification": (1,)}


@dataclass(frozen=True)
class Wave:
    """Where one survey year keeps each answer, and what the codes mean."""

    dataset: str  # SRDA's code for the survey
    file: str
    columns: Mapping[str, str]  # our name -> variable in the file
    party: Codes
    small_parties: Codes  # other parties of each camp, for the camp comparison
    identity: Codes
    independence: Codes
    marital: Codes
    published: Mapping[str, Mapping[int, int]]  # question -> code -> people in the report
    education: Codes = field(default_factory=lambda: EDUCATION)
    supporter_question: bool = False  # "which party are you a supporter of?"
    detailed_independence: bool = False  # offers "status quo now, ... later"
    no_job_code: int | None = None  # personal income: has no job, counted as no income
    birth_years: tuple[int, int] = (-15, 95)  # ROC calendar; negative is before 1912


_CAMPS_8_9: Codes = {"KMT": (1, 8), "DPP": (2, 9)}
_PARTIES_ONLY: Codes = {"KMT": (1,), "DPP": (2,)}

WAVES: dict[int, Wave] = {
    2003: Wave(
        dataset="C00111_2",
        file="tscs2003q2.dta",
        columns={
            "id": "id",
            "sex": "v1",
            "birth_year": "v2y",
            "party": "v73b",
            "lean": "v73c",
            "identity": "v40a",
            "independence": "v40e",
            "education": "v12a",
            "marital": "v6a",
            "cohabiting": "v6b",
            "income_personal": "v79",
            "income_household": "v80",
            "zip": "zip",
            "weight": "weight",
        },
        party=_CAMPS_8_9,
        small_parties={"KMT": (3, 5), "DPP": (4, 6)},
        identity=IDENTITY_ONE_BOTH,
        independence={**FROM_INDEPENDENCE, "Status quo": (3, 92)},
        education=EDUCATION_2003,
        marital={NEVER: (5,), MARRIED: (1,), FORMERLY: (2, 3, 4)},
        published={
            "party": {1: 293, 2: 336, 3: 118, 4: 11, 5: 8, 7: 13, 8: 120, 9: 53, 11: 1002},
            "identity": {1: 1207, 2: 182, 3: 604, 4: 12},
            "independence": {1: 164, 2: 606, 3: 662, 4: 437, 5: 43},
        },
        supporter_question=True,
        detailed_independence=True,
    ),
    2010: Wave(
        dataset="C00221_1",
        file="tscs2010q1.dta",
        columns={
            "id": "id",
            "sex": "v1",
            "birth_year": "v2y_r",
            "party": "v93",
            "lean": "v94",
            "identity": "v89",
            "independence": "v90",
            "education": "v7a",
            "married": "v6a",
            "marital": "v6b",
            "cohabiting": "v95_50",
            "income_personal": "v106",
            "income_household": "v108",
            "zip": "zip",
            "weight": "wsel",
        },
        party=_PARTIES_ONLY,
        small_parties={"KMT": (3, 5), "DPP": (4,)},
        identity=IDENTITY_TWO_BOTH,
        independence=THREE_WAY,
        marital={NEVER: (), MARRIED: (1, 4, 6), FORMERLY: (2, 3, 5)},
        published={
            "party": {1: 601, 2: 408, 3: 14, 4: 9, 5: 7, 6: 213, 7: 539},
            "identity": {1: 1276, 2: 54, 3: 407, 4: 104},
            "independence": {1: 121, 2: 368, 3: 1245, 4: 75},
        },
    ),
    2012: Wave(
        dataset="C00223_2",
        file="tscs2012q2.dta",
        columns={
            "id": "id",
            "sex": "a1",
            "birth_year": "a2y",
            "party": "f11",
            "identity": "f12",
            "independence": "f13",
            "education": "b1",
            "marital": "a10",
            "income_personal": "k3",
            "income_household": "k5",
            "zip": "zip",
            "weight": "wsel",
        },
        party=_PARTIES_ONLY,
        small_parties={"KMT": (3, 4), "DPP": (5,)},
        identity=IDENTITY_ONE_BOTH,
        independence=FROM_INDEPENDENCE,
        marital={NEVER: (1,), MARRIED: (2, 3), FORMERLY: (4, 5, 6)},
        published={
            "party": {1: 462, 2: 317, 3: 4, 4: 10, 5: 9, 6: 12, 7: 1115},
            "identity": {1: 1265, 2: 92, 3: 642, 4: 25},
            "independence": {1: 127, 2: 460, 3: 942, 4: 303, 5: 49},
        },
        detailed_independence=True,
        birth_years=(1, 95),  # 0 means that the respondent knew only the lunar date
    ),
    2013: Wave(
        dataset="C00224_2",
        file="tscs2013q2.dta",
        columns={
            "id": "id",
            "sex": "v1",
            "birth_year": "v2y",
            "party": "v95",
            "lean": "v96",
            "identity": "v57",
            "independence": "v61",
            "education": "v21",
            "marital": "v25",
            "income_personal": "v110",
            "income_household": "v111",
            "zip": "zip",
            "weight": "wsel",
        },
        party=_CAMPS_8_9,
        small_parties={"KMT": (3, 5), "DPP": (4, 6)},
        identity=IDENTITY_ONE_BOTH,
        independence=FROM_INDEPENDENCE,
        marital={NEVER: (1,), MARRIED: (2, 3, 4), FORMERLY: (5, 6, 7)},
        published={
            "party": {1: 361, 2: 361, 3: 12, 4: 3, 5: 4, 7: 8, 8: 77, 9: 53, 11: 1023},
            "identity": {1: 1439, 2: 22, 3: 472, 4: 14},
            "independence": {1: 178, 2: 562, 3: 763, 4: 345, 5: 37},
        },
        supporter_question=True,
        detailed_independence=True,
    ),
    2014: Wave(
        dataset="C00310_1",
        file="tscs2014q1.dta",
        columns={
            "id": "id",
            "sex": "a1",
            "birth_year": "a2y",
            "party": "h5",
            "lean": "h6",
            "identity": "h3",
            "independence": "h4",
            "education": "b1",
            "marital": "b3",
            "income_personal": "j16",
            "income_household": "j17",
            "zip": "zip",
            "weight": "wsel",
        },
        party=_CAMPS_8_9,
        small_parties={"KMT": (3, 4), "DPP": (5,)},
        identity=IDENTITY_TWO_BOTH,
        independence=FROM_UNIFICATION,
        marital={NEVER: (1,), MARRIED: (2, 3, 4), FORMERLY: (5, 6, 7)},
        published={
            "party": {1: 249, 2: 203, 3: 3, 4: 12, 5: 2, 6: 41, 7: 6, 8: 90, 9: 82, 11: 1165},
            "identity": {1: 1283, 2: 30, 3: 455, 4: 72},
            "independence": {1: 31, 2: 145, 3: 181, 4: 269, 5: 587, 6: 556},
        },
        supporter_question=True,
        detailed_independence=True,
    ),
    2015: Wave(
        dataset="C00315_1",
        file="tscs2015q1.dta",
        columns={
            "id": "id",
            "sex": "v1",
            "birth_year": "v2y",
            "party": "v88",
            "lean": "v89",
            "identity": "v84",
            "independence": "v85",
            "education": "v6a",
            "marital": "v7",
            "income_personal": "v106r",
            "income_household": "v108",
            "zip": "zip",
            "weight": "wsel",
        },
        party=_PARTIES_ONLY,
        small_parties={"KMT": (3, 5), "DPP": (4,)},
        identity=IDENTITY_TWO_BOTH,
        independence=THREE_WAY,
        marital={NEVER: (1,), MARRIED: (2, 3, 4, 5), FORMERLY: (6, 7, 8)},
        published={
            "party": {1: 450, 2: 521, 3: 42, 4: 17, 5: 5, 6: 173, 7: 746},
            "identity": {1: 1488, 2: 33, 3: 366, 4: 86},
            "independence": {1: 138, 2: 396, 3: 1313, 4: 96},
        },
        no_job_code=24,
    ),
    2020: Wave(
        dataset="C00369_1",
        file="tscs2020q1.dta",
        columns={
            "id": "id",
            "sex": "v1",
            "birth_year": "v2y",
            "party": "v89",
            "lean": "v90",
            "identity": "v85",
            "independence": "v86",
            "education": "v7a",
            "marital": "v8",
            "income_personal": "v109",
            "income_household": "v112",
            "zip": "zip",
            "weight": "wsel",
        },
        party=_PARTIES_ONLY,
        small_parties={"KMT": (3, 5), "DPP": (4, 6, 9)},
        identity=IDENTITY_TWO_BOTH,
        independence=THREE_WAY,
        marital={NEVER: (1,), MARRIED: (2, 3, 4, 5), FORMERLY: (6, 7, 8)},
        published={
            "party": {1: 290, 2: 457, 3: 18, 4: 1, 5: 4, 6: 51, 7: 74, 8: 9, 9: 31, 10: 117},
            "identity": {1: 1376, 2: 35, 3: 285, 4: 81},
            "independence": {1: 76, 2: 447, 3: 1131, 4: 130},
        },
    ),
    2023: Wave(
        dataset="C00401_1",
        file="tscs2023q1.dta",
        columns={
            "id": "id",
            "sex": "a1",
            "birth_year": "a2y",
            "party": "h4",
            "lean": "h5",
            "identity": "h2",
            "independence": "h3",
            "education": "b1",
            "marital": "b3",
            "income_personal": "j16",
            "income_household": "j17",
            "zip": "zip",
            "weight": "wsel",
        },
        party={"KMT": (1, 11), "DPP": (2, 12)},
        small_parties={"KMT": (3, 4), "DPP": (5, 7, 8)},
        identity=IDENTITY_TWO_BOTH,
        independence=FROM_UNIFICATION,
        marital={NEVER: (1,), MARRIED: (2, 3), FORMERLY: (4, 5, 6)},
        published={
            "party": {1: 209, 2: 297, 3: 2, 4: 3, 5: 2, 6: 110, 7: 10, 8: 3, 11: 71, 12: 87},
            "identity": {1: 1025, 2: 14, 3: 432, 4: 70},
            "independence": {1: 32, 2: 103, 3: 141, 4: 394, 5: 461, 6: 418},
        },
        supporter_question=True,
        detailed_independence=True,
        birth_years=(1, 95),  # negative codes mean no answer in this file
    ),
}


def read_wave(year: int) -> pd.DataFrame:
    """The variables we use from one original file, under our names, as answer codes."""
    wave = WAVES[year]
    paths = sorted((SRDA_DIR / wave.dataset).rglob(wave.file))
    if len(paths) != 1:
        raise FileNotFoundError(
            f"Expected one {wave.file} under {SRDA_DIR / wave.dataset}, found {len(paths)}. "
            f"Download it from https://srda.sinica.edu.tw/search/metadata/detail/{wave.dataset}"
        )
    return read_columns(paths[0], wave.columns)


def read_columns(path: Path, columns: Mapping[str, str]) -> pd.DataFrame:
    raw = pd.read_stata(path, columns=list(columns.values()), convert_categoricals=False)
    raw = raw.rename(columns={theirs: ours for ours, theirs in columns.items()})
    # Stata stores small numbers in one byte, too few for a birth year plus 1911.
    return raw.apply(pd.to_numeric, errors="coerce").astype(float)


def check_against_report(raw: pd.DataFrame, year: int) -> None:
    """Stop unless party, identity and independence have the published frequencies."""
    for question, published in WAVES[year].published.items():
        counts = raw[question].value_counts()
        wrong = {
            code: (int(counts.get(code, 0)), expected)
            for code, expected in published.items()
            if counts.get(code, 0) != expected
        }
        if wrong:
            raise ValueError(
                f"{year}, {question}: these codes differ from the published report, as "
                f"code: (file, report): {wrong}"
            )


def label(codes: pd.Series, meaning: Codes, default: str) -> pd.Series:
    """Name each answer code; codes without a meaning get `default`."""
    names = {code: name for name, members in meaning.items() for code in members}
    return codes.map(names).fillna(default).astype(str)


def merge_codes(*parts: Codes) -> Codes:
    sides = {side for part in parts for side in part}
    return {side: tuple(c for part in parts for c in part.get(side, ())) for side in sides}


def marital_status(raw: pd.DataFrame, wave: Wave) -> pd.Series:
    status = label(raw["marital"], wave.marital, "Other")
    if "married" in raw:  # 2010 asks first whether the respondent ever married
        status = status.mask(raw["married"] == 1, NEVER)
        status = status.mask((raw["married"] == 2) & (status == "Other"), MARRIED)
    if "cohabiting" in raw:  # other years list cohabiting as an answer
        status = status.mask(raw["cohabiting"] == 1, MARRIED)
    return status


def harmonize(raw: pd.DataFrame, year: int) -> pd.DataFrame:
    """Map one year's answer codes to the coding shared by every year."""
    wave = WAVES[year]
    out = pd.DataFrame(
        {
            "respondent_id": raw["id"],
            "wave": year,
            "township": [f"{year}-{z:.0f}" for z in raw["zip"]],
            "weight": raw["weight"],
        }
    )
    birth = raw["birth_year"].where(raw["birth_year"].between(*wave.birth_years))
    out["age"] = year - (birth + ROC_OFFSET)
    out["female"] = (raw["sex"] == 2).astype(int)
    out["party"] = label(raw["party"], wave.party, "Other or none")
    out["camp"] = label(raw["party"], merge_codes(wave.party, wave.small_parties), "Other or none")
    # The lean follow-up gives the two sides the same codes as the support question.
    lean = label(raw["lean"], wave.party, "Other or none") if "lean" in raw else "Other or none"
    out["party_or_lean"] = out["party"].where(out["camp"] != "Other or none", lean)
    out["identity"] = label(raw["identity"], wave.identity, "Other or no answer")
    out["independence"] = label(raw["independence"], wave.independence, "No answer")
    out["education"] = label(raw["education"], wave.education, "Other")
    out["marital_status"] = marital_status(raw, wave)
    for column, brackets in (
        ("income_personal", PERSONAL_BRACKETS),
        ("income_household", HOUSEHOLD_BRACKETS),
    ):
        midpoint = raw[column].map(brackets)
        if column == "income_personal" and wave.no_job_code is not None:
            midpoint = midpoint.mask(raw[column] == wave.no_job_code, 0.0)
        out[column] = midpoint.fillna(0.0)
        out[f"{column}_missing"] = midpoint.isna().astype(int)
    out["age_decades"] = out["age"] / 10
    return out


def usable(sample: pd.DataFrame) -> pd.Series:
    """Adults with a known birth year, education and marital status."""
    return (
        (sample["age"] >= ADULT_AGE)
        & (sample["education"] != "Other")
        & (sample["marital_status"] != "Other")
    )


def partisans(sample: pd.DataFrame, side: str = "party") -> pd.DataFrame:
    """Usable respondents on one of the two sides, with dpp = 1 for the DPP side."""
    chosen = sample[usable(sample) & sample[side].isin(["DPP", "KMT"])].copy()
    chosen["dpp"] = (chosen[side] == "DPP").astype(int)
    return chosen.reset_index(drop=True)


def load_all() -> dict[int, pd.DataFrame]:
    """Every year, checked against its published report and harmonized."""
    years = {}
    for year in WAVES:
        raw = read_wave(year)
        check_against_report(raw, year)
        years[year] = harmonize(raw, year)
    return years


def differences_from_extracts(year: int, sample: pd.DataFrame) -> dict[str, int]:
    """How many respondents the original file and the 2012 to 2014 extract code differently."""
    from src import build_sample

    extract = build_sample.harmonize(build_sample.load_wave(year))
    extract["respondent_id"] = pd.to_numeric(extract["respondent_id"])
    for column in ("income_personal", "income_household"):
        extract[f"{column}_missing"] = extract[column].isna().astype(int)
        extract[column] = extract[column].fillna(0.0)
    extract["party"] = extract["party"].where(extract["leaner"] == 0, "Other or none")
    extract["party"] = extract["party"].where(
        extract["party"].isin(["DPP", "KMT"]), "Other or none"
    )
    both = sample.merge(extract, on="respondent_id", suffixes=("", "_extract"))
    counts = {"respondents in only one file": len(sample) + len(extract) - 2 * len(both)}
    for column in (name for name in sample.columns if f"{name}_extract" in both):
        ours, theirs = both[column], both[f"{column}_extract"]
        same = (
            np.isclose(ours, theirs, equal_nan=True)
            if pd.api.types.is_numeric_dtype(ours)
            else ours == theirs
        )
        counts[column] = int((~same).sum())
    return counts


def main() -> None:
    """Check every file and print counts only, never answers."""
    for year, sample in load_all().items():
        sides = sample[sample["party"].isin(["DPP", "KMT"])]
        print(f"{year}: matches the published report. {len(sample):,} respondents,", end=" ")
        print(f"{len(sides):,} supporters, {len(partisans(sample)):,} in the sample.")
        print(
            f"  supporters without age {sides['age'].isna().sum()}, under {ADULT_AGE} "
            f"{(sides['age'] < ADULT_AGE).sum()}, over 100 {(sides['age'] > 100).sum()}, "
            f"education {(sides['education'] == 'Other').sum()}, "
            f"marital status {(sides['marital_status'] == 'Other').sum()}; "
            f"income missing: personal {sides['income_personal_missing'].mean():.1%}, "
            f"household {sides['income_household_missing'].mean():.1%}"
        )
        if (DATA_DIR / f"{year}_cleaned.csv").exists():
            differing = {k: n for k, n in differences_from_extracts(year, sample).items() if n}
            print(f"  coded differently in the {year} extract: {differing or 'nothing'}")


if __name__ == "__main__":
    main()
