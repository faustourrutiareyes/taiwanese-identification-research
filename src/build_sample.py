"""Step 1: build the pooled 2012 to 2014 analysis sample.

Reads the three Taiwan Social Change Survey extracts in Data/, harmonizes the
answer labels with the rules in recode.py, and writes one tidy file with
English category names to output/data/analysis_sample.csv. A log of how many
respondents each step keeps is written to output/logs/sample_construction.md.

Run from the repository root:  python -m src.build_sample
"""

from __future__ import annotations

import pandas as pd

from src import recode
from src.config import (
    DATA_DIR,
    LEAN_QUESTION_WAVE,
    LOG_DIR,
    Q95_PATH,
    ROC_OFFSET,
    SAMPLE_PATH,
    WAVES,
    ensure_output_dirs,
)


def load_wave(year: int) -> pd.DataFrame:
    path = DATA_DIR / f"{year}_cleaned.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} is missing. The survey files are not in the repository, because the archive "
            "does not allow members to pass them on. See the Data section of README.md."
        )
    frame = pd.read_csv(path, dtype=str)
    frame["wave"] = year
    return frame


def party_and_leaner(raw: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Party from the support question, and a flag for party known only from the lean follow-up.

    The 2012 and 2014 extracts hold the support question. The 2013 extract holds
    only the follow-up (Q96), so without the Q95 file every 2013 partisan is a
    leaner. With it, Q95 comes first and Q96 fills in those who named no side.
    """
    party = recode.apply_rules(raw["political_party"], recode.PARTY_RULES, "Other or none")
    if raw["wave"].iat[0] != LEAN_QUESTION_WAVE:
        return party, pd.Series(0, index=raw.index)

    leaner = party.isin(["DPP", "KMT"])
    if Q95_PATH.exists():
        answers = pd.read_csv(Q95_PATH, dtype=str).set_index("id")["q95"]
        support = recode.apply_rules(raw["id"].map(answers), recode.PARTY_RULES, "Other or none")
        named_side = support.isin(["DPP", "KMT"])
        party = support.where(named_side | ~leaner, party)
        leaner &= ~named_side
    return party, leaner.astype(int)


def harmonize(raw: pd.DataFrame) -> pd.DataFrame:
    """Map one wave's raw answers to the common English coding."""
    out = pd.DataFrame(index=raw.index)
    out["respondent_id"] = raw["id"]
    out["wave"] = raw["wave"]
    # Township and selection weight, for design_checks.py. Townships are the first stage of the
    # survey's sampling. The psu column restarts in every stratum, so the postal code names them.
    if "zip" in raw:
        out["township"] = raw["wave"].astype(str) + "-" + raw["zip"].fillna("unknown")
    else:
        out["township"] = None
    out["weight"] = pd.to_numeric(raw["wsel"], errors="coerce") if "wsel" in raw else float("nan")

    # Birth year is recorded in the ROC calendar (e.g. 75 = 1986).
    birth_year_roc = pd.to_numeric(raw["birth_year"], errors="coerce")
    out["age"] = raw["wave"] - (birth_year_roc + ROC_OFFSET)
    out["female"] = raw["gender"].str.startswith("女").astype(int)

    out["party"], out["leaner"] = party_and_leaner(raw)
    out["identity"] = recode.apply_rules(
        raw["taiwanese_or_chinese"], recode.IDENTITY_RULES, "Other or no answer"
    )
    out["independence"] = recode.apply_rules(
        raw["taiwan_indep"], recode.INDEPENDENCE_RULES, "No answer"
    )
    out["vote_2012"] = recode.apply_rules(raw["pre_ele_101"], recode.VOTE_2012_RULES, "No answer")
    out["vote_2008"] = recode.apply_rules(raw["pre_ele_97"], recode.VOTE_2008_RULES, "No answer")
    if raw["wave"].iat[0] == 2014:
        # 2014's pre_ele_97 asks about a referendum ballot, not the 2008 vote.
        out["vote_2008"] = "Not asked"

    out["education"] = recode.apply_rules(raw["edu"], recode.EDUCATION_RULES, "Other")
    out["marital_status"] = recode.apply_rules(raw["marriage"], recode.MARRIAGE_RULES, "Other")
    out["income_personal"] = raw["month_income"].map(recode.income_midpoint)
    out["income_household"] = raw["mothe_house_income"].map(recode.income_midpoint)
    return out


def estimation_mask(sample: pd.DataFrame) -> pd.Series:
    """Partisans whose education and marital status fall in a named category."""
    return (
        (sample["partisan"] == 1)
        & (sample["education"] != "Other")
        & (sample["marital_status"] != "Other")
    )


def load_partisans(include_leaners: bool = False) -> pd.DataFrame:
    """The estimation sample, read from the file this step writes.

    The main sample holds respondents who named a party or camp in the support
    question. Leaners, asked a different question, enter only the robustness checks.
    """
    if not SAMPLE_PATH.exists():
        main()
    sample = pd.read_csv(SAMPLE_PATH)
    keep = estimation_mask(sample)
    if not include_leaners:
        keep &= sample["leaner"] == 0
    partisans = sample[keep].copy()
    partisans["age_decades"] = partisans["age"] / 10
    for column in ("income_personal", "income_household"):
        partisans[column] = partisans[column].fillna(0.0)  # flagged by *_missing
    return partisans.reset_index(drop=True)


def build_sample() -> tuple[pd.DataFrame, list[tuple[str, int]]]:
    """Return the pooled sample and a log of (step, respondents kept)."""
    pooled = pd.concat([harmonize(load_wave(year)) for year in WAVES], ignore_index=True)
    log = [("All respondents, 2012 to 2014 waves", len(pooled))]

    pooled = pooled[pooled["age"].notna()].copy()
    log.append(("With a valid birth year", len(pooled)))

    pooled["age"] = pooled["age"].astype(int)
    pooled["dpp"] = (pooled["party"] == "DPP").astype(int)
    pooled["partisan"] = pooled["party"].isin(["DPP", "KMT"]).astype(int)
    supporter = (pooled["partisan"] == 1) & (pooled["leaner"] == 0)
    log.append(("Support the DPP or KMT, or lean toward one (2013)", int(pooled["partisan"].sum())))
    log.append(("Named a side in the support question", int(supporter.sum())))
    log.append(
        (
            "With classified education and marital status (main sample)",
            int((estimation_mask(pooled) & supporter).sum()),
        )
    )

    # Income is often refused; keep those respondents and flag the gap.
    for column in ("income_personal", "income_household"):
        pooled[f"{column}_missing"] = pooled[column].isna().astype(int)
    return pooled, log


def write_log(sample: pd.DataFrame, log: list[tuple[str, int]]) -> None:
    partisans = sample[sample["partisan"] == 1]
    supporters = partisans[partisans["leaner"] == 0]
    lines = [
        "# Sample construction",
        "",
        "| Step | Respondents |",
        "| --- | ---: |",
        *[f"| {step} | {count:,} |" for step, count in log],
        "",
        "## Partisans by wave",
        "",
        "| Wave | Question | DPP | KMT | Share DPP |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for (wave, leaner), group in partisans.groupby(["wave", "leaner"]):
        dpp = int(group["dpp"].sum())
        kmt = len(group) - dpp
        question = "Leans toward (not in main sample)" if leaner else "Supports"
        lines.append(f"| {wave} | {question} | {dpp:,} | {kmt:,} | {dpp / len(group):.1%} |")
    if skipped := int((sample["party"] == recode.NAMED_PARTY_IN_Q95).sum()):
        lines += [
            "",
            "The 2013 extract holds the follow-up question (Q96, which party do you lean toward). The",
            f"{skipped:,} respondents who had already named a party in Q95 skipped it, so their party is",
            "unknown here. `src/add_q95.py` adds Q95 from the original survey file.",
        ]
    lines += [
        "",
        "## Missing income",
        "",
        f"- Personal income missing (refused or unknown): "
        f"{supporters['income_personal_missing'].mean():.1%} of supporters",
        f"- Household income missing (refused or unknown): "
        f"{supporters['income_household_missing'].mean():.1%} of supporters",
        "",
    ]
    (LOG_DIR / "sample_construction.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> pd.DataFrame:
    ensure_output_dirs()
    sample, log = build_sample()
    sample.to_csv(SAMPLE_PATH, index=False)
    write_log(sample, log)
    for step, count in log:
        print(f"{step}: {count:,}")
    print(f"Wrote {SAMPLE_PATH.relative_to(SAMPLE_PATH.parents[2])}")
    return sample


if __name__ == "__main__":
    main()
