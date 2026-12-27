"""Optional step 0: add the 2013 support question (Q95) from the original survey file.

The 2013 extract in Data/ holds only Q96, the "which party do you lean toward?"
follow-up. The support question comparable with 2012 and 2014 is Q95. It is in
the original Stata file of the 2013 National Identity questionnaire, which
members of the Survey Research Data Archive can download:

    https://srda.sinica.edu.tw/search/metadata/detail/C00224_2

This script takes the respondent id and Q95 from that file, checks them against
the published tables and the extract, and writes Data/2013_q95.csv. After that,
run_all.py adds the 2013 supporters to the main sample. The archive's terms do
not allow members to pass the data on, so the output file is ignored by git.

Run from the repository root:  python -m src.add_q95 path/to/original_file.dta
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.build_sample import load_wave
from src.config import LEAN_QUESTION_WAVE, Q95_PATH

# Answer codes of Q95 and Q96 in the published questionnaire.
ANSWERS = {
    1: "國民黨",
    2: "民進黨",
    3: "親民黨",
    4: "台聯",
    5: "新黨",
    6: "建國黨",
    7: "其他政黨",
    8: "泛藍",
    9: "泛綠",
    10: "有支持政黨,不願意回答",
    11: "都沒有/都支持",
    96: "跳答",
    97: "不知道",
    98: "拒答",
}

# Frequencies of Q95 in the survey report, appendix 4,
# https://www2.ios.sinica.edu.tw/sc/cht/download-tscs13.pdf
PUBLISHED_Q95 = {1: 361, 2: 361, 3: 12, 4: 3, 5: 4, 7: 8, 8: 77, 9: 53, 10: 20, 11: 1023}

# Naming a specific party in Q95 (codes 1 to 7) skips Q96.
NAMED_PARTY = range(1, 8)


def extract_q95(original: pd.DataFrame, extract: pd.DataFrame) -> pd.DataFrame:
    """Return id and Q95 answer, or raise ValueError if the file does not fit the extract."""
    original = original.rename(columns=str.lower)
    if missing := {"id", "v95"} - set(original.columns):
        raise ValueError(f"Not the 2013 National Identity file: no column {sorted(missing)}")

    codes = pd.to_numeric(original["v95"], errors="coerce")
    counts = codes.value_counts()
    wrong = {
        ANSWERS[code]: (int(counts.get(code, 0)), expected)
        for code, expected in PUBLISHED_Q95.items()
        if counts.get(code, 0) != expected
    }
    if wrong:
        raise ValueError(f"Q95 counts differ from the published table (found, expected): {wrong}")

    ids = pd.to_numeric(original["id"]).astype("int64").astype(str)
    if ids.duplicated().any() or set(ids) != set(extract["id"]):
        raise ValueError("Respondent ids do not match the 2013 extract")

    # The skip pattern links the two questions person by person, so it checks the match on id.
    skipped = extract.set_index("id")["political_party"].eq("跳答")
    named = pd.Series(codes.isin(NAMED_PARTY).to_numpy(), index=ids)
    if not named.equals(skipped.reindex(named.index).rename(None)):
        raise ValueError("Q95 answers do not line up with who skipped Q96 in the extract")

    return pd.DataFrame({"id": ids, "q95": codes.map(ANSWERS).fillna("拒答")})


def main(path: Path) -> None:
    original = pd.read_stata(path, convert_categoricals=False)
    extract_q95(original, load_wave(LEAN_QUESTION_WAVE)).to_csv(Q95_PATH, index=False)
    print(f"Wrote {Q95_PATH}. Now run: uv run python run_all.py")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("path", type=Path, help="original 2013 file in Stata format (.dta)")
    main(parser.parse_args().path)
