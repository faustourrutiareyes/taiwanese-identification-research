"""Checks on adding the 2013 support question, using a made-up Q95 that fits the published counts."""

import numpy as np
import pandas as pd
import pytest

from src import build_sample as build_sample_module
from src.add_q95 import NAMED_PARTY, PUBLISHED_Q95, extract_q95
from src.build_sample import build_sample, load_wave
from tests.needs_data import needs_data


@pytest.fixture(scope="module")
def extract() -> pd.DataFrame:
    """A made-up extract in which the published 749 respondents skipped Q96."""
    answers = np.repeat(["跳答", "都沒有/都支持"], [749, 1952 - 749])
    return pd.DataFrame(
        {
            "id": [str(number) for number in range(1, 1953)],
            "political_party": np.random.default_rng(0).permutation(answers),
        }
    )


@pytest.fixture(scope="module")
def original(extract) -> pd.DataFrame:
    return made_up_original(extract)


def made_up_original(extract: pd.DataFrame) -> pd.DataFrame:
    """A file with the published Q95 counts and the extract's skip pattern."""
    skipped = extract["political_party"].eq("跳答").to_numpy()
    named = [code for code in PUBLISHED_Q95 if code in NAMED_PARTY]
    others = [code for code in PUBLISHED_Q95 if code not in NAMED_PARTY]
    codes = np.full(len(extract), 98)
    codes[skipped] = np.repeat(named, [PUBLISHED_Q95[code] for code in named])
    rest = np.repeat(others, [PUBLISHED_Q95[code] for code in others])
    codes[np.flatnonzero(~skipped)[: len(rest)]] = rest
    return pd.DataFrame({"ID": extract["id"].astype(float), "V95": codes})


@needs_data
def test_q95_supporters_join_the_main_sample(monkeypatch, tmp_path):
    extract = load_wave(2013)
    path = tmp_path / "q95.csv"
    extract_q95(made_up_original(extract), extract).to_csv(path, index=False)
    monkeypatch.setattr(build_sample_module, "Q95_PATH", path)
    sample, _ = build_sample()
    wave = sample[(sample["wave"] == 2013) & (sample["partisan"] == 1)]
    supporters = wave[wave["leaner"] == 0]
    assert supporters["dpp"].sum() == 361 + 53
    assert (supporters["dpp"] == 0).sum() == 361 + 77
    assert not (sample["party"] == "Named a party in Q95 (not in extract)").any()


def test_a_fitting_file_is_accepted(original, extract):
    q95 = extract_q95(original, extract)["q95"]
    assert (q95 == "國民黨").sum() == (q95 == "民進黨").sum() == 361


def test_wrong_counts_are_rejected(original, extract):
    changed = original.assign(V95=original["V95"].replace(1, 2))
    with pytest.raises(ValueError, match="published table"):
        extract_q95(changed, extract)


def test_misaligned_respondents_are_rejected(original, extract):
    shuffled = original.assign(V95=original["V95"].to_numpy()[::-1])
    with pytest.raises(ValueError, match="skipped Q96"):
        extract_q95(shuffled, extract)


def test_columns_are_found_whatever_their_names(original, extract):
    renamed = original.rename(columns={"ID": "serial", "V95": "f12"}).assign(other="text")
    pd.testing.assert_frame_equal(extract_q95(renamed, extract), extract_q95(original, extract))


def test_other_respondents_are_rejected(original, extract):
    with pytest.raises(ValueError, match="ids do not match"):
        extract_q95(original.assign(ID=original["ID"] + 1), extract)
