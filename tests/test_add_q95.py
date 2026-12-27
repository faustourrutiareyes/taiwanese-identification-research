"""Checks on adding the 2013 support question, using a made-up Q95 that fits the published counts."""

import numpy as np
import pandas as pd
import pytest

from src import build_sample as build_sample_module
from src.add_q95 import NAMED_PARTY, PUBLISHED_Q95, extract_q95
from src.build_sample import build_sample, load_wave


@pytest.fixture(scope="module")
def extract() -> pd.DataFrame:
    return load_wave(2013)


@pytest.fixture(scope="module")
def original(extract) -> pd.DataFrame:
    """A file with the published Q95 counts and the extract's skip pattern."""
    skipped = extract["political_party"].eq("跳答").to_numpy()
    named = [code for code in PUBLISHED_Q95 if code in NAMED_PARTY]
    others = [code for code in PUBLISHED_Q95 if code not in NAMED_PARTY]
    codes = np.full(len(extract), 98)
    codes[skipped] = np.repeat(named, [PUBLISHED_Q95[code] for code in named])
    rest = np.repeat(others, [PUBLISHED_Q95[code] for code in others])
    codes[np.flatnonzero(~skipped)[: len(rest)]] = rest
    return pd.DataFrame({"ID": extract["id"].astype(float), "V95": codes})


def test_q95_supporters_join_the_main_sample(original, extract, monkeypatch, tmp_path):
    path = tmp_path / "q95.csv"
    extract_q95(original, extract).to_csv(path, index=False)
    monkeypatch.setattr(build_sample_module, "Q95_PATH", path)
    sample, _ = build_sample()
    wave = sample[(sample["wave"] == 2013) & (sample["partisan"] == 1)]
    supporters = wave[wave["leaner"] == 0]
    assert supporters["dpp"].sum() == 361 + 53
    assert (supporters["dpp"] == 0).sum() == 361 + 77
    assert not (sample["party"] == "Named a party in Q95 (not in extract)").any()


def test_wrong_counts_are_rejected(original, extract):
    changed = original.assign(V95=original["V95"].replace(1, 2))
    with pytest.raises(ValueError, match="published table"):
        extract_q95(changed, extract)


def test_misaligned_respondents_are_rejected(original, extract):
    shuffled = original.assign(V95=original["V95"].to_numpy()[::-1])
    with pytest.raises(ValueError, match="skipped Q96"):
        extract_q95(shuffled, extract)
