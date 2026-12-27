"""Marker for checks on the survey files, which are not in the repository (see README.md)."""

import pytest

from src.config import DATA_DIR, WAVES

needs_data = pytest.mark.skipif(
    not all((DATA_DIR / f"{year}_cleaned.csv").exists() for year in WAVES),
    reason="the survey files are not in Data/",
)
