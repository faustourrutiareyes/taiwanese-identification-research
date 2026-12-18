"""Checks on the average marginal effects against brute-force calculations."""

import numpy as np
import pandas as pd
import pytest
import statsmodels.formula.api as smf

from src.marginal_effects import average_marginal_effects

FORMULA = "y ~ x + d + C(vote, Treatment('A'))"


@pytest.fixture(scope="module")
def data() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n = 3_000
    frame = pd.DataFrame(
        {
            "x": rng.normal(size=n),
            "d": rng.integers(0, 2, n),
            "vote": rng.choice(["A", "B", "C"], n, p=[0.5, 0.4, 0.1]),
        }
    )
    index = -1.5 + 0.4 * frame["x"] + 0.3 * frame["d"] + frame["vote"].map({"A": 0, "B": 4, "C": 2})
    frame["y"] = (rng.random(n) < 1 / (1 + np.exp(-index))).astype(int)
    return frame


@pytest.fixture(scope="module")
def fitted(data):
    return smf.logit(FORMULA, data=data).fit(disp=False, cov_type="HC1")


@pytest.mark.parametrize("level", ["B", "C"])
def test_category_effect_moves_everyone_from_the_reference(data, fitted, level):
    expected = (
        fitted.predict(data.assign(vote=level)) - fitted.predict(data.assign(vote="A"))
    ).mean()
    name = f"C(vote, Treatment('A'))[T.{level}]"
    assert average_marginal_effects(fitted).loc[name, "ame"] == pytest.approx(expected)


def test_binary_and_continuous_effects(data, fitted):
    effects = average_marginal_effects(fitted)
    binary = (fitted.predict(data.assign(d=1)) - fitted.predict(data.assign(d=0))).mean()
    step = 1e-5
    slope = (
        fitted.predict(data.assign(x=data["x"] + step))
        - fitted.predict(data.assign(x=data["x"] - step))
    ).mean() / (2 * step)
    assert effects.loc["d", "ame"] == pytest.approx(binary)
    assert effects.loc["x", "ame"] == pytest.approx(slope, rel=1e-6)


def test_standard_errors_match_simulated_parameter_draws(fitted):
    """The delta method should agree with drawing coefficients from their distribution."""
    effects = average_marginal_effects(fitted)
    rng = np.random.default_rng(1)
    draws = rng.multivariate_normal(fitted.params, fitted.cov_params(), size=2_000)
    names = list(fitted.model.exog_names)
    X = np.asarray(fitted.model.exog)
    low, high = X.copy(), X.copy()
    votes = [j for j, name in enumerate(names) if name.startswith("C(vote")]
    target = "C(vote, Treatment('A'))[T.C]"
    low[:, votes] = 0
    high[:, votes] = 0
    high[:, names.index(target)] = 1
    simulated = [
        (1 / (1 + np.exp(-high @ beta)) - 1 / (1 + np.exp(-low @ beta))).mean() for beta in draws
    ]
    assert effects.loc[target, "se"] == pytest.approx(np.std(simulated), rel=0.08)
