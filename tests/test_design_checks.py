"""The hand-written clustered logit agrees with statsmodels."""

import numpy as np
import pandas as pd
import pytest
import statsmodels.formula.api as smf

from src.design_checks import TAIWANESE, clustered_effect
from src.marginal_effects import average_marginal_effects


def test_clustered_effect_matches_statsmodels():
    rng = np.random.default_rng(0)
    n = 1500
    data = pd.DataFrame(
        {
            "township": rng.integers(0, 60, n),
            "identity": rng.choice(["Both", "Chinese", "Taiwanese"], n),
            "age_decades": rng.uniform(2, 8, n),
        }
    )
    shock = rng.normal(0, 0.7, 60)[data["township"]]
    index = (data["identity"] == "Taiwanese") * 1.5 - 0.2 * data["age_decades"] + shock
    data["dpp"] = (rng.uniform(size=n) < 1 / (1 + np.exp(-index))).astype(int)
    terms = ["C(identity, Treatment('Both'))", "age_decades"]

    fit = smf.logit("dpp ~ " + " + ".join(terms), data).fit(
        disp=False, cov_type="cluster", cov_kwds={"groups": data["township"]}
    )
    expected = average_marginal_effects(fit).loc[TAIWANESE]
    effect, se = clustered_effect(data, terms, np.ones(n))
    assert effect == pytest.approx(expected["ame"], rel=1e-6)
    assert se == pytest.approx(expected["se"], rel=1e-6)

    # Doubling a weight is the same as repeating the respondent.
    weights = rng.integers(1, 3, n)
    repeated = data.loc[data.index.repeat(weights)].reset_index(drop=True)
    assert clustered_effect(data, terms, weights)[0] == pytest.approx(
        clustered_effect(repeated, terms, np.ones(len(repeated)))[0], rel=1e-6
    )
