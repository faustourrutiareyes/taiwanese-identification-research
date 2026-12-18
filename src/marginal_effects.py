"""Average marginal effects for logits with multi-category regressors.

Why not statsmodels' `get_margeff(dummy=True)`? It switches each dummy column
from 0 to 1 and leaves the other dummies of the same question where they are.
For someone who voted Tsai, the "did not vote" effect then compares "voted Tsai
and did not vote" with "voted Tsai", two profiles that do not answer the
question. The table asks for "did not vote" versus the reference (Ma), so the
whole block of dummies has to move together. That is what Stata's `margins` and
R's `marginaleffects` do, and what this module does:

* category: mean of P(category) - P(reference), everyone assigned to each
* 0/1 regressor: mean of P(x = 1) - P(x = 0)
* continuous regressor: mean of dP/dx

Standard errors use the delta method with the covariance matrix stored in the
fitted model (HC1 in this project).
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import norm

# Treatment-coded dummies are named like "C(identity, Treatment('Both'))[T.Chinese]".
_CATEGORY_COLUMN = re.compile(r"^(?P<factor>C\(.+\))\[T\..+\]$")


def _contrast(high: np.ndarray, low: np.ndarray, beta: np.ndarray) -> tuple[float, np.ndarray]:
    """Average difference in predicted probability and its gradient in beta."""
    p_high, p_low = expit(high @ beta), expit(low @ beta)
    gradient = (
        high * (p_high * (1 - p_high))[:, None] - low * (p_low * (1 - p_low))[:, None]
    ).mean(axis=0)
    return float((p_high - p_low).mean()), gradient


def _slope(X: np.ndarray, j: int, beta: np.ndarray) -> tuple[float, np.ndarray]:
    """Average derivative with respect to column j and its gradient in beta."""
    p = expit(X @ beta)
    density = p * (1 - p)
    gradient = beta[j] * (X * (density * (1 - 2 * p))[:, None]).mean(axis=0)
    gradient[j] += density.mean()
    return float(beta[j] * density.mean()), gradient


def average_marginal_effects(result) -> pd.DataFrame:
    """Return one row (ame, se, p) per regressor of a fitted formula logit."""
    names = list(result.model.exog_names)
    X = np.asarray(result.model.exog, dtype=float)
    beta = np.asarray(result.params, dtype=float)
    covariance = np.asarray(result.cov_params(), dtype=float)

    # Columns of the same question, so they can be switched off together.
    blocks: dict[str, list[int]] = {}
    for j, name in enumerate(names):
        if match := _CATEGORY_COLUMN.match(name):
            blocks.setdefault(match["factor"], []).append(j)

    rows = {}
    for j, name in enumerate(names):
        if name == "Intercept":
            continue
        match = _CATEGORY_COLUMN.match(name)
        if match or set(np.unique(X[:, j])) <= {0.0, 1.0}:
            low = X.copy()
            low[:, blocks[match["factor"]] if match else j] = 0.0
            high = low.copy()
            high[:, j] = 1.0
            effect, gradient = _contrast(high, low, beta)
        else:
            effect, gradient = _slope(X, j, beta)
        se = float(np.sqrt(gradient @ covariance @ gradient))
        rows[name] = {"ame": effect, "se": se, "p": float(2 * norm.sf(abs(effect / se)))}
    return pd.DataFrame.from_dict(rows, orient="index")
