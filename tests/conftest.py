from contextlib import contextmanager
from copy import deepcopy
from functools import partial
from typing import NamedTuple

import numpy as np
import pandas as pd
import pytest

from ipca import InstrumentedPCA


class Panel(NamedTuple):
    X: pd.DataFrame
    y: pd.Series
    gamma: np.ndarray
    factors: np.ndarray

    @property
    def indices(self):
        return self.X.index.to_frame(index=False).to_numpy()

    @property
    def mean_prediction(self):
        coefficients = self.gamma @ self.factors.mean(axis=1)

        return pd.Series(
            self.X.to_numpy() @ coefficients,
            index=self.X.index,
        )

    def portfolios(self, values):
        return (
            self.X.mul(values, axis=0)
            .groupby(level="year", sort=True)
            .mean()
            .T
        )


@pytest.fixture
def make_panel():
    def build(n_factors=1, intercept=False, noise=0.0):
        if n_factors not in (1, 2):
            raise ValueError("Synthetic data supports one or two factors.")

        rng = np.random.default_rng(2024)

        firms = 101 + 3 * np.arange(24)
        years = np.array([
            2000, 2001, 2004, 2005,
            2009, 2011, 2013, 2018,
        ])

        # The three columns form an orthonormal basis.
        basis = np.array([
            [2.0, -1.0, 2.0],
            [2.0, 2.0, -1.0],
            [-1.0, 2.0, 2.0],
        ]) / 3.0

        gamma = basis[:, :n_factors].copy()

        factors = np.array([
            [1.0, 0.5, -0.3, 1.5, 0.2, -0.8, 1.2, 0.7],
            [-0.4, 0.8, 0.9, -0.3, 0.7, 0.5, -0.6, 0.4],
        ])[:n_factors].copy()

        if intercept:
            gamma = np.column_stack((gamma, 0.3 * basis[:, 2]))
            factors = np.vstack((factors, np.ones(len(years))))

        characteristics = rng.standard_normal(
            (len(firms), len(years), basis.shape[0])
        )

        returns = np.einsum(
            "itl,lk,kt->it",
            characteristics,
            gamma,
            factors,
        )

        if noise:
            returns += noise * rng.standard_normal(returns.shape)

        index = pd.MultiIndex.from_product(
            [firms, years],
            names=["firm", "year"],
        )

        X = pd.DataFrame(
            characteristics.reshape(-1, basis.shape[0]),
            index=index,
            columns=["size", "value", "momentum"],
        )

        y = pd.Series(
            returns.ravel(),
            index=index,
            name="return",
        )

        return Panel(X, y, gamma, factors)

    return build


@pytest.fixture
def panel(make_panel):
    return make_panel()


@pytest.fixture
def noisy(make_panel):
    return make_panel(noise=0.05)


@pytest.fixture
def estimator():
    return partial(
        InstrumentedPCA,
        max_iter=300,
        iter_tol=1e-10,
    )


@pytest.fixture
def fitted(panel, estimator):
    return estimator().fit(
        panel.X,
        panel.y,
        quiet=True,
    )


@pytest.fixture
def unchanged_fit():
    @contextmanager
    def check(model):
        params = model.get_params(deep=False)

        attributes = (
            "Gamma",
            "Factors",
            "PSF",
            "X",
            "y",
            "indices",
            "Q",
            "W",
            "val_obs",
            "has_PSF",
            "PSFcase",
            "n_factors_eff",
        )

        before = {
            name: deepcopy(getattr(model, name))
            for name in attributes
        }

        metadata = deepcopy(model.metad)

        yield

        assert model.get_params(deep=False) == params

        for name, expected in before.items():
            actual = getattr(model, name)

            if expected is None:
                assert actual is None, name
            else:
                np.testing.assert_array_equal(
                    actual,
                    expected,
                    err_msg=f"Unexpected modification of {name}",
                )

        assert model.metad.keys() == metadata.keys()

        for name, expected in metadata.items():
            np.testing.assert_array_equal(
                model.metad[name],
                expected,
                err_msg=f"Unexpected modification of metadata: {name}",
            )

    return check


@pytest.fixture(autouse=True)
def restore_numpy_random_state():
    state = np.random.get_state()

    try:
        yield
    finally:
        np.random.set_state(state)