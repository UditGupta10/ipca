from itertools import product

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose


@pytest.fixture
def orthogonal_panel():
    features = np.array(
        list(product((-1.0, 1.0), repeat=3))
    )

    factor = np.array([
        [-1.0, 1.0, 1.0, 1.0],
    ])

    index = pd.MultiIndex.from_product(
        [
            np.arange(len(features)),
            np.arange(factor.size),
        ],
        names=["firm", "year"],
    )

    X = pd.DataFrame(
        np.repeat(features, factor.size, axis=0),
        index=index,
        columns=["strong", "medium", "weak"],
    )

    factor_by_row = np.tile(
        factor[0],
        len(features),
    )

    design = X.to_numpy() * factor_by_row[:, None]

    beta = np.array([0.8, -0.3, 0.04])

    y = pd.Series(
        design @ beta,
        index=index,
    )

    return X, y, factor, design, beta


@pytest.mark.parametrize(
    "alpha, l1_ratio",
    [
        (0.0, 1.0),
        (0.1, 1.0),
        (0.1, 0.5),
        (0.45, 1.0),
    ],
)
def test_regularization_matches_analytical_solution(
    orthogonal_panel,
    estimator,
    alpha,
    l1_ratio,
):
    X, y, factor, design, beta = orthogonal_panel

    threshold = alpha * l1_ratio
    ridge_penalty = alpha * (1.0 - l1_ratio)

    expected = (
        np.sign(beta)
        * np.maximum(np.abs(beta) - threshold, 0.0)
        / (1.0 + ridge_penalty)
    )

    model = estimator(
        alpha=alpha,
        l1_ratio=l1_ratio,
    ).fit(
        X,
        y,
        PSF=factor.copy(),
        fit_intercept=False,
        quiet=True,
    )

    assert_allclose(
        model.Gamma[:, 0],
        expected,
        atol=1e-7,
        rtol=1e-7,
    )

    assert_allclose(
        model.predict(),
        design @ expected,
        atol=1e-7,
        rtol=1e-7,
    )


def test_lasso_removes_weak_loading_with_latent_factor(
    orthogonal_panel,
    estimator,
):
    X, y, _, _, _ = orthogonal_panel

    unregularized = estimator().fit(
        X,
        y,
        quiet=True,
    )

    regularized = estimator(
        alpha=0.1,
        l1_ratio=1.0,
    ).fit(
        X,
        y,
        fit_intercept=False,
        quiet=True,
    )

    assert abs(unregularized.Gamma[2, 0]) > 1e-3

    assert regularized.Gamma[2, 0] == pytest.approx(
        0.0,
        abs=1e-8,
    )

    assert np.all(
        np.abs(regularized.Gamma[:2, 0]) > 1e-3
    )

    assert np.isfinite(regularized.predict()).all()


def test_regularization_automatically_uses_panel_estimation(
    noisy,
    estimator,
):
    automatic = estimator(
        alpha=0.01,
        l1_ratio=0.5,
    ).fit(
        noisy.X,
        noisy.y,
        quiet=True,
    )

    explicit = estimator(
        alpha=0.01,
        l1_ratio=0.5,
    ).fit(
        noisy.X,
        noisy.y,
        data_type="panel",
        quiet=True,
    )

    assert_allclose(
        automatic.predict(),
        explicit.predict(),
        atol=1e-7,
        rtol=1e-7,
        equal_nan=False,
    )


def test_regularization_with_observed_and_latent_factors(
    make_panel,
    estimator,
):
    data = make_panel(
        n_factors=2,
        noise=0.02,
    )

    psf = data.factors[-1:].copy()

    model = estimator(
        n_factors=2,
        alpha=0.01,
        l1_ratio=0.5,
    ).fit(
        data.X,
        data.y,
        PSF=psf,
        quiet=True,
    )

    gamma, factors = model.get_factors()

    assert gamma.shape == (3, 2)
    assert factors.shape == (2, 8)

    assert_allclose(
        factors[-1:],
        psf,
        atol=1e-10,
    )

    assert np.isfinite(gamma).all()
    assert np.isfinite(factors).all()
    assert np.isfinite(model.predict()).all()

def test_regularization_has_no_scalar_intercept(estimator):
    model = estimator(
        alpha=0.25,
        l1_ratio=1.0,
    ).fit(
        X=np.ones((2, 1)),
        y=np.array([2.0, 4.0]),
        indices=np.array([[0, 0], [0, 1]]),
        PSF=np.array([[1.0, 2.0]]),
        quiet=True,
    )

    assert_allclose(
        model.Gamma,
        [[1.9]],
        atol=1e-7,
    )

    assert_allclose(
        model.predict(),
        [1.9, 3.8],
        atol=1e-7,
    )


def test_regularization_rejects_scalar_intercept(
    panel,
    estimator,
):
    with pytest.raises(ValueError, match="fit_intercept=True"):
        estimator(alpha=0.01).fit(
            panel.X,
            panel.y,
            fit_intercept=True,
            quiet=True,
        )