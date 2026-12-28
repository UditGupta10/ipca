import numpy as np
import pytest
from numpy.testing import assert_allclose


@pytest.mark.parametrize("data_type", ["panel", "portfolio"])
@pytest.mark.parametrize("n_factors", [1, 2])
def test_exact_factor_recovery(
    make_panel,
    estimator,
    data_type,
    n_factors,
):
    data = make_panel(n_factors=n_factors)

    model = estimator(n_factors=n_factors).fit(
        data.X,
        data.y,
        data_type=data_type,
        quiet=True,
    )

    gamma, factors = model.get_factors()

    assert gamma.shape == data.gamma.shape
    assert factors.shape == data.factors.shape

    assert np.isfinite(gamma).all()
    assert np.isfinite(factors).all()

    expected_coefficients = data.gamma @ data.factors
    actual_coefficients = gamma @ factors

    assert_allclose(
        actual_coefficients,
        expected_coefficients,
        atol=1e-6,
        rtol=1e-6,
    )

    assert_allclose(
        model.predict(),
        data.y.to_numpy(),
        atol=1e-6,
        rtol=1e-6,
    )

    assert model.score(
        data.X,
        data.y,
    ) == pytest.approx(1.0, abs=1e-10)


@pytest.mark.parametrize("data_type", ["panel", "portfolio"])
def test_factor_identification(
    make_panel,
    estimator,
    data_type,
):
    data = make_panel(n_factors=2)

    model = estimator(n_factors=2).fit(
        data.X,
        data.y,
        data_type=data_type,
        quiet=True,
    )

    gamma, factors = model.get_factors()

    assert_allclose(
        gamma.T @ gamma,
        np.eye(2),
        atol=1e-7,
    )

    second_moment = factors @ factors.T

    assert_allclose(
        second_moment,
        np.diag(np.diag(second_moment)),
        atol=1e-7,
    )

    assert np.all(factors.mean(axis=1) >= -1e-10)


@pytest.mark.parametrize("data_type", ["panel", "portfolio"])
@pytest.mark.parametrize(
    "n_factors, intercept, n_observed",
    [
        (1, True, 0),
        (2, False, 1),
        (2, False, 2),
        (2, True, 1),
    ],
)
def test_intercept_and_prespecified_factors(
    make_panel,
    estimator,
    data_type,
    n_factors,
    intercept,
    n_observed,
):
    data = make_panel(
        n_factors=n_factors,
        intercept=intercept,
    )

    n_latent = n_factors - n_observed

    if n_observed:
        psf = data.factors[n_latent:n_factors].copy()
    else:
        psf = None

    model = estimator(
        n_factors=n_factors,
        intercept=intercept,
    ).fit(
        data.X,
        data.y,
        PSF=psf,
        data_type=data_type,
        quiet=True,
    )

    gamma, factors = model.get_factors()

    assert gamma.shape == data.gamma.shape
    assert factors.shape == data.factors.shape

    assert_allclose(
        factors[n_latent:],
        data.factors[n_latent:],
        atol=1e-10,
    )

    if n_latent:
        assert_allclose(
            gamma[:, :n_latent].T @ gamma[:, n_latent:],
            0.0,
            atol=1e-6,
        )

    assert_allclose(
        gamma @ factors,
        data.gamma @ data.factors,
        atol=1e-5,
        rtol=1e-5,
    )

    assert_allclose(
        model.predict(),
        data.y.to_numpy(),
        atol=1e-5,
        rtol=1e-5,
    )


@pytest.mark.parametrize("data_type", ["panel", "portfolio"])
def test_converged_solution_satisfies_normal_equations(
    noisy,
    estimator,
    data_type,
):
    model = estimator().fit(
        noisy.X,
        noisy.y,
        data_type=data_type,
        quiet=True,
    )

    gamma, factors = model.get_factors()

    X = noisy.X.to_numpy()
    residuals = noisy.y.to_numpy() - model.predict()
    dates = noisy.indices[:, 1]

    gamma_gradient = np.zeros_like(gamma)

    for t, date in enumerate(np.unique(dates)):
        mask = dates == date

        X_t = X[mask]
        residuals_t = residuals[mask]

        factor_gradient = (X_t @ gamma).T @ residuals_t

        assert_allclose(
            factor_gradient,
            0.0,
            atol=1e-6,
        )

        gamma_gradient += np.outer(
            X_t.T @ residuals_t,
            factors[:, t],
        )

    assert_allclose(
        gamma_gradient,
        0.0,
        atol=1e-6,
    )


@pytest.mark.parametrize("data_type", ["panel", "portfolio"])
def test_single_als_update(
    noisy,
    estimator,
    data_type,
):
    initial_gamma = np.array([
        [1.0],
        [0.0],
        [0.0],
    ])

    # With this initialization, the factor step is a univariate
    # regression on the first characteristic within each date.
    exposure = noisy.X.iloc[:, 0]

    numerator = (
        (exposure * noisy.y)
        .groupby(level="year")
        .transform("sum")
    )

    denominator = (
        exposure.pow(2)
        .groupby(level="year")
        .transform("sum")
    )

    factor_by_row = numerator / denominator

    design = noisy.X.mul(
        factor_by_row,
        axis=0,
    ).to_numpy()

    coefficients = np.linalg.lstsq(
        design,
        noisy.y.to_numpy(),
        rcond=None,
    )[0]

    expected = design @ coefficients

    model = estimator(max_iter=1).fit(
        noisy.X,
        noisy.y,
        Gamma=initial_gamma,
        data_type=data_type,
        quiet=True,
    )

    assert_allclose(
        model.predict(),
        expected,
        atol=1e-7,
        rtol=1e-7,
    )

@pytest.mark.parametrize("data_type", ["panel", "portfolio"])
@pytest.mark.parametrize(
    "intercept, n_observed",
    [
        (True, 0),
        (False, 1),
        (True, 1),
    ],
)
def test_single_als_update_with_fixed_factors(
    make_panel,
    estimator,
    data_type,
    intercept,
    n_observed,
):
    n_factors = 2
    n_latent = n_factors - n_observed

    data = make_panel(
        n_factors=n_factors,
        intercept=intercept,
    )

    if n_observed:
        psf = data.factors[n_latent:n_factors].copy()
    else:
        psf = None

    # Introduce non-unit latent loadings and deliberate overlap
    # without changing the model's ability to recover the data.
    initial_gamma = data.gamma.copy()
    initial_gamma[:, 0] *= 2.0
    initial_gamma[:, n_latent:] += data.gamma[:, :1]

    model = estimator(
        n_factors=n_factors,
        intercept=intercept,
        max_iter=1,
    ).fit(
        data.X,
        data.y,
        Gamma=initial_gamma,
        PSF=psf,
        data_type=data_type,
        quiet=True,
    )

    gamma, factors = model.get_factors()

    gamma_latent = gamma[:, :n_latent]
    gamma_observed = gamma[:, n_latent:]
    latent_factors = factors[:n_latent]

    assert_allclose(
        gamma @ factors,
        data.gamma @ data.factors,
        atol=1e-8,
        rtol=0.0,
    )

    assert_allclose(
        factors[n_latent:],
        data.factors[n_latent:],
        atol=1e-10,
    )

    assert_allclose(
        gamma_latent.T @ gamma_observed,
        0.0,
        atol=1e-8,
    )

    assert_allclose(
        gamma_latent.T @ gamma_latent,
        np.eye(n_latent),
        atol=1e-8,
    )

    second_moment = latent_factors @ latent_factors.T

    assert_allclose(
        second_moment,
        np.diag(np.diag(second_moment)),
        atol=1e-8,
    )

    assert np.all(latent_factors.mean(axis=1) >= -1e-10)