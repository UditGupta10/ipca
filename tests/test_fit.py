import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose


def test_fit_returns_estimator(panel, estimator):
    model = estimator()

    result = model.fit(panel.X, panel.y, quiet=True)

    assert result is model


@pytest.mark.parametrize(
    "source",
    ["numpy_indices", "multiindex", "series_index"],
)
def test_numpy_and_pandas_estimation_agree(
    noisy,
    estimator,
    source,
):
    reference = estimator().fit(
        noisy.X,
        noisy.y,
        quiet=True,
    )

    X = noisy.X.to_numpy()
    y = noisy.y.to_numpy()

    if source == "numpy_indices":
        indices = noisy.indices
    elif source == "multiindex":
        indices = noisy.X.index
    else:
        indices = None
        y = noisy.y

    model = estimator().fit(
        X,
        y,
        indices=indices,
        quiet=True,
    )

    assert_allclose(
        model.predict(),
        reference.predict(),
        atol=1e-7,
        rtol=1e-7,
        equal_nan=False,
    )

    assert_allclose(
        model.Gamma @ model.Factors,
        reference.Gamma @ reference.Factors,
        atol=1e-7,
        rtol=1e-7,
        equal_nan=False,
    )


@pytest.mark.parametrize("n_factors", [1, 2])
def test_panel_and_portfolio_estimation_agree(
    make_panel,
    estimator,
    n_factors,
):
    data = make_panel(
        n_factors=n_factors,
        noise=0.05,
    )

    panel_model = estimator(n_factors=n_factors).fit(
        data.X,
        data.y,
        data_type="panel",
        quiet=True,
    )

    portfolio_model = estimator(n_factors=n_factors).fit(
        data.X,
        data.y,
        data_type="portfolio",
        quiet=True,
    )

    assert_allclose(
        panel_model.predict(),
        portfolio_model.predict(),
        atol=1e-6,
        rtol=1e-6,
        equal_nan=False,
    )


def test_get_factors_preserves_labels(panel, fitted):
    gamma, factors = fitted.get_factors(label_ind=True)

    years = panel.X.index.get_level_values("year").unique()

    assert isinstance(gamma, pd.DataFrame)
    assert isinstance(factors, pd.DataFrame)

    assert gamma.index.equals(panel.X.columns)
    assert factors.columns.equals(years)

    assert_allclose(gamma.to_numpy(), fitted.Gamma)
    assert_allclose(factors.to_numpy(), fitted.Factors)


def test_refit_replaces_previous_estimates(
    panel,
    make_panel,
    estimator,
):
    previous = make_panel(n_factors=2)

    model = estimator(n_factors=2)

    model.fit(
        previous.X,
        previous.y,
        PSF=previous.factors.copy(),
        quiet=True,
    )

    model.set_params(n_factors=1)

    model.fit(
        panel.X,
        panel.y,
        quiet=True,
    )

    assert model.PSF is None
    assert not model.has_PSF
    assert not model.PSFcase

    assert model.Gamma.shape == (3, 1)
    assert model.Factors.shape == (1, 8)

    assert_allclose(
        model.predict(),
        panel.y.to_numpy(),
        atol=1e-6,
        rtol=1e-6,
    )


def test_warm_start_from_known_solution(panel, estimator):
    gamma = panel.gamma.copy()
    factors = panel.factors.copy()

    model = estimator().fit(
        panel.X,
        panel.y,
        Gamma=gamma,
        Factors=factors,
        quiet=True,
    )

    assert_allclose(
        model.predict(),
        panel.y.to_numpy(),
        atol=1e-6,
        rtol=1e-6,
    )

    assert_allclose(gamma, panel.gamma)
    assert_allclose(factors, panel.factors)


@pytest.mark.slow
@pytest.mark.parametrize("data_type", ["panel", "portfolio"])
@pytest.mark.parametrize(
    "n_factors, use_psf",
    [
        (1, False),
        (2, False),
        (2, True),
    ],
)
def test_parallel_and_serial_estimation_agree(
    make_panel,
    estimator,
    data_type,
    n_factors,
    use_psf,
):
    data = make_panel(
        n_factors=n_factors,
        noise=0.01,
    )

    psf = data.factors[-1:].copy() if use_psf else None

    serial = estimator(
        n_factors=n_factors,
        n_jobs=1,
        backend="threading",
    )

    parallel = estimator(
        n_factors=n_factors,
        n_jobs=2,
        backend="threading",
    )

    serial.fit(
        data.X,
        data.y,
        PSF=psf,
        data_type=data_type,
        quiet=True,
    )

    parallel.fit(
        data.X,
        data.y,
        PSF=psf,
        data_type=data_type,
        quiet=True,
    )

    assert_allclose(
        parallel.predict(),
        serial.predict(),
        atol=1e-6,
        rtol=1e-6,
        equal_nan=False,
    )


@pytest.mark.slow
def test_grunfeld_integration(estimator):
    from statsmodels.datasets import grunfeld

    data = grunfeld.load_pandas().data.copy()
    data["year"] = data["year"].astype(np.int64)

    data = data.set_index(["firm", "year"])

    X = data[["value", "capital"]]
    y = data["invest"]

    model = estimator().fit(X, y, quiet=True)

    predicted = model.predict(X=X)

    assert predicted.shape == y.shape
    assert np.isfinite(predicted).all()

    residual_error = np.sum(
        (y.to_numpy() - predicted) ** 2
    )

    baseline_error = np.sum(
        (y.to_numpy() - y.mean()) ** 2
    )

    assert residual_error < baseline_error