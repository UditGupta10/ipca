import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose, assert_array_equal


def test_fit_does_not_mutate_pandas_inputs(
    panel,
    estimator,
):
    X = panel.X.copy(deep=True)
    y = panel.y.copy(deep=True)

    estimator().fit(
        X,
        y,
        quiet=True,
    )

    pd.testing.assert_frame_equal(X, panel.X)
    pd.testing.assert_series_equal(y, panel.y)


def test_fit_does_not_mutate_numpy_inputs(
    make_panel,
    estimator,
):
    data = make_panel(n_factors=2)

    X = data.X.to_numpy(copy=True)
    y = data.y.to_numpy(copy=True)
    indices = data.indices.copy()
    psf = data.factors[-1:].copy()

    original_X = X.copy()
    original_y = y.copy()
    original_indices = indices.copy()
    original_psf = psf.copy()

    estimator(n_factors=2).fit(
        X,
        y,
        indices=indices,
        PSF=psf,
        quiet=True,
    )

    assert_array_equal(X, original_X)
    assert_array_equal(y, original_y)
    assert_array_equal(indices, original_indices)
    assert_array_equal(psf, original_psf)


def test_prediction_does_not_modify_fitted_state(
    panel,
    fitted,
    unchanged_fit,
):
    X = panel.X.copy(deep=True)

    with unchanged_fit(fitted):
        fitted.predict()
        fitted.predict(X=X)
        fitted.predict(X=X, mean_factor=True)
        fitted.predict(data_type="portfolio")
        fitted.predict(
            data_type="portfolio",
            mean_factor=True,
        )

    pd.testing.assert_frame_equal(X, panel.X)


def test_scoring_does_not_modify_fitted_state(
    panel,
    fitted,
    unchanged_fit,
):
    X = panel.X.copy(deep=True)
    y = panel.y.copy(deep=True)

    with unchanged_fit(fitted):
        fitted.score(X, y)
        fitted.score(X, y, mean_factor=True)
        fitted.score(X, y, data_type="portfolio")

    pd.testing.assert_frame_equal(X, panel.X)
    pd.testing.assert_series_equal(y, panel.y)


@pytest.mark.parametrize("label_ind", [False, True])
def test_get_factors_returns_independent_copies(
    fitted,
    unchanged_fit,
    label_ind,
):
    with unchanged_fit(fitted):
        gamma, factors = fitted.get_factors(
            label_ind=label_ind,
        )

        if label_ind:
            gamma.iloc[:, :] = 0.0
            factors.iloc[:, :] = 0.0
        else:
            gamma[:] = 0.0
            factors[:] = 0.0


def test_external_training_data_mutation_does_not_change_model(
    panel,
    estimator,
):
    X = panel.X.to_numpy(copy=True)
    y = panel.y.to_numpy(copy=True)
    indices = panel.indices.copy()

    model = estimator().fit(
        X,
        y,
        indices=indices,
        quiet=True,
    )

    expected = model.predict().copy()

    X[:] = 0.0
    y[:] = 0.0
    indices[:] = 0

    assert_allclose(
        model.predict(),
        expected,
        atol=1e-10,
        equal_nan=False,
    )


def test_external_psf_mutation_does_not_change_model(
    panel,
    estimator,
):
    psf = panel.factors.copy()

    model = estimator().fit(
        panel.X,
        panel.y,
        PSF=psf,
        quiet=True,
    )

    expected = model.predict().copy()

    psf[:] = 0.0

    assert_allclose(
        model.predict(),
        expected,
        atol=1e-10,
        equal_nan=False,
    )


def test_out_of_sample_prediction_preserves_fitted_state(
    panel,
    estimator,
    unchanged_fit,
):
    dates = panel.X.index.get_level_values("year")
    holdout = dates == dates.max()

    model = estimator().fit(
        panel.X.loc[~holdout],
        panel.y.loc[~holdout],
        quiet=True,
    )

    X_test = panel.X.loc[holdout].copy()
    y_test = panel.y.loc[holdout].copy()

    original_X = X_test.copy(deep=True)
    original_y = y_test.copy(deep=True)

    with unchanged_fit(model):
        model.predictOOS(
            X=X_test,
            y=y_test,
            mean_factor=True,
        )

    pd.testing.assert_frame_equal(X_test, original_X)
    pd.testing.assert_series_equal(y_test, original_y)


def test_unregularized_fit_preserves_numpy_random_state(
    panel,
    estimator,
):
    expected = np.random.RandomState(
        123
    ).random_sample(5)

    np.random.seed(123)

    estimator().fit(
        panel.X,
        panel.y,
        quiet=True,
    )

    actual = np.random.random_sample(5)

    assert_array_equal(actual, expected)


def test_quiet_fit_suppresses_progress_output(
    panel,
    estimator,
    capsys,
):
    estimator().fit(
        panel.X,
        panel.y,
        quiet=True,
    )

    captured = capsys.readouterr()

    assert captured.out.strip() == ""
    assert captured.err.strip() == ""