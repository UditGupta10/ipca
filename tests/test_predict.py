import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose


@pytest.mark.parametrize("mean_factor", [False, True])
def test_panel_predictions(
    panel,
    fitted,
    mean_factor,
):
    expected = (
        panel.mean_prediction
        if mean_factor
        else panel.y
    )

    predicted = fitted.predict(
        X=panel.X,
        mean_factor=mean_factor,
    )

    assert predicted.shape == panel.y.shape

    assert_allclose(
        predicted,
        expected.to_numpy(),
        atol=1e-6,
        rtol=1e-6,
    )


def test_prediction_preserves_input_row_order(panel, fitted):
    shuffled = panel.X.sample(
        frac=1.0,
        random_state=42,
    )

    expected = panel.y.reindex(shuffled.index)

    predicted = fitted.predict(X=shuffled)

    assert_allclose(
        predicted,
        expected.to_numpy(),
        atol=1e-6,
        rtol=1e-6,
    )


def test_prediction_with_numpy_indices(panel, fitted):
    predicted = fitted.predict(
        X=panel.X.to_numpy(),
        indices=panel.indices,
    )

    assert_allclose(
        predicted,
        panel.y.to_numpy(),
        atol=1e-6,
        rtol=1e-6,
    )


@pytest.mark.parametrize("mean_factor", [False, True])
def test_portfolio_predictions(
    panel,
    fitted,
    mean_factor,
):
    values = (
        panel.mean_prediction
        if mean_factor
        else panel.y
    )

    expected = panel.portfolios(values)

    predicted = fitted.predict(
        data_type="portfolio",
        mean_factor=mean_factor,
    )

    assert predicted.shape == expected.shape

    assert_allclose(
        predicted,
        expected.to_numpy(),
        atol=1e-6,
        rtol=1e-6,
    )


def test_prediction_uses_supplied_portfolio_weights(
    panel,
    fitted,
):
    weights = 0.5 * fitted.W

    expected = 0.5 * panel.portfolios(panel.y)

    predicted = fitted.predict(
        W=weights,
        data_type="portfolio",
    )

    assert_allclose(
        predicted,
        expected.to_numpy(),
        atol=1e-6,
        rtol=1e-6,
    )


def test_labeled_panel_predictions(panel, fitted):
    predicted = fitted.predict(
        X=panel.X,
        label_ind=True,
    )

    assert isinstance(predicted, (pd.Series, pd.DataFrame))
    assert predicted.index.equals(panel.X.index)

    assert_allclose(
        predicted.to_numpy().reshape(-1),
        panel.y.to_numpy(),
        atol=1e-6,
        rtol=1e-6,
    )


@pytest.mark.parametrize("use_stored_data", [False, True])
def test_labeled_portfolio_predictions(
    panel,
    fitted,
    use_stored_data,
):
    X = None if use_stored_data else panel.X

    predicted = fitted.predict(
        X=X,
        data_type="portfolio",
        label_ind=True,
    )

    expected = panel.portfolios(panel.y)

    assert isinstance(predicted, pd.DataFrame)
    assert predicted.index.equals(expected.index)
    assert predicted.columns.equals(expected.columns)

    assert_allclose(
        predicted.to_numpy(),
        expected.to_numpy(),
        atol=1e-6,
        rtol=1e-6,
    )


@pytest.mark.parametrize("data_type", ["panel", "portfolio"])
def test_prediction_rejects_incompatible_date_count(
    panel,
    fitted,
    data_type,
):
    dates = panel.X.index.get_level_values("year")

    subset = panel.X.loc[dates != dates.max()]

    with pytest.raises(ValueError, match="date shape"):
        fitted.predict(
            X=subset,
            data_type=data_type,
            mean_factor=False,
        )


@pytest.mark.parametrize("mean_factor", [False, True])
def test_out_of_sample_prediction(
    panel,
    estimator,
    mean_factor,
):
    dates = panel.X.index.get_level_values("year")
    holdout = dates == dates.max()

    X_train = panel.X.loc[~holdout]
    y_train = panel.y.loc[~holdout]

    X_test = panel.X.loc[holdout]
    y_test = panel.y.loc[holdout]

    model = estimator().fit(
        X_train,
        y_train,
        quiet=True,
    )

    predicted = model.predictOOS(
        X=X_test,
        y=y_test,
        mean_factor=mean_factor,
    )

    if mean_factor:
        historical_mean = panel.factors[:, :-1].mean(axis=1)

        expected = (
            X_test.to_numpy()
            @ panel.gamma
            @ historical_mean
        )
    else:
        expected = y_test.to_numpy()

    assert predicted.shape == expected.shape

    assert_allclose(
        predicted,
        expected,
        atol=1e-6,
        rtol=1e-6,
    )


def test_mean_factor_forecast_is_independent_of_future_targets(
    panel,
    estimator,
):
    dates = panel.X.index.get_level_values("year")
    holdout = dates == dates.max()

    model = estimator().fit(
        panel.X.loc[~holdout],
        panel.y.loc[~holdout],
        quiet=True,
    )

    X_test = panel.X.loc[holdout]
    y_test = panel.y.loc[holdout]

    first = model.predictOOS(
        X=X_test,
        y=y_test,
        mean_factor=True,
    )

    second = model.predictOOS(
        X=X_test,
        y=100.0 * y_test,
        mean_factor=True,
    )

    assert_allclose(
        first,
        second,
        atol=1e-10,
        equal_nan=False,
    )