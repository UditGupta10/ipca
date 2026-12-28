import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal


@pytest.mark.parametrize("data_type", ["panel", "portfolio"])
def test_unbalanced_panel(
    panel,
    estimator,
    data_type,
):
    keep = np.ones(len(panel.X), dtype=bool)

    keep[[0, 1, 2, 13, 20, 41, 42, 67]] = False

    X = panel.X.loc[keep]
    y = panel.y.loc[keep]

    model = estimator().fit(
        X,
        y,
        data_type=data_type,
        quiet=True,
    )

    predicted = model.predict(X=X)

    assert predicted.shape == y.shape

    assert_allclose(
        predicted,
        y.to_numpy(),
        atol=1e-6,
        rtol=1e-6,
    )


def test_portfolio_construction_with_missing_observations(
    noisy,
    estimator,
):
    keep = np.ones(len(noisy.X), dtype=bool)

    keep[[0, 3, 8, 19, 20, 32, 44, 53]] = False

    X = noisy.X.loc[keep]
    y = noisy.y.loc[keep]

    model = estimator().fit(
        X,
        y,
        quiet=True,
    )

    for t, (date, block) in enumerate(
        X.groupby(level="year", sort=True)
    ):
        X_t = block.to_numpy()
        y_t = y.loc[block.index].to_numpy()

        expected_q = X_t.T @ y_t / len(block)
        expected_w = X_t.T @ X_t / len(block)

        assert model.metad["dates"][t] == date
        assert model.val_obs[t] == len(block)

        assert_allclose(
            model.Q[:, t],
            expected_q,
            atol=1e-10,
        )

        assert_allclose(
            model.W[:, :, t],
            expected_w,
            atol=1e-10,
        )


@pytest.mark.parametrize("dtype", ["float64", "Float64"])
def test_nan_rows_equivalent_to_explicit_removal(
    noisy,
    estimator,
    dtype,
):
    X = noisy.X.astype(dtype).copy()

    X.iloc[[1, 11, 25], 0] = np.nan
    X.iloc[[2, 11, 45], 2] = np.nan

    complete = X.notna().all(axis=1)

    clean_X = noisy.X.loc[complete]
    clean_y = noisy.y.loc[complete]

    automatic = estimator().fit(
        X,
        noisy.y,
        quiet=True,
    )

    manual = estimator().fit(
        clean_X,
        clean_y,
        quiet=True,
    )

    assert_array_equal(
        automatic.val_obs,
        manual.val_obs,
    )

    assert_array_equal(
        automatic.indices,
        manual.indices,
    )

    assert_allclose(
        automatic.predict(X=clean_X),
        manual.predict(X=clean_X),
        atol=1e-7,
        rtol=1e-7,
        equal_nan=False,
    )


@pytest.mark.parametrize("mean_factor", [False, True])
def test_prediction_preserves_missing_row_positions(
    panel,
    fitted,
    mean_factor,
):
    X = panel.X.copy()

    missing_rows = [2, 5, 17, 60]

    X.iloc[missing_rows, 0] = np.nan

    values = (
        panel.mean_prediction
        if mean_factor
        else panel.y
    )

    expected = values.to_numpy(copy=True)
    expected[missing_rows] = np.nan

    predicted = fitted.predict(
        X=X,
        mean_factor=mean_factor,
    )

    assert predicted.shape == expected.shape

    assert_allclose(
        predicted,
        expected,
        atol=1e-6,
        rtol=1e-6,
        equal_nan=True,
    )


def test_out_of_sample_missing_characteristics(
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

    X_test = panel.X.loc[holdout].copy()
    y_test = panel.y.loc[holdout]

    mean_factor = panel.factors[:, :-1].mean(axis=1)

    expected = (
        X_test.to_numpy()
        @ panel.gamma
        @ mean_factor
    )

    missing_rows = [1, 5]

    X_test.iloc[missing_rows, 1] = np.nan
    expected[missing_rows] = np.nan

    predicted = model.predictOOS(
        X=X_test,
        y=y_test,
        mean_factor=True,
    )

    assert predicted.shape == expected.shape

    assert_allclose(
        predicted,
        expected,
        atol=1e-6,
        rtol=1e-6,
        equal_nan=True,
    )