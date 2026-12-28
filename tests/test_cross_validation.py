import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from sklearn.model_selection import GroupKFold


@pytest.mark.parametrize(
    "n_jobs",
    [
        1,
        pytest.param(2, marks=pytest.mark.slow),
    ],
)
def test_group_cross_validation_matches_analytical_errors(
    estimator,
    n_jobs,
):
    slopes = np.array([
        0.3, 0.5, 0.7, 0.9, 1.1, 1.3,
    ])

    factor = np.array([
        -1.0, 1.0, 1.0, 1.0,
    ])

    firms = np.repeat(
        np.arange(len(slopes)),
        len(factor),
    )

    periods = np.tile(
        np.arange(len(factor)),
        len(slopes),
    )

    indices = np.column_stack((
        firms + 100,
        periods + 2000,
    ))

    X = np.ones((len(firms), 1))
    y = slopes[firms] * factor[periods]

    alphas = np.array([0.25, 0.0, 1.5])

    model = estimator(l1_ratio=1.0)

    actual = model.fit_path(
        X,
        y,
        indices=indices,
        PSF=factor[None, :],
        alpha_l=alphas,
        n_splits=3,
        n_jobs=n_jobs,
        backend="threading",
        fit_intercept=False,
        quiet=True,
    )

    assert actual.shape == (len(alphas), 4)

    assert_array_equal(
        actual[:, 0],
        alphas,
    )

    splitter = GroupKFold(n_splits=3)

    for column, (train, test) in enumerate(
        splitter.split(X, groups=firms),
        start=1,
    ):
        training_slope = slopes[firms[train]].mean()

        # The interaction has unit second moment, so the Lasso
        # coefficient is the soft-thresholded training slope.
        coefficients = np.maximum(
            training_slope - alphas,
            0.0,
        )

        predictions = factor.mean() * coefficients

        expected_mse = np.mean(
            (y[test, None] - predictions[None, :]) ** 2,
            axis=0,
        )

        assert_allclose(
            actual[:, column],
            expected_mse,
            atol=1e-7,
            rtol=1e-7,
        )


@pytest.mark.slow
def test_latent_factor_cross_validation(
    noisy,
    estimator,
    unchanged_fit,
):
    model = estimator().fit(
        noisy.X,
        noisy.y,
        quiet=True,
    )

    alphas = np.array([0.0, 0.02])

    with unchanged_fit(model):
        path = model.fit_path(
            noisy.X,
            noisy.y,
            alpha_l=alphas,
            n_splits=3,
            quiet=True,
        )

    assert path.shape == (2, 4)

    assert_array_equal(
        path[:, 0],
        alphas,
    )

    assert np.isfinite(path).all()
    assert np.all(path[:, 1:] >= 0.0)

    groups = noisy.indices[:, 0]
    splitter = GroupKFold(n_splits=3)

    for column, (train, test) in enumerate(
        splitter.split(noisy.X, groups=groups),
        start=1,
    ):
        train_model = estimator().fit(
            noisy.X.iloc[train],
            noisy.y.iloc[train],
            data_type="panel",
            quiet=True,
        )

        predicted = train_model.predict(
            X=noisy.X.iloc[test],
            mean_factor=True,
        )

        actual = noisy.y.iloc[test].to_numpy()

        expected_mse = np.mean(
            (actual - predicted) ** 2
        )

        assert path[0, column] == pytest.approx(
            expected_mse,
            abs=1e-7,
            rel=1e-7,
        )


def test_fit_path_accepts_python_list(panel, estimator):
    alphas = [0.0, 0.01]

    result = estimator().fit_path(
        panel.X,
        panel.y,
        alpha_l=alphas,
        n_splits=2,
        quiet=True,
    )

    assert result.shape == (2, 3)

    assert_array_equal(
        result[:, 0],
        alphas,
    )


def test_cross_validation_rejects_too_many_folds(
    panel,
    estimator,
):
    n_entities = panel.X.index.get_level_values(
        "firm"
    ).nunique()

    with pytest.raises(ValueError):
        estimator().fit_path(
            panel.X,
            panel.y,
            alpha_l=np.array([0.0]),
            n_splits=n_entities + 1,
            quiet=True,
        )