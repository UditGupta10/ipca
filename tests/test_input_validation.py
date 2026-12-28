import numpy as np
import pytest


def test_missing_characteristics(panel, estimator):
    with pytest.raises(ValueError, match="panel input"):
        estimator().fit(None, panel.y)


def test_one_dimensional_characteristics(panel, estimator):
    X = panel.X.to_numpy()[:, 0]

    with pytest.raises(ValueError, match="two-dimensional"):
        estimator().fit(
            X,
            panel.y.to_numpy(),
            indices=panel.indices,
        )


@pytest.mark.parametrize("case", ["short", "column"])
def test_invalid_target_shape(panel, estimator, case):
    y = panel.y.to_numpy()

    if case == "short":
        y = y[:-1]
    else:
        y = y[:, None]

    with pytest.raises(ValueError, match="one value per row"):
        estimator().fit(
            panel.X.to_numpy(),
            y,
            indices=panel.indices,
        )


@pytest.mark.parametrize(
    "case",
    ["missing", "flat", "short", "extra_column"],
)
def test_invalid_numpy_indices(panel, estimator, case):
    indices = panel.indices

    invalid = {
        "missing": None,
        "flat": indices[:, 0],
        "short": indices[:-1],
        "extra_column": np.column_stack(
            (indices, np.ones(len(indices)))
        ),
    }

    with pytest.raises(ValueError, match="entity-time pair"):
        estimator().fit(
            panel.X.to_numpy(),
            panel.y.to_numpy(),
            indices=invalid[case],
        )


def test_misaligned_pandas_indices(panel, estimator):
    reversed_y = panel.y.iloc[::-1]

    with pytest.raises(ValueError, match="identical indices"):
        estimator().fit(panel.X, reversed_y)


def test_dataframe_requires_entity_time_index(panel, estimator):
    X = panel.X.reset_index(drop=True)

    with pytest.raises(ValueError, match="entity-time pair"):
        estimator().fit(X, panel.y.to_numpy())


@pytest.mark.parametrize(
    "n_factors, intercept",
    [
        (4, False),
        (3, True),
    ],
)
def test_insufficient_characteristics(
    panel,
    estimator,
    n_factors,
    intercept,
):
    model = estimator(
        n_factors=n_factors,
        intercept=intercept,
    )

    with pytest.raises(ValueError, match="number of factors"):
        model.fit(panel.X, panel.y)


def test_psf_requires_matching_dates(panel, estimator):
    invalid_psf = panel.factors[:, :-1]

    with pytest.raises(ValueError, match="PSF observations"):
        estimator().fit(
            panel.X,
            panel.y,
            PSF=invalid_psf,
        )


def test_unsupported_fit_data_type(panel, estimator):
    with pytest.raises(ValueError, match="Unsupported ALS method"):
        estimator().fit(
            panel.X,
            panel.y,
            data_type="invalid",
            quiet=True,
        )


def test_unsupported_prediction_data_type(fitted):
    with pytest.raises(ValueError, match="Unsupported data_type"):
        fitted.predict(data_type="invalid")


def test_unsupported_score_data_type(panel, fitted):
    with pytest.raises(ValueError, match="Unsupported data_type"):
        fitted.score(
            panel.X,
            panel.y,
            data_type="invalid",
        )


def test_fit_path_rejects_portfolio_estimation(panel, estimator):
    with pytest.raises(ValueError, match="Unsupported data_type"):
        estimator().fit_path(
            panel.X,
            panel.y,
            data_type="portfolio",
        )