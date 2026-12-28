import pytest
from sklearn.base import clone

from ipca import InstrumentedPCA


@pytest.mark.parametrize(
    "parameters, expected_error",
    [
        ({"n_factors": 0}, ValueError),
        ({"n_factors": -1}, ValueError),
        ({"n_factors": 1.5}, ValueError),
        ({"n_factors": "2"}, ValueError),
        ({"intercept": "invalid"}, NotImplementedError),
        ({"intercept": 1}, NotImplementedError),
        ({"iter_tol": 1.0}, ValueError),
        ({"iter_tol": 2.0}, ValueError),
        ({"iter_tol": "invalid"}, ValueError),
        ({"alpha": -0.1}, ValueError),
        ({"l1_ratio": -0.1}, ValueError),
        ({"l1_ratio": 1.1}, ValueError),
    ],
)
def test_invalid_constructor_parameters(parameters, expected_error):
    with pytest.raises(expected_error):
        InstrumentedPCA(**parameters)


def test_sklearn_clone_preserves_parameters(fitted):
    duplicate = clone(fitted)

    assert duplicate.get_params() == fitted.get_params()
    assert not hasattr(duplicate, "Gamma")
    assert not hasattr(duplicate, "Factors")


def test_set_params_changes_subsequent_estimation(make_panel, estimator):
    data = make_panel(n_factors=2)

    model = estimator(n_factors=1)
    model.set_params(n_factors=2)

    model.fit(data.X, data.y, quiet=True)

    gamma, factors = model.get_factors()

    assert gamma.shape == (3, 2)
    assert factors.shape == (2, 8)