from functools import partial

import numpy as np
import pytest
from numpy.testing import assert_array_equal


# Prevent an indefinitely repeated singular bootstrap draw from
# hanging a test on these deliberately full-rank datasets.
pytestmark = pytest.mark.filterwarnings(
    "error:Encountered singularity in bootstrap iteration"
)


@pytest.fixture(params=["alpha", "beta", "delta"])
def bootstrap_case(request, make_panel, estimator):
    case = request.param

    include_intercept = case == "alpha"

    data = make_panel(
        intercept=include_intercept,
        noise=0.05,
    )

    psf = (
        data.factors.copy()
        if case == "delta"
        else None
    )

    model = estimator(
        intercept=include_intercept,
    ).fit(
        data.X,
        data.y,
        PSF=psf,
        quiet=True,
    )

    if case == "alpha":
        run = model.BS_Walpha
    elif case == "beta":
        run = partial(model.BS_Wbeta, [0, 1])
    else:
        run = model.BS_Wdelta

    return model, run


def test_bootstrap_pvalue_uses_correct_tail(
    bootstrap_case,
    monkeypatch,
    unchanged_fit,
):
    model, run = bootstrap_case

    scales = iter([0.25, 0.50, 2.00, 0.75])

    def controlled_refit(**kwargs):
        gamma = model.Gamma * next(scales)
        return gamma, model.Factors.copy()

    monkeypatch.setattr(
        model,
        "_fit_ipca",
        controlled_refit,
    )

    with unchanged_fit(model):
        pvalue = run(
            ndraws=4,
            n_jobs=1,
        )

    # Exactly one of the four squared statistics is larger
    # than the statistic from the original fitted model.
    assert pvalue == pytest.approx(0.25)


@pytest.mark.slow
def test_real_bootstrap_is_valid_and_reproducible(
    bootstrap_case,
    unchanged_fit,
):
    model, run = bootstrap_case

    draws = 5

    with unchanged_fit(model):
        np.random.seed(1729)

        first = run(
            ndraws=draws,
            n_jobs=1,
        )

        np.random.seed(1729)

        second = run(
            ndraws=draws,
            n_jobs=1,
        )

    assert np.isfinite(first)
    assert 0.0 <= first <= 1.0

    assert first * draws == pytest.approx(
        round(first * draws)
    )

    assert second == pytest.approx(first)


@pytest.mark.slow
def test_bootstrap_preserves_global_random_state(
    bootstrap_case,
):
    _, run = bootstrap_case

    expected = np.random.RandomState(
        12345
    ).random_sample(5)

    np.random.seed(12345)

    run(
        ndraws=2,
        n_jobs=1,
    )

    actual = np.random.random_sample(5)

    assert_array_equal(
        actual,
        expected,
    )


@pytest.mark.slow
def test_beta_bootstrap_accepts_integer_index(
    noisy,
    estimator,
):
    model = estimator().fit(
        noisy.X,
        noisy.y,
        quiet=True,
    )

    np.random.seed(42)

    scalar_result = model.BS_Wbeta(
        0,
        ndraws=3,
        n_jobs=1,
    )

    np.random.seed(42)

    list_result = model.BS_Wbeta(
        [0],
        ndraws=3,
        n_jobs=1,
    )

    assert scalar_result == pytest.approx(list_result)


def test_alpha_bootstrap_requires_intercept(fitted):
    with pytest.raises(ValueError, match="intercept"):
        fitted.BS_Walpha(ndraws=1)


def test_beta_bootstrap_rejects_intercept(
    make_panel,
    estimator,
):
    data = make_panel(
        intercept=True,
        noise=0.05,
    )

    model = estimator(intercept=True).fit(
        data.X,
        data.y,
        quiet=True,
    )

    with pytest.raises(ValueError, match="intercept"):
        model.BS_Wbeta([0], ndraws=1)


def test_delta_bootstrap_requires_psf(fitted):
    with pytest.raises(ValueError, match="one PSF"):
        fitted.BS_Wdelta(ndraws=1)


def test_delta_bootstrap_rejects_multiple_psfs(
    make_panel,
    estimator,
):
    data = make_panel(n_factors=2)

    model = estimator(n_factors=2).fit(
        data.X,
        data.y,
        PSF=data.factors.copy(),
        quiet=True,
    )

    with pytest.raises(ValueError, match="more than one PSF"):
        model.BS_Wdelta(ndraws=1)


@pytest.mark.parametrize(
    "method, arguments",
    [
        ("BS_Walpha", ()),
        ("BS_Wbeta", ([0],)),
        ("BS_Wdelta", ()),
    ],
)
def test_bootstrap_requires_fitted_model(
    estimator,
    method,
    arguments,
):
    model = estimator(
        intercept=method == "BS_Walpha",
    )

    run = getattr(model, method)

    with pytest.raises(ValueError, match="fitted model"):
        run(*arguments, ndraws=1)


@pytest.mark.parametrize(
    "method, arguments",
    [
        ("BS_Walpha", ()),
        ("BS_Wbeta", ([0],)),
        ("BS_Wdelta", ()),
    ],
)
def test_bootstrap_rejects_regularized_estimation(
    estimator,
    make_panel,
    method,
    arguments,
):
    intercept = method == "BS_Walpha"

    data = make_panel(
        intercept=intercept,
        noise=0.05,
    )

    psf = (
        data.factors.copy()
        if method == "BS_Wdelta"
        else None
    )

    model = estimator(
        alpha=0.01,
        intercept=intercept,
    ).fit(
        data.X,
        data.y,
        PSF=psf,
        quiet=True,
    )

    run = getattr(model, method)

    with pytest.raises(ValueError, match="regularized"):
        run(*arguments, ndraws=1)