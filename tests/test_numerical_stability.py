import numpy as np
import pytest
from numpy.testing import assert_allclose


@pytest.mark.parametrize("data_type", ["panel", "portfolio"])
def test_repeated_estimation_is_reproducible(
    noisy,
    estimator,
    data_type,
):
    first = estimator().fit(
        noisy.X,
        noisy.y,
        data_type=data_type,
        quiet=True,
    )

    second = estimator().fit(
        noisy.X,
        noisy.y,
        data_type=data_type,
        quiet=True,
    )

    assert_allclose(
        first.predict(),
        second.predict(),
        atol=1e-8,
        rtol=1e-8,
        equal_nan=False,
    )


@pytest.mark.parametrize("data_type", ["panel", "portfolio"])
def test_estimation_is_invariant_to_row_order(
    noisy,
    estimator,
    data_type,
):
    rng = np.random.default_rng(17)

    order = rng.permutation(len(noisy.X))

    original = estimator().fit(
        noisy.X,
        noisy.y,
        data_type=data_type,
        quiet=True,
    )

    shuffled = estimator().fit(
        noisy.X.iloc[order],
        noisy.y.iloc[order],
        data_type=data_type,
        quiet=True,
    )

    assert_allclose(
        original.predict(X=noisy.X),
        shuffled.predict(X=noisy.X),
        atol=1e-6,
        rtol=1e-6,
        equal_nan=False,
    )


@pytest.mark.parametrize("scale", [0.01, 100.0])
def test_target_scaling_preserves_model_relationship(
    noisy,
    estimator,
    scale,
):
    original = estimator().fit(
        noisy.X,
        noisy.y,
        quiet=True,
    )

    scaled = estimator().fit(
        noisy.X,
        scale * noisy.y,
        quiet=True,
    )

    assert_allclose(
        scaled.predict() / scale,
        original.predict(),
        atol=1e-6,
        rtol=1e-6,
        equal_nan=False,
    )

    original_score = original.score(
        noisy.X,
        noisy.y,
    )

    scaled_score = scaled.score(
        noisy.X,
        scale * noisy.y,
    )

    assert scaled_score == pytest.approx(
        original_score,
        abs=1e-6,
    )


@pytest.mark.parametrize("data_type", ["panel", "portfolio"])
def test_nearly_collinear_characteristics(
    panel,
    estimator,
    data_type,
):
    rng = np.random.default_rng(77)

    X = panel.X.copy()

    X["almost_size"] = (
        X["size"]
        + 1e-3 * rng.standard_normal(len(X))
    )

    model = estimator().fit(
        X,
        panel.y,
        data_type=data_type,
        quiet=True,
    )

    predicted = model.predict()

    assert np.isfinite(model.Gamma).all()
    assert np.isfinite(model.Factors).all()
    assert np.isfinite(predicted).all()

    assert_allclose(
        predicted,
        panel.y.to_numpy(),
        atol=1e-5,
        rtol=1e-5,
    )


def test_panel_estimation_with_rank_deficient_design(
    panel,
    estimator,
):
    X = panel.X.assign(zero_characteristic=0.0)

    model = estimator().fit(
        X,
        panel.y,
        data_type="panel",
        quiet=True,
    )

    assert_allclose(
        model.predict(),
        panel.y.to_numpy(),
        atol=1e-6,
        rtol=1e-6,
    )


def test_portfolio_solver_reports_singular_matrix(
    panel,
    estimator,
):
    X = panel.X.assign(zero_characteristic=0.0)

    with pytest.raises(np.linalg.LinAlgError):
        estimator().fit(
            X,
            panel.y,
            data_type="portfolio",
            quiet=True,
        )