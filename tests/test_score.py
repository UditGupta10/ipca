import numpy as np
import pytest


def calculate_r2(actual, predicted):
    actual = np.asarray(actual)
    predicted = np.asarray(predicted)

    residual_sum = np.sum(
        (actual - predicted) ** 2,
        axis=0,
    )

    total_sum = np.sum(
        (actual - actual.mean(axis=0)) ** 2,
        axis=0,
    )

    return np.mean(1.0 - residual_sum / total_sum)


@pytest.mark.parametrize("data_type", ["panel", "portfolio"])
@pytest.mark.parametrize("mean_factor", [False, True])
def test_score_matches_independent_calculation(
    panel,
    fitted,
    data_type,
    mean_factor,
):
    observed = (
        panel.y
        + 0.2 * panel.X["size"]
        + 0.1
    )

    expected_prediction = (
        panel.mean_prediction
        if mean_factor
        else panel.y
    )

    if data_type == "portfolio":
        actual_values = panel.portfolios(observed)
        predicted_values = panel.portfolios(expected_prediction)
    else:
        actual_values = observed
        predicted_values = expected_prediction

    expected_score = calculate_r2(
        actual_values,
        predicted_values,
    )

    actual_score = fitted.score(
        X=panel.X,
        y=observed,
        data_type=data_type,
        mean_factor=mean_factor,
    )

    assert np.isfinite(actual_score)

    assert actual_score == pytest.approx(
        expected_score,
        abs=1e-6,
        rel=1e-6,
    )


@pytest.mark.parametrize("data_type", ["panel", "portfolio"])
def test_score_uses_stored_targets_when_omitted(
    noisy,
    estimator,
    data_type,
):
    model = estimator().fit(
        noisy.X,
        noisy.y,
        quiet=True,
    )

    explicit = model.score(
        noisy.X,
        noisy.y,
        data_type=data_type,
    )

    implicit = model.score(
        noisy.X,
        data_type=data_type,
    )

    assert implicit == pytest.approx(explicit, abs=1e-10)


def test_score_can_be_negative(panel, fitted):
    reversed_targets = -panel.y

    score = fitted.score(
        panel.X,
        reversed_targets,
    )

    assert score < 0.0


def test_numpy_and_pandas_scores_agree(noisy, estimator):
    model = estimator().fit(
        noisy.X,
        noisy.y,
        quiet=True,
    )

    pandas_score = model.score(
        noisy.X,
        noisy.y,
    )

    numpy_score = model.score(
        noisy.X.to_numpy(),
        noisy.y.to_numpy(),
        indices=noisy.indices,
    )

    assert pandas_score == pytest.approx(
        numpy_score,
        abs=1e-10,
    )