from datetime import datetime, timezone

import pytest

from ml_sentinel.data.generator import DataScenario, generate_data
from ml_sentinel.drift.detector import (
    detect_drift,
    detect_prediction_drift,
)


def test_normal_data_has_no_drift():
    start_time = datetime(
        2026,
        1,
        1,
        tzinfo=timezone.utc,
    )

    reference = generate_data(
        n_samples=1000,
        scenario=DataScenario.NORMAL,
        seed=42,
        start_time=start_time,
    )

    production = generate_data(
        n_samples=1000,
        scenario=DataScenario.NORMAL,
        seed=43,
        start_time=start_time,
    )

    result = detect_drift(
        reference,
        production,
    )

    assert result["drift_detected"] is False


def test_drifted_data_is_detected():
    start_time = datetime(
        2026,
        1,
        1,
        tzinfo=timezone.utc,
    )

    reference = generate_data(
        n_samples=1000,
        scenario=DataScenario.NORMAL,
        seed=42,
        start_time=start_time,
    )

    production = generate_data(
        n_samples=1000,
        scenario=DataScenario.DRIFT,
        seed=43,
        start_time=start_time,
    )

    result = detect_drift(
        reference,
        production,
    )

    assert result["drift_detected"] is True
    assert result["drifted_feature_count"] >= 2


def test_missing_production_values_are_reported_as_feature_drift():
    reference = generate_data(
        n_samples=1000,
        scenario=DataScenario.NORMAL,
        seed=42,
    )
    production = generate_data(
        n_samples=1000,
        scenario=DataScenario.NORMAL,
        seed=43,
    )
    production.loc[:100, "temperature"] = float("nan")

    result = detect_drift(reference, production)

    assert result["features"]["temperature"]["drift_detected"] is True
    assert result["drifted_feature_count"] >= 1
    assert result["drift_detected"] is (
        result["drift_share"] >= result["drift_share_threshold"]
    )


def test_drift_result_contains_all_features():
    start_time = datetime(
        2026,
        1,
        1,
        tzinfo=timezone.utc,
    )

    reference = generate_data(
        n_samples=500,
        scenario=DataScenario.NORMAL,
        seed=42,
        start_time=start_time,
    )

    production = generate_data(
        n_samples=500,
        scenario=DataScenario.DRIFT,
        seed=43,
        start_time=start_time,
    )

    result = detect_drift(
        reference,
        production,
    )

    assert set(result["features"]) == {
        "temperature",
        "pressure",
        "vibration",
        "load",
    }
    assert result["drift_share_threshold"] == 0.5
    assert result["feature_drift_threshold"] == 0.1
    for feature in result["features"].values():
        assert set(feature) == {
            "drift_score",
            "drift_detected",
            "drift_threshold",
        }


@pytest.mark.parametrize(
    ("feature_threshold", "share_threshold"),
    [
        (0.0, 0.5),
        (1.1, 0.5),
        (0.1, 0.0),
        (0.1, 1.1),
    ],
)
def test_drift_rejects_invalid_thresholds(
    feature_threshold,
    share_threshold,
):
    reference = generate_data(n_samples=100, seed=42)
    production = generate_data(n_samples=100, seed=43)

    with pytest.raises(ValueError):
        detect_drift(
            reference,
            production,
            feature_drift_threshold=feature_threshold,
            drift_share_threshold=share_threshold,
        )


def test_prediction_drift_detects_distribution_change():
    import pandas as pd

    reference = pd.Series([0] * 100)
    production = pd.Series([1] * 100)

    result = detect_prediction_drift(reference, production)

    assert result["drift_detected"] is True
    assert result["drift_score"] is not None
    assert result["drift_threshold"] == 0.1


def test_prediction_drift_rejects_empty_data():
    import pandas as pd

    with pytest.raises(ValueError, match="non-empty"):
        detect_prediction_drift(
            pd.Series(dtype=int),
            pd.Series([0, 1]),
        )


def _single_feature_shift(n_samples):
    reference = generate_data(n_samples=n_samples, seed=10)
    production = generate_data(n_samples=n_samples, seed=10)
    production["temperature"] = production["temperature"] + 25
    return reference, production


def test_p_value_feature_drift_flags_the_shifted_feature():
    # References of at most 1000 rows use a K-S test, which reports
    # p-values where lower values indicate drift.
    reference, production = _single_feature_shift(500)

    result = detect_drift(reference, production)
    features = result["features"]

    assert features["temperature"]["drift_detected"] is True
    assert features["temperature"]["drift_score"] > 0.95
    assert features["temperature"]["drift_threshold"] == pytest.approx(0.95)
    for name in ("pressure", "vibration", "load"):
        assert features[name]["drift_detected"] is False
        assert features[name]["drift_score"] < features[name]["drift_threshold"]
    assert result["drifted_feature_count"] == 1


def test_distance_feature_drift_flags_the_shifted_feature():
    # Larger references use a distance score, where higher values
    # indicate drift.
    reference, production = _single_feature_shift(2000)

    result = detect_drift(reference, production)
    features = result["features"]

    assert features["temperature"]["drift_detected"] is True
    assert features["temperature"]["drift_threshold"] == 0.1
    for name in ("pressure", "vibration", "load"):
        assert features[name]["drift_detected"] is False
    assert result["drifted_feature_count"] == 1
