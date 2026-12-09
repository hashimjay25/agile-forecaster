import numpy as np

from agile.models.lgbm import ordered_quantiles
from agile.models.metrics import evaluate


def test_crossing_is_sorted_without_clipping_negative_prices():
    actual = ordered_quantiles(np.array([[10.0, -5.0, 0.0], [1.0, 2.0, 3.0]]))
    np.testing.assert_array_equal(actual[0], [-5, 0, 10])
    assert (np.diff(actual, axis=1) >= 0).all()


def test_metrics_have_known_coverage():
    import pandas as pd

    frame = pd.DataFrame(
        {
            "target_slot": pd.date_range("2026-01-01T16:00Z", periods=4, freq="30min"),
            "actual": [0.0, 1.0, 2.0, 9.0],
            "p10": [-1.0] * 4,
            "p50": [1.0] * 4,
            "p90": [3.0] * 4,
        }
    )
    result = evaluate(frame, ["p50"], "Europe/London")
    assert result["interval"]["coverage"] == 0.75
    assert result["p50"]["mae"] == 2.5
