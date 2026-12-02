import numpy as np

from ldb_models.models.zeroshot.encoding import (
    add_numerical_scalers,
    apply_feature_scalers,
)
from ldb_models.models.zeroshot.postgres_plan_batching import (
    log_card_scaling_statistics,
)


def test_log_card_scaling_expresses_values_as_decades_from_median():
    statistics = {
        "est_card": {
            "type": "numeric",
            "min": 1.0,
            "max": 1_000_000.0,
            "center": 100.0,
            "scale": 1_000.0,
        }
    }
    add_numerical_scalers(statistics, "robust")

    adjusted = log_card_scaling_statistics(statistics, ["est_card"])
    logged = np.log1p(np.array([[10.0], [100.0], [1000.0]]))
    scaled = apply_feature_scalers(logged, adjusted, ["est_card"])

    expected = (logged - np.log1p(100.0)) / np.log(10.0)
    np.testing.assert_allclose(scaled, expected, rtol=1e-6, atol=1e-7)
    assert statistics["est_card"]["center"] == 100.0
