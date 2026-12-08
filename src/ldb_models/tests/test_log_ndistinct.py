import numpy as np

from ldb_models.models.zeroshot.postgres_plan_batching import _signed_log_features


def test_signed_log_only_changes_ndistinct_and_preserves_sign():
    features = np.array([[4200.0, 7.0, -3.0], [-4200.0, 11.0, 0.0]])
    transformed = _signed_log_features(
        features, ["n_distinct", "avg_width", "correlation"], "n_distinct"
    )
    assert transformed[0, 0] == np.log1p(4200.0)
    assert transformed[1, 0] == -np.log1p(4200.0)
    np.testing.assert_array_equal(transformed[:, 1:], features[:, 1:])
    np.testing.assert_array_equal(features[:, 0], [4200.0, -4200.0])


def test_signed_log_handles_empty_features():
    features = np.zeros((0, 2), dtype=np.float32)
    transformed = _signed_log_features(
        features, ["avg_width", "n_distinct"], "n_distinct"
    )
    assert transformed.shape == (0, 2)
