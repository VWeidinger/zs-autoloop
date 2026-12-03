import numpy as np

from ldb_models.models.zeroshot.encoding import (
    add_card_free_feature_statistics,
    card_free_literal_hash,
)
from ldb_models.training.featurizations import PostgresCardFreeDetail


def test_card_free_plan_features_exclude_cardinality_derivatives():
    forbidden = {"est_card", "est_children_card", "act_card", "act_children_card"}
    all_features = set(
        PostgresCardFreeDetail.PLAN_FEATURES
        + PostgresCardFreeDetail.FILTER_FEATURES
        + PostgresCardFreeDetail.COLUMN_FEATURES
        + PostgresCardFreeDetail.TABLE_FEATURES
    )
    assert all_features.isdisjoint(forbidden)


def test_literal_hash_is_stable_fixed_width_and_normalized():
    first = card_free_literal_hash("unseen literal")
    second = card_free_literal_hash("unseen literal")
    np.testing.assert_array_equal(first, second)
    assert first.shape == (16,)
    np.testing.assert_allclose(first.sum(), 1.0)


def test_synthetic_literal_statistics_do_not_depend_on_data():
    statistics = {}
    add_card_free_feature_statistics(statistics)
    assert len(statistics) == 16
    assert all(v["center"] == 0.0 and v["scale"] == 1.0 for v in statistics.values())
