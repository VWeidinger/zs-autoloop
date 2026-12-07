from ldb_models.classes.model_config_helper import get_model_config
from ldb_models.training.featurizations import (
    PostgresTrueCardDetail,
    PostgresTrueCardWithIsIndexCond,
)


def test_true_card_index_condition_featurization_is_one_factor_extension():
    assert (
        PostgresTrueCardWithIsIndexCond.PLAN_FEATURES
        == PostgresTrueCardDetail.PLAN_FEATURES
    )
    assert PostgresTrueCardWithIsIndexCond.FILTER_FEATURES == [
        "operator",
        "is_index_cond",
    ]


def test_model_type_selects_true_card_index_condition_featurization():
    config = get_model_config(
        "pm-zeroshot-PostgresTrueCardWithIsIndexCond-epochs1",
        dict(device="cpu", seed=9, version=0, num_workers=0),
    )
    assert config.featurization is PostgresTrueCardWithIsIndexCond
