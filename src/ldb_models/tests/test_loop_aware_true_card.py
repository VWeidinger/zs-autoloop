import math

from ldb_models.classes.model_config_helper import get_model_config
from ldb_models.models.zeroshot.graph_construction import (
    derive_loop_aware_plan_features,
)
from ldb_models.training.featurizations import (
    PostgresTrueCardDetail,
    PostgresTrueCardDetailLogLoops,
    PostgresTrueCardDetailLogRowsPerLoop,
)


def test_loop_features_separate_multiplicity_from_rows_per_loop():
    one_loop = derive_loop_aware_plan_features({"act_card": 1000, "act_loops": 1})
    many_loops = derive_loop_aware_plan_features(
        {"act_card": 1000, "act_loops": 1000}
    )

    assert one_loop["log_num_loops"] == 0
    assert many_loops["log_num_loops"] == 3
    assert one_loop["log_card_per_loop"] == math.log10(1001)
    assert many_loops["log_card_per_loop"] == math.log10(2)


def test_featurization_is_opt_in():
    baseline = get_model_config("pm-zeroshot-PostgresTrueCardDetail", {})
    loop_aware = get_model_config(
        "pm-zeroshot-PostgresTrueCardDetailLogLoops", {}
    )

    assert baseline.featurization is PostgresTrueCardDetail
    assert "log_num_loops" not in baseline.featurization.PLAN_FEATURES
    assert loop_aware.featurization is PostgresTrueCardDetailLogLoops
    assert loop_aware.featurization.PLAN_FEATURES[-2:] == [
        "log_num_loops",
        "log_card_per_loop",
    ]

    rows_per_loop = get_model_config(
        "pm-zeroshot-PostgresTrueCardDetailLogRowsPerLoop", {}
    )
    assert rows_per_loop.featurization is PostgresTrueCardDetailLogRowsPerLoop
    assert rows_per_loop.featurization.PLAN_FEATURES[-1:] == [
        "log_card_per_loop"
    ]
