from ldb_models.models.zeroshot.encoding import encode
from ldb_models.training.preprocessing.feature_statistics import FeatureType


def test_encode_accepts_lowercase_boolean_statistics_keys():
    statistics = {
        "is_index_cond": {
            "type": str(FeatureType.categorical),
            "value_dict": {"false": 0, "true": 1},
        }
    }

    assert encode("is_index_cond", {"is_index_cond": False}, statistics) == 0
    assert encode("is_index_cond", {"is_index_cond": True}, statistics) == 1
