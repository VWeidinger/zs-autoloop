from ldb_models.models.zeroshot.encoding import parse_predicates


class _Features:
    FILTER_FEATURES = ["operator"]
    COLUMN_FEATURES = ["n_distinct"]


def _statistics():
    return {
        "operator": {
            "type": "categorical",
            "no_vals": 3,
            "value_dict": {"AND": 0, "=": 1, ">=": 2},
        },
        "n_distinct": {"type": "numeric"},
    }


def test_set_encoding_connects_atomic_predicates_directly_to_plan():
    predicate = {
        "operator": "AND",
        "children": [
            {"operator": "=", "col_id": 0},
            {"operator": ">=", "col_id": 1},
        ],
    }
    filter_to_plan, intra = [], []
    predicate_features, depths, logical = [], [], []
    parse_predicates(
        [{"n_distinct": 10}, {"n_distinct": 20}],
        _statistics(),
        predicate,
        filter_to_plan,
        column_to_filter_edges=[],
        plan_featurization=_Features,
        predicate_col_features=predicate_features,
        predicate_depths=depths,
        intra_predicate_edges=intra,
        logical_preds=logical,
        column_features=[],
        column_idx={},
        run_file_id=0,
        plan_node_id=7,
        predicate_set_encoding=True,
        set_plan_node_id=7,
    )
    assert filter_to_plan == [(1, 7), (2, 7)]
    assert intra == []
    assert logical == [True, False, False]
