from attr import field


class Featurization:
    PLAN_FEATURES = field()
    FILTER_FEATURES = field()
    COLUMN_FEATURES = field()
    OUTPUT_COLUMN_FEATURES = field()
    TABLE_FEATURES = field()

    SCAN_FEATURES = field()  # White-Mamba Model
    JOIN_FEATURES = field()  # White-Mamba Model


class MambaFeaturization(Featurization):
    SCAN_FEATURES = ["est_card", "est_width", "op_name", "base_table_card", "est_loops"]
    JOIN_FEATURES = [
        "est_card",
        "est_children_card",
        "est_width",
        "op_name",
        "left_child_card",
        "right_child_card",
    ]


class MambaWFilter(MambaFeaturization):
    SCAN_FEATURES = [
        "est_card",
        "est_width",
        "op_name",
        "base_table_card",
        "est_loops",
        "filter_flat_vector",
    ]


class MambaFull(MambaFeaturization):
    JOIN_FEATURES = [
        "est_card",
        "est_children_card",
        "est_width",
        "op_name",
        "left_child_card",
        "right_child_card",
        "left_is_pk",
        "right_is_pk",
    ]
    SCAN_FEATURES = [
        "est_card",
        "est_width",
        "op_name",
        "base_table_card",
        "est_loops",
        "filter_flat_vector",
        "outcols_flat_vector",
    ]


class MambaFullWIdx(MambaFull):
    SCAN_FEATURES = [
        "est_card",
        "est_width",
        "op_name",
        "base_table_card",
        "est_loops",
        "filter_flat_vector",
        "outcols_flat_vector",
        "idxcol_null_frac",
        "idxcol_n_distinct",
    ]


class MambaFullWIdxCor(MambaFull):
    SCAN_FEATURES = [
        "est_card",
        "est_width",
        "op_name",
        "base_table_card",
        "est_loops",
        "filter_flat_vector",
        "outcols_flat_vector",
        "idxcol_null_frac",
        "idxcol_n_distinct",
        "idxcol_correlation",
    ]


class MambaFullWIdxCor2(MambaFull):
    SCAN_FEATURES = [
        "est_card",
        "est_width",
        "op_name",
        "base_table_card",
        "est_loops",
        "filter_flat_vector",
        "outcols_flat_vector",
        "idxcol_null_frac",
        "idxcol_n_distinct",
        "idxcol_correlation",
        "idxcol_correlation_squared",
    ]


class MambaFullWIdxCor2Log(MambaFull):
    SCAN_FEATURES = [
        "est_card_log",
        "est_width",
        "op_name",
        "base_table_card_log",
        "est_loops",
        "filter_flat_vector",
        "outcols_flat_vector",
        "idxcol_null_frac",
        "idxcol_n_distinct",
        "idxcol_correlation",
        "idxcol_correlation_squared",
    ]
    JOIN_FEATURES = [
        "est_card_log",
        "est_children_card_log",
        "est_width",
        "op_name",
        "left_child_card_log",
        "right_child_card_log",
        "left_is_pk",
        "right_is_pk",
    ]


class DACEFeaturization(Featurization):
    PLAN_FEATURES = ["op_name", "pg_cost", "est_card"]


class DACEFeaturizationNoCosts(Featurization):
    PLAN_FEATURES = ["op_name", "est_card"]


class DACEActCardFeaturization(Featurization):
    PLAN_FEATURES = ["op_name", "pg_cost", "act_card"]


class FlatModelFeaturization(Featurization):
    PLAN_FEATURE = "est_card"


class FlatModelActCardFeaturization(Featurization):
    PLAN_FEATURE = "act_card"


class QPPNetFeaturization(Featurization):
    PLAN_FEATURES = ["Plan Width", "Plan Rows", "Total Cost"]
    JOIN_FEATURES = ["Join Type", "Parent Relationship"]
    # ToDo: 'Hash Algorithm' mentioned in the paper, but it is not of given plans
    HASH_FEATURES = ["Hash Buckets", "Peak Memory Usage"]
    SORT_FEATURES = ["Sort Key", "Sort Method"]
    SCAN_FEATURES = ["Relation Name", "Min", "Max", "Mean"]
    INDEX_SCAN_FEATURES = [
        "Relation Name",
        "Index Name",
        "Scan Direction",
        "Min",
        "Max",
        "Mean",
    ]
    AGGREGATE_FEATURES = ["Strategy", "Partial Mode"]

    QPP_NET_OPERATOR_TYPES = {
        "Aggregate": PLAN_FEATURES + AGGREGATE_FEATURES,
        "Sort": PLAN_FEATURES + SORT_FEATURES,
        "Seq Scan": PLAN_FEATURES + SCAN_FEATURES,
        "Index Scan": PLAN_FEATURES + INDEX_SCAN_FEATURES,
        "Index Only Scan": PLAN_FEATURES + INDEX_SCAN_FEATURES,
        "Bitmap Heap Scan": PLAN_FEATURES + SCAN_FEATURES,
        "Bitmap Index Scan": PLAN_FEATURES + ["Index Name"],
        "Join": PLAN_FEATURES + JOIN_FEATURES,
        "Hash": PLAN_FEATURES + HASH_FEATURES,
        "Materialize": PLAN_FEATURES,
        "Gather": PLAN_FEATURES,
        "Gather Merge": PLAN_FEATURES,
        "Parallel Index Only Scan": PLAN_FEATURES + SCAN_FEATURES + INDEX_SCAN_FEATURES,
        "Partial Aggregate": PLAN_FEATURES + AGGREGATE_FEATURES,
        "Parallel Seq Scan": PLAN_FEATURES + SCAN_FEATURES,
        "Parallel Index Scan": PLAN_FEATURES + SCAN_FEATURES + INDEX_SCAN_FEATURES,
        "Finalize Aggregate": PLAN_FEATURES + AGGREGATE_FEATURES,
        "Parallel Bitmap Heap Scan": PLAN_FEATURES + SCAN_FEATURES,
        "Result": PLAN_FEATURES,
    }


class QPPNetNoCostsFeaturization(Featurization):
    PLAN_FEATURES = ["Plan Width", "Plan Rows"]
    JOIN_FEATURES = ["Join Type", "Parent Relationship"]
    HASH_FEATURES = ["Hash Buckets", "Peak Memory Usage"]
    SORT_FEATURES = ["Sort Key", "Sort Method"]
    SCAN_FEATURES = ["Relation Name", "Min", "Max", "Mean"]
    INDEX_SCAN_FEATURES = [
        "Relation Name",
        "Index Name",
        "Scan Direction",
        "Min",
        "Max",
        "Mean",
    ]
    AGGREGATE_FEATURES = ["Strategy", "Partial Mode"]

    QPP_NET_OPERATOR_TYPES = {
        "Aggregate": PLAN_FEATURES + AGGREGATE_FEATURES,
        "Sort": PLAN_FEATURES + SORT_FEATURES,
        "Seq Scan": PLAN_FEATURES + SCAN_FEATURES,
        "Index Scan": PLAN_FEATURES + INDEX_SCAN_FEATURES,
        "Index Only Scan": PLAN_FEATURES + INDEX_SCAN_FEATURES,
        "Bitmap Heap Scan": PLAN_FEATURES + SCAN_FEATURES,
        "Bitmap Index Scan": PLAN_FEATURES + ["Index Name"],
        "Join": PLAN_FEATURES + JOIN_FEATURES,
        "Hash": PLAN_FEATURES + HASH_FEATURES,
        "Materialize": PLAN_FEATURES,
        "Gather": PLAN_FEATURES,
        "Gather Merge": PLAN_FEATURES,
        "Parallel Index Only Scan": PLAN_FEATURES + SCAN_FEATURES + INDEX_SCAN_FEATURES,
        "Partial Aggregate": PLAN_FEATURES + AGGREGATE_FEATURES,
        "Parallel Seq Scan": PLAN_FEATURES + SCAN_FEATURES,
        "Parallel Index Scan": PLAN_FEATURES + SCAN_FEATURES + INDEX_SCAN_FEATURES,
        "Finalize Aggregate": PLAN_FEATURES + AGGREGATE_FEATURES,
        "Parallel Bitmap Heap Scan": PLAN_FEATURES + SCAN_FEATURES,
        "Result": PLAN_FEATURES,
    }


class QPPNetActCardsFeaturization(Featurization):
    PLAN_FEATURES = ["Plan Width", "Actual Rows", "Total Cost"]  # !
    JOIN_FEATURES = ["Join Type", "Parent Relationship"]
    HASH_FEATURES = ["Hash Buckets", "Peak Memory Usage"]
    SORT_FEATURES = ["Sort Key", "Sort Method"]
    SCAN_FEATURES = ["Relation Name", "Min", "Max", "Mean"]
    INDEX_SCAN_FEATURES = [
        "Relation Name",
        "Index Name",
        "Scan Direction",
        "Min",
        "Max",
        "Mean",
    ]
    AGGREGATE_FEATURES = ["Strategy", "Partial Mode"]

    QPP_NET_OPERATOR_TYPES = {
        "Aggregate": PLAN_FEATURES + AGGREGATE_FEATURES,
        "Sort": PLAN_FEATURES + SORT_FEATURES,
        "Seq Scan": PLAN_FEATURES + SCAN_FEATURES,
        "Index Scan": PLAN_FEATURES + INDEX_SCAN_FEATURES,
        "Index Only Scan": PLAN_FEATURES + INDEX_SCAN_FEATURES,
        "Bitmap Heap Scan": PLAN_FEATURES + SCAN_FEATURES,
        "Bitmap Index Scan": PLAN_FEATURES + ["Index Name"],
        "Join": PLAN_FEATURES + JOIN_FEATURES,
        "Hash": PLAN_FEATURES + HASH_FEATURES,
        "Materialize": PLAN_FEATURES,
        "Gather": PLAN_FEATURES,
        "Gather Merge": PLAN_FEATURES,
        "Parallel Index Only Scan": PLAN_FEATURES + SCAN_FEATURES + INDEX_SCAN_FEATURES,
        "Partial Aggregate": PLAN_FEATURES + AGGREGATE_FEATURES,
        "Parallel Seq Scan": PLAN_FEATURES + SCAN_FEATURES,
        "Parallel Index Scan": PLAN_FEATURES + SCAN_FEATURES + INDEX_SCAN_FEATURES,
        "Finalize Aggregate": PLAN_FEATURES + AGGREGATE_FEATURES,
        "Parallel Bitmap Heap Scan": PLAN_FEATURES + SCAN_FEATURES,
        "Result": PLAN_FEATURES,
    }


class PostgresTrueCardDetail(Featurization):
    PLAN_FEATURES = ["act_card", "est_width", "op_name", "act_children_card"]
    FILTER_FEATURES = [
        "operator",
    ]
    COLUMN_FEATURES = [
        "avg_width",
        "correlation",
        "data_type",
        "n_distinct",
        "null_frac",
    ]
    OUTPUT_COLUMN_FEATURES = ["aggregation"]
    TABLE_FEATURES = ["reltuples", "relpages"]

    VARIABLES = {
        "column": COLUMN_FEATURES,
        "table": TABLE_FEATURES,
        "output_column": OUTPUT_COLUMN_FEATURES,
        "filter_column": FILTER_FEATURES + COLUMN_FEATURES,
        "plan": PLAN_FEATURES,
        "logical_pred": FILTER_FEATURES,
    }


class PostgresTrueCardDetailLogLoops(PostgresTrueCardDetail):
    """True-card features with an explicit decomposition of looped rows.

    ``act_card`` follows the parser convention and already contains all loops.
    The two derived features expose the multiplicity and rows per loop
    separately, in log10 units, so a lookup repeated 1,000 times is distinct
    from one lookup returning 1,000 rows.
    """

    PLAN_FEATURES = PostgresTrueCardDetail.PLAN_FEATURES + [
        "log_num_loops",
        "log_card_per_loop",
    ]


class PostgresTrueCardDetailLogRowsPerLoop(PostgresTrueCardDetail):
    """True-card features plus only log rows returned per loop."""

    PLAN_FEATURES = PostgresTrueCardDetail.PLAN_FEATURES + ["log_card_per_loop"]


class PostgresTrueCardMedium(Featurization):
    PLAN_FEATURES = ["act_card", "est_width", "op_name", "act_children_card"]
    FILTER_FEATURES = [
        "operator",
    ]
    COLUMN_FEATURES = ["avg_width", "data_type", "table_size"]
    OUTPUT_COLUMN_FEATURES = ["aggregation"]
    TABLE_FEATURES = ["reltuples", "relpages"]


class PostgresTrueCardCoarse(Featurization):
    PLAN_FEATURES = ["act_card", "est_width", "op_name"]
    FILTER_FEATURES = ["operator"]
    COLUMN_FEATURES = ["avg_width", "data_type"]
    OUTPUT_COLUMN_FEATURES = ["aggregation"]
    TABLE_FEATURES = ["reltuples", "relpages"]


class PostgresEstSystemCardDetail(Featurization):
    PLAN_FEATURES = ["est_card", "est_width", "op_name", "est_children_card"]
    FILTER_FEATURES = ["operator"]
    COLUMN_FEATURES = [
        "avg_width",
        "correlation",
        "data_type",
        "n_distinct",
        "null_frac",
    ]
    OUTPUT_COLUMN_FEATURES = ["aggregation"]
    TABLE_FEATURES = ["reltuples", "relpages"]


class PostgresEstWithNumLoops(PostgresEstSystemCardDetail):
    PLAN_FEATURES = [
        "est_card",
        "est_width",
        "op_name",
        "est_children_card",
        "est_loops",
    ]


class PostgresEstSystemNoCardDetail(Featurization):
    PLAN_FEATURES = ["est_width", "op_name"]
    FILTER_FEATURES = ["operator"]
    COLUMN_FEATURES = [
        "avg_width",
        "correlation",
        "data_type",
        "n_distinct",
        "null_frac",
    ]
    OUTPUT_COLUMN_FEATURES = ["aggregation"]
    TABLE_FEATURES = ["reltuples", "relpages"]


class PostgresEstNoOpname(Featurization):
    PLAN_FEATURES = ["est_card", "est_width", "est_children_card"]
    FILTER_FEATURES = ["operator"]
    COLUMN_FEATURES = [
        "avg_width",
        "correlation",
        "data_type",
        "n_distinct",
        "null_frac",
    ]
    OUTPUT_COLUMN_FEATURES = ["aggregation"]
    TABLE_FEATURES = ["reltuples", "relpages"]


class PostgresEstWithIsIndexCond(PostgresEstSystemCardDetail):
    FILTER_FEATURES = ["operator", "is_index_cond"]


class PostgresEstWithIsJoinCond(PostgresEstSystemCardDetail):
    FILTER_FEATURES = ["operator", "is_join_cond"]


class PostgresEstWithAdditionalFeats(PostgresEstSystemCardDetail):
    FILTER_FEATURES = ["operator", "is_index_cond", "is_join_cond"]
    PLAN_FEATURES = [
        "est_card",
        "est_width",
        "op_name",
        "est_children_card",
        "est_loops",
    ]


class PostgresEstWithCondFlags(PostgresEstSystemCardDetail):
    FILTER_FEATURES = ["operator", "is_index_cond", "is_join_cond"]


class PostgresEstWithPGCost(PostgresEstSystemCardDetail):
    PLAN_FEATURES = ["est_card", "est_width", "op_name", "est_children_card", "pg_cost"]


class PostgresEstSystemCardMedium(Featurization):
    PLAN_FEATURES = ["est_card", "est_width", "op_name", "est_children_card"]
    FILTER_FEATURES = ["operator"]
    COLUMN_FEATURES = ["avg_width", "data_type", "table_size"]
    OUTPUT_COLUMN_FEATURES = ["aggregation"]
    TABLE_FEATURES = ["reltuples", "relpages"]


class PostgresEstSystemCardCoarse(Featurization):
    PLAN_FEATURES = ["est_card", "est_width", "op_name"]
    FILTER_FEATURES = ["operator"]
    COLUMN_FEATURES = ["avg_width", "data_type"]
    OUTPUT_COLUMN_FEATURES = ["aggregation"]
    TABLE_FEATURES = ["reltuples", "relpages"]


class PostgresDeepDBEstSystemCardDetail(Featurization):
    PLAN_FEATURES = ["dd_est_card", "est_width", "op_name", "dd_est_children_card"]
    FILTER_FEATURES = ["operator"]
    COLUMN_FEATURES = [
        "avg_width",
        "correlation",
        "data_type",
        "n_distinct",
        "null_frac",
    ]
    OUTPUT_COLUMN_FEATURES = ["aggregation"]
    TABLE_FEATURES = ["reltuples", "relpages"]


class PostgresTrueCardAblateTableFeats(Featurization):
    PLAN_FEATURES = ["act_card", "est_width", "op_name", "act_children_card"]
    FILTER_FEATURES = ["operator"]
    COLUMN_FEATURES = [
        "avg_width",
        "correlation",
        "data_type",
        "n_distinct",
        "null_frac",
    ]
    OUTPUT_COLUMN_FEATURES = ["aggregation"]
    TABLE_FEATURES = []


class PostgresTrueCardAblateColumnFeats(Featurization):
    PLAN_FEATURES = ["act_card", "est_width", "op_name", "act_children_card"]
    FILTER_FEATURES = ["operator"]
    COLUMN_FEATURES = []
    OUTPUT_COLUMN_FEATURES = ["aggregation"]
    TABLE_FEATURES = ["reltuples", "relpages"]


class PostgresTrueCardAblateOperatorFeats(Featurization):
    PLAN_FEATURES = ["act_card", "est_width", "act_children_card"]
    FILTER_FEATURES = []
    COLUMN_FEATURES = [
        "avg_width",
        "correlation",
        "data_type",
        "n_distinct",
        "null_frac",
    ]
    OUTPUT_COLUMN_FEATURES = []
    TABLE_FEATURES = ["reltuples", "relpages"]


class PostgresTrueCardAblateDataDistributionFeats(Featurization):
    PLAN_FEATURES = ["op_name"]
    FILTER_FEATURES = [
        "operator",
    ]
    COLUMN_FEATURES = [
        "avg_width",
        "correlation",
        "data_type",
        "n_distinct",
        "null_frac",
    ]
    OUTPUT_COLUMN_FEATURES = ["aggregation"]
    TABLE_FEATURES = ["reltuples", "relpages"]


class PostgresTrueCardDecAblationAllFeats(Featurization):
    PLAN_FEATURES = []
    FILTER_FEATURES = []
    COLUMN_FEATURES = []
    OUTPUT_COLUMN_FEATURES = []
    TABLE_FEATURES = []


class PostgresTrueCardDecAblationColumnFeats(Featurization):
    PLAN_FEATURES = []
    FILTER_FEATURES = []
    COLUMN_FEATURES = [
        "avg_width",
        "correlation",
        "data_type",
        "n_distinct",
        "null_frac",
    ]
    OUTPUT_COLUMN_FEATURES = []
    TABLE_FEATURES = []


class PostgresTrueCardDecAblationOperatorFeats(Featurization):
    PLAN_FEATURES = ["op_name"]
    FILTER_FEATURES = [
        "operator",
    ]
    COLUMN_FEATURES = [
        "avg_width",
        "correlation",
        "data_type",
        "n_distinct",
        "null_frac",
    ]
    OUTPUT_COLUMN_FEATURES = ["aggregation"]
    TABLE_FEATURES = []


class PostgresTrueCardDecAblationTableFeats(Featurization):
    PLAN_FEATURES = ["op_name"]
    FILTER_FEATURES = [
        "operator",
    ]
    COLUMN_FEATURES = [
        "avg_width",
        "correlation",
        "data_type",
        "n_distinct",
        "null_frac",
    ]
    OUTPUT_COLUMN_FEATURES = ["aggregation"]
    TABLE_FEATURES = ["reltuples", "relpages"]


# JIT information annotated to every plan node by the plan parser (parsed_plans50, ldb_wlexecutor branch
# jit_extraction): the JIT decision / options of the query (the same for all nodes of a plan) and whether the
# lazy JIT compilation (inlining + optimization + emission) is paid in this node
JIT_GLOBAL_PLAN_FEATURES = ["jit", "jit_inlining", "jit_optimization", "jit_functions"]
JIT_PLAN_FEATURES = JIT_GLOBAL_PLAN_FEATURES + ["jit_compiled_here"]


def with_jit_plan_features(featurization: type) -> type:
    """
    Variant of the featurization which additionally encodes the JIT features of every plan node. The class is
    registered in this module (as {featurization}WithJIT) so that it can be pickled like the static featurizations.
    """
    if all(feature in featurization.PLAN_FEATURES for feature in JIT_PLAN_FEATURES):
        return featurization
    name = f"{featurization.__name__}WithJIT"
    if name not in globals():
        globals()[name] = type(
            name,
            (featurization,),
            dict(
                __module__=__name__,
                PLAN_FEATURES=featurization.PLAN_FEATURES + JIT_PLAN_FEATURES,
            ),
        )
    return globals()[name]
