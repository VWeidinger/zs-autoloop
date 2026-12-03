from copy import deepcopy

from ldb_models.training.dataset.pushdown_projections import apply_projection_pushdown


def _outcol(col_id, table):
    return {
        "aggregation": "None",
        "columns": [
            {
                "col_id": col_id,
                "child_ref": None,
                "table_name": table,
                "col_name": "id",
            }
        ],
        "udf_name": None,
        "udf_output": "False",
        "child_ref": False,
    }


def test_extracted_interior_join_allows_empty_root_projection():
    plan = {
        "dataset": "unused",
        "run_file_id": 0,
        "plan_parameters": {"op_name": "Hash Join"},
        "children": [
            {
                "plan_parameters": {
                    "op_name": "Seq Scan",
                    "table_name": "left_table",
                    "output_columns": [_outcol(0, "left_table")],
                },
                "children": [],
            },
            {
                "plan_parameters": {
                    "op_name": "Seq Scan",
                    "table_name": "right_table",
                    "output_columns": [_outcol(1, "right_table")],
                },
                "children": [],
            },
        ],
    }

    pruned, _ = apply_projection_pushdown(deepcopy(plan), {})

    assert pruned["plan_parameters"]["output_columns"] == []
