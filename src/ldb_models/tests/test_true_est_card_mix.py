import copy

import pytest

from ldb_models.models.zeroshot.postgres_plan_batching import (
    _blend_true_and_estimated_cards,
)


def _plan():
    return {
        "plan_parameters": {
            "act_card": 99.0,
            "est_card": 8.0,
            "act_children_card": 24.0,
            "est_children_card": 3.0,
        },
        "children": [
            {
                "plan_parameters": {
                    "act_card": 15.0,
                    "est_card": 1.0,
                    "act_children_card": 0.0,
                    "est_children_card": 0.0,
                },
                "children": [],
            }
        ],
    }


@pytest.mark.parametrize("alpha,expected_root", [(0.0, 99.0), (1.0, 8.0)])
def test_card_blend_endpoints(alpha, expected_root):
    plan = _plan()
    _blend_true_and_estimated_cards(plan, alpha)
    assert plan["plan_parameters"]["act_card"] == pytest.approx(expected_root)
    expected_child = 15.0 if alpha == 0.0 else 1.0
    assert plan["children"][0]["plan_parameters"]["act_card"] == pytest.approx(
        expected_child
    )


def test_card_blend_halfway_is_geometric_in_one_plus_card():
    plan = _plan()
    original = copy.deepcopy(plan)
    _blend_true_and_estimated_cards(plan, 0.5)
    assert plan["plan_parameters"]["act_card"] == pytest.approx(29.0)
    assert original["plan_parameters"]["act_card"] == 99.0
