import torch

from ldb_models.models.zeroshot.utils.node_type_encoder import NodeTypeEncoder


def _statistics():
    return {
        "op_name": {
            "type": "categorical",
            "no_vals": 3,
            "value_dict": {"Seq Scan": 0, "Hash Join": 1, "Merge Join": 2},
        },
        "est_card": {"type": "numeric", "center": [0.0], "scale": [1.0]},
    }


def test_operator_experts_are_plan_only_and_start_as_identity():
    kwargs = dict(
        output_dim=4,
        width_factor=1.0,
        n_layers=1,
        residual=False,
        activation_class_name="LeakyReLU",
        activation_class_kwargs={},
        norm_class_name="Identity",
        norm_class_kwargs={},
        dropout=False,
        p_dropout=0.0,
        activation=True,
        inplace=False,
        one_hot_embeddings=True,
        operator_experts=True,
    )
    plan = NodeTypeEncoder(["est_card", "op_name"], _statistics(), **kwargs)
    non_plan = NodeTypeEncoder(["est_card"], _statistics(), **kwargs)
    x = torch.tensor([[0.0, 0.0], [0.0, 1.0], [0.0, 2.0]])
    with torch.no_grad():
        expected = plan.fcout(
            torch.cat([x[:, :1], plan.embeddings["op_name"](x[:, 1].long())], dim=1)
        )
        actual = plan(x)
    assert plan.operator_experts
    assert not non_plan.operator_experts
    assert torch.allclose(actual, expected)
