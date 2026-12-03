import torch

from ldb_models.classes.configs.zeroshot import ZeroShotModelConfig
from ldb_models.models.zeroshot.message_aggregators.mscn import MscnConv


def test_child_attention_flag_selects_per_child_learned_attention():
    config = ZeroShotModelConfig(child_attention=True)
    assert config.join_repr_mode == "learned_attention"
    assert config.use_per_child_join_aggregation is True


def test_learned_attention_is_permutation_invariant_and_convex():
    layer = MscnConv(
        node_type="intra_plan",
        hidden_dim=2,
        join_repr_mode="learned_attention",
        n_layers=1,
        width_factor=1,
        activation_class_name="LeakyReLU",
        activation_class_kwargs={},
        norm_class_name="Identity",
        norm_class_kwargs={},
        residual=False,
        dropout=False,
        p_dropout=0.0,
        activation=True,
        inplace=False,
    )
    parent = torch.tensor([0.5, -0.5])
    children = [torch.tensor([1.0, 2.0]), torch.tensor([3.0, 4.0])]

    first = layer._attention_pool(parent, children)
    second = layer._attention_pool(parent, list(reversed(children)))

    torch.testing.assert_close(first, second)
    assert torch.all(first >= children[0])
    assert torch.all(first <= children[1])
