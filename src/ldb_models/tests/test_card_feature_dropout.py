import torch

from ldb_models.models.zeroshot.utils.node_type_encoder import NodeTypeEncoder


def _encoder(dropout):
    stats = {
        "est_card": {"type": "numeric", "center": [0.0], "scale": [1.0]},
        "est_width": {"type": "numeric", "center": [0.0], "scale": [1.0]},
        "est_children_card": {
            "type": "numeric",
            "center": [0.0],
            "scale": [1.0],
        },
    }
    return NodeTypeEncoder(
        list(stats),
        stats,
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
        card_feature_dropout=dropout,
    )


def test_card_dropout_is_training_only_and_preserves_non_card_features():
    encoder = _encoder(1.0)
    x = torch.tensor([[3.0, 7.0, 5.0], [2.0, 11.0, 13.0]])
    zero_cards = x.clone()
    zero_cards[:, [0, 2]] = 0
    encoder.eval()
    untouched = encoder(x)
    expected_dropped = encoder(zero_cards)
    encoder.train()
    dropped = encoder(x)
    assert torch.allclose(dropped, expected_dropped)
    assert not torch.allclose(dropped, untouched)
