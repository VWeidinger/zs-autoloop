import torch

from ldb_models.models.zeroshot.monotone_card_head import MonotoneCardHead


def test_card_head_is_positive_and_monotone_per_operator():
    head = MonotoneCardHead(num_operators=3, num_card_features=2)
    operator_ids = torch.tensor([1, 1, 1])
    cards = torch.tensor([[-2.0, -1.0], [0.0, -1.0], [3.0, 4.0]])
    values = head(cards, operator_ids).squeeze(1)
    assert torch.all(values > 0)
    assert values[0] < values[1] < values[2]


def test_card_head_gradients_are_non_negative():
    head = MonotoneCardHead(num_operators=2, num_card_features=2)
    cards = torch.tensor([[0.5, -0.5]], requires_grad=True)
    head(cards, torch.tensor([0])).sum().backward()
    assert torch.all(cards.grad >= 0)
