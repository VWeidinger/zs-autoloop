import torch
from torch import nn
from torch.nn import functional as F


class MonotoneCardHead(nn.Module):
    """Positive operator cost whose derivative is non-negative in every card input."""

    def __init__(self, num_operators: int, num_card_features: int):
        super().__init__()
        self.raw_slopes = nn.Embedding(num_operators, num_card_features)
        self.bias = nn.Embedding(num_operators, 1)
        nn.init.constant_(self.raw_slopes.weight, -2.0)
        nn.init.constant_(self.bias.weight, -5.0)

    def forward(self, cards: torch.Tensor, operator_ids: torch.Tensor):
        slopes = F.softplus(self.raw_slopes(operator_ids))
        logits = self.bias(operator_ids) + (slopes * cards).sum(dim=1, keepdim=True)
        return F.softplus(logits)
