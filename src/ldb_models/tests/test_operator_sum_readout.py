from types import SimpleNamespace

import torch
from torch import nn

from ldb_models.models.zeroshot.specific_models.postgres_zero_shot import (
    PostgresZeroShotModel,
)


class _Graph:
    canonical_etypes = [("plan1", "intra_plan", "plan0")]

    def edges(self, etype):
        assert etype == self.canonical_etypes[0]
        return torch.tensor([0, 1]), torch.tensor([0, 0])


def test_operator_sum_readout_sums_only_physical_nodes_per_plan():
    model = PostgresZeroShotModel.__new__(PostgresZeroShotModel)
    nn.Module.__init__(model)
    model.decoder = SimpleNamespace(fcout=nn.Identity())
    states = {
        "plan0": torch.tensor([[0.0], [1.0]]),
        "plan1": torch.tensor([[2.0], [3.0]]),
        "filter_column": torch.tensor([[100.0], [100.0]]),
    }

    result = model._sum_operator_contributions(_Graph(), states)

    expected = torch.stack(
        [
            torch.nn.functional.softplus(torch.tensor(0.0))
            + torch.nn.functional.softplus(torch.tensor(2.0))
            + torch.nn.functional.softplus(torch.tensor(3.0)),
            torch.nn.functional.softplus(torch.tensor(1.0)),
        ]
    ).unsqueeze(1)
    torch.testing.assert_close(result, expected)
