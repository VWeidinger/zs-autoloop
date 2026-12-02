import torch
from torch import nn

from ldb_models.models.zeroshot.specific_models.postgres_zero_shot import (
    PostgresZeroShotModel,
)
from ldb_models.training.losses.regression import QLoss
from ldb_models.training.training.outputs import ModelOutput


def test_subplan_loss_is_weighted_and_added_to_plan_loss():
    model = PostgresZeroShotModel.__new__(PostgresZeroShotModel)
    nn.Module.__init__(model)
    model.loss_fxn = QLoss()
    model.subplan_estimation = True
    model.subplan_weight = 0.5
    model.perform_subplan_monotonicity_loss = False

    output = ModelOutput(
        plan_predictions=torch.tensor([[2.0]]),
        # The aligned subplan helper returns a flat tensor in real training.
        subplan_predictions=torch.tensor([4.0, 1.0]),
    )
    result = model.compute_loss(
        output,
        query_stats={"subplan_labels": torch.tensor([2.0, 1.0])},
        labels=torch.tensor([1.0]),
    )

    assert torch.isclose(result.plan_loss, torch.tensor(2.0))
    assert torch.isclose(result.subplan_loss, torch.tensor(0.75))
    assert torch.isclose(result.loss, torch.tensor(2.75))
