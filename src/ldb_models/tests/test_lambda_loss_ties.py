import torch

from ldb_models.training.losses.ranking import LambdaLoss


def test_lambda_loss_returns_differentiable_zero_for_all_ties():
    predictions = torch.tensor([[0.2, 0.3, 0.1]], requires_grad=True)
    targets = torch.tensor([[1.0, 1.0, 1.0]])

    loss = LambdaLoss(weighing_scheme="ndcgLoss2PP")(predictions, targets)

    assert loss.item() == 0.0
    loss.backward()
    assert torch.equal(predictions.grad, torch.zeros_like(predictions))


def test_lambda_loss_remains_finite_with_an_informative_pair():
    predictions = torch.tensor([[0.2, 0.3, 0.1]], requires_grad=True)
    targets = torch.tensor([[1.0, 2.0, 1.0]])

    loss = LambdaLoss(weighing_scheme="ndcgLoss2PP")(predictions, targets)

    assert torch.isfinite(loss)
