import torch

from ldb_models.training.training.outputs import LossOutput, ModelOutput


def test_startup_output_fields_are_optional():
    model_output = ModelOutput(plan_predictions=torch.ones(2))
    loss_output = LossOutput(loss=torch.ones(()))
    assert model_output.startup_predictions is None
    assert loss_output.startup_loss is None


def test_log_startup_loss_mask_excludes_noisy_nodes():
    predictions = torch.tensor([1.0, 100.0])
    labels = torch.tensor([2.0, 1.0])
    masks = torch.tensor([1.0, 0.0])
    loss = (
        torch.nn.functional.smooth_l1_loss(
            torch.log1p(predictions), torch.log1p(labels), reduction="none"
        )
        * masks
    ).sum() / masks.sum().clamp_min(1.0)
    expected = torch.nn.functional.smooth_l1_loss(
        torch.log1p(predictions[:1]), torch.log1p(labels[:1])
    )
    assert torch.allclose(loss, expected)
