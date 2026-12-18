import torch

from src.models.velocity_predictor import VelocityPredictor
from src.evaluation.velocity_metrics import (
    velocity_mse,
    velocity_error_per_sample,
)


def test_velocity_metrics():
    batch_size = 8
    dimension = 10

    model = VelocityPredictor(
        d_in=dimension,
        hidden_dim=32,
        depth=2,
    )

    x = torch.randn(batch_size, dimension)
    t = torch.rand(batch_size)
    target = torch.randn(batch_size, dimension)

    mse = velocity_mse(
        model,
        x,
        t,
        target,
    )

    per_sample = velocity_error_per_sample(
        model,
        x,
        t,
        target,
    )

    assert isinstance(mse, float)
    assert per_sample.shape == (batch_size,)
    assert torch.isfinite(per_sample).all()