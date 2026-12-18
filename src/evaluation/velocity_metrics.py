import torch


@torch.no_grad()
def velocity_mse(model, x, t, target_velocity):
    """
    Calculate mean squared velocity prediction error.
    """

    model.eval()

    predicted_velocity = model(x, t)

    return torch.mean(
        (predicted_velocity - target_velocity) ** 2
    ).item()


@torch.no_grad()
def velocity_error_per_sample(
    model,
    x,
    t,
    target_velocity,
):
    """
    Return one MSE value for each sample.
    """

    model.eval()

    predicted_velocity = model(x, t)

    errors = (
        predicted_velocity - target_velocity
    ) ** 2

    return errors.flatten(start_dim=1).mean(dim=1)