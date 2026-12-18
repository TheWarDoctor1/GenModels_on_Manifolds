import torch


@torch.no_grad()
def prediction_variance(model, x, t, repeats=10):
    """
    Measure variation in repeated model predictions.

    This is useful only when the model or prediction process
    is stochastic. For a deterministic model in eval mode,
    repeated predictions should be nearly identical.

    It is NOT by itself the conditional variance of the
    true velocity target.
    """

    predictions = []

    model.eval()

    for _ in range(repeats):
        predictions.append(model(x, t))

    predictions = torch.stack(predictions, dim=0)

    return predictions.var(dim=0, unbiased=False).mean().item()