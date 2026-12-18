import torch


@torch.no_grad()
def estimate_score(
    model,
    x,
    t,
    gamma,
    device=None,
):
    """
    Estimate the score using a noise-prediction model.

    If the model predicts E[Z | X_t=x], then

        score(x,t) = - E[Z | X_t=x] / gamma(t)
    """

    model.eval()

    if device is None:
        device = x.device

    x = x.to(device)
    t = t.to(device)

    if t.ndim == 0:
        t = t.expand(x.shape[0])

    predicted_noise = model(x, t)

    if not torch.is_tensor(gamma):
        gamma = torch.tensor(
            gamma,
            device=device,
            dtype=x.dtype,
        )

    gamma = gamma.to(device=device, dtype=x.dtype)
    gamma = gamma.clamp_min(1e-8)

    while gamma.ndim < predicted_noise.ndim:
        gamma = gamma.unsqueeze(-1)

    return -predicted_noise / gamma