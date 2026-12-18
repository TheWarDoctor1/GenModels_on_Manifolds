import torch


def stochastic_interpolant_gamma(t, c=0.25):
    """
    Noise standard deviation:
        gamma(t)^2 = c * t * (1-t)

    t can be a scalar or a batch tensor.
    """

    return torch.sqrt(
        c * t * (1.0 - t)
    )


def stochastic_interpolant(
    x0,
    x1,
    t,
    noise=None,
    c=0.25,
):
    """
    Two-sided stochastic interpolant:

        X_t = (1-t) X_0 + t X_1 + gamma(t) Z

    x0, x1: tensors with identical shape
    t: scalar or batch tensor
    noise: optional Gaussian noise
    """

    if noise is None:
        noise = torch.randn_like(x0)

    while t.ndim < x0.ndim:
        t = t.unsqueeze(-1)

    gamma = stochastic_interpolant_gamma(t, c=c)

    return (
        (1.0 - t) * x0
        + t * x1
        + gamma * noise
    )