import torch


def ve_schedule(t):
    """
    Variance-exploding-style scalar schedule.
    """

    return t


def vp_schedule(t, beta_min=0.1, beta_max=20.0):
    """
    VP-style schedule.
    """

    return torch.exp(
        -0.25 * (beta_max - beta_min) * t**2
        - 0.5 * beta_min * t
    )


def ot_schedule(t):
    """
    Linear optimal-transport-style interpolation coefficient.
    """

    return t


def trig_schedule(t):
    """
    Trigonometric interpolation coefficients.
    """

    a = torch.cos(0.5 * torch.pi * t)
    b = torch.sin(0.5 * torch.pi * t)

    return a, b