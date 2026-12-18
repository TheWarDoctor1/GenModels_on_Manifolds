import torch


def straight_interpolant(x0, x1, t):
    """
    Straight path:

        X_t = (1-t) X_0 + t X_1
    """

    while t.ndim < x0.ndim:
        t = t.unsqueeze(-1)

    return (1.0 - t) * x0 + t * x1


def straight_velocity(x0, x1):
    """
    Time derivative of the straight path:

        dX_t/dt = X_1 - X_0
    """

    return x1 - x0