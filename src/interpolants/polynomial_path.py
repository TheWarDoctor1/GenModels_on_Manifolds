import torch


def polynomial_coefficients(t, alpha=0.0, beta=0.0):
    """
    Cubic interpolation coefficients:

        a(t) = 1 - t + alpha * t * (1-t)
        b(t) = t + beta * t * (1-t)

    This defines a general polynomial path family.
    """

    a = 1.0 - t + alpha * t * (1.0 - t)
    b = t + beta * t * (1.0 - t)

    return a, b


def polynomial_interpolant(
    x0,
    x1,
    t,
    alpha=0.0,
    beta=0.0,
):
    """
    X_t = a(t) X_0 + b(t) X_1
    """

    while t.ndim < x0.ndim:
        t = t.unsqueeze(-1)

    a, b = polynomial_coefficients(
        t,
        alpha=alpha,
        beta=beta,
    )

    return a * x0 + b * x1


def polynomial_velocity(
    x0,
    x1,
    t,
    alpha=0.0,
    beta=0.0,
):
    """
    Time derivative:

        a'(t) = -1 + alpha * (1 - 2t)
        b'(t) =  1 + beta  * (1 - 2t)

        v_t = a'(t) X_0 + b'(t) X_1
    """

    while t.ndim < x0.ndim:
        t = t.unsqueeze(-1)

    da = -1.0 + alpha * (1.0 - 2.0 * t)
    db = 1.0 + beta * (1.0 - 2.0 * t)

    return da * x0 + db * x1