import torch

from src.interpolants.straight_path import (
    straight_interpolant,
    straight_velocity,
)

from src.interpolants.polynomial_path import (
    polynomial_interpolant,
    polynomial_velocity,
)

from src.interpolants.stochastic_interpolant import (
    stochastic_interpolant,
)


def test_straight_path_endpoints():
    x0 = torch.randn(8, 10)
    x1 = torch.randn(8, 10)

    t0 = torch.zeros(8)
    t1 = torch.ones(8)

    assert torch.allclose(
        straight_interpolant(x0, x1, t0),
        x0,
    )

    assert torch.allclose(
        straight_interpolant(x0, x1, t1),
        x1,
    )


def test_straight_velocity():
    x0 = torch.randn(8, 10)
    x1 = torch.randn(8, 10)

    velocity = straight_velocity(x0, x1)

    assert torch.allclose(
        velocity,
        x1 - x0,
    )


def test_polynomial_path_endpoints():
    x0 = torch.randn(8, 10)
    x1 = torch.randn(8, 10)

    t0 = torch.zeros(8)
    t1 = torch.ones(8)

    xt0 = polynomial_interpolant(
        x0, x1, t0, alpha=0.2, beta=0.3
    )

    xt1 = polynomial_interpolant(
        x0, x1, t1, alpha=0.2, beta=0.3
    )

    assert torch.allclose(xt0, x0)
    assert torch.allclose(xt1, x1)


def test_polynomial_velocity_matches_finite_difference():
    x0 = torch.randn(8, 10)
    x1 = torch.randn(8, 10)

    t = torch.full((8,), 0.4)

    eps = 1e-4

    x_plus = polynomial_interpolant(
        x0, x1, t + eps, alpha=0.2, beta=0.3
    )

    x_minus = polynomial_interpolant(
        x0, x1, t - eps, alpha=0.2, beta=0.3
    )

    finite_difference = (
        x_plus - x_minus
    ) / (2 * eps)

    analytic = polynomial_velocity(
        x0, x1, t, alpha=0.2, beta=0.3
    )

    assert torch.allclose(
        finite_difference,
        analytic,
        atol=1e-3,
        rtol=1e-3,
    )


def test_stochastic_interpolant_shape():
    x0 = torch.randn(8, 10)
    x1 = torch.randn(8, 10)
    t = torch.rand(8)
    z = torch.randn_like(x0)

    xt = stochastic_interpolant(
        x0, x1, t, noise=z
    )

    assert xt.shape == x0.shape