import numpy as np

from src.dimension.intrinsic_dimension import (
    estimate_intrinsic_dimension,
)


def test_dimension_estimator_returns_valid_rank():
    singular_values = np.array(
        [10.0, 8.0, 5.0, 0.1, 0.05]
    )

    result = estimate_intrinsic_dimension(
        singular_values,
        ambient_dim=5,
    )

    assert 1 <= result["selected_rank"] <= 5

    assert (
        result["complementary_dimension"]
        == 5 - result["selected_rank"]
    )


def test_dimension_estimator_handles_single_value():
    result = estimate_intrinsic_dimension(
        np.array([2.0]),
        ambient_dim=3,
    )

    assert result["selected_rank"] == 1
    assert result["complementary_dimension"] == 2