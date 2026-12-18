import numpy as np


def estimate_intrinsic_dimension(
    singular_values,
    ambient_dim,
):
    """
    A largest-gap heuristic for selecting a spectral rank.

    This function reports:
        selected_rank
        estimated_complementary_dimension

    The complementary dimension is ambient_dim - selected_rank.

    IMPORTANT:
    The interpretation depends on what the score matrix
    and its singular directions represent. Do not assume
    this is automatically the manifold intrinsic dimension.
    """

    values = np.asarray(
        singular_values,
        dtype=np.float64,
    )

    values = np.sort(values)[::-1]

    if len(values) < 2:
        return {
            "selected_rank": len(values),
            "complementary_dimension": (
                ambient_dim - len(values)
            ),
            "normalized_singular_values": values,
            "largest_gap": np.nan,
        }

    values = values / max(values[0], 1e-12)

    gaps = values[:-1] - values[1:]

    selected_rank = int(np.argmax(gaps)) + 1

    return {
        "selected_rank": selected_rank,
        "complementary_dimension": (
            ambient_dim - selected_rank
        ),
        "normalized_singular_values": values,
        "largest_gap": float(np.max(gaps)),
    }