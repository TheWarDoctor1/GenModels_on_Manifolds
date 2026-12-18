import numpy as np


def dimension_error(estimated_dim, true_dim):
    """
    Absolute error between estimated and true dimensions.
    """

    return abs(
        int(estimated_dim) - int(true_dim)
    )


def summarize_local_dimensions(local_dimensions):
    """
    Summarize local dimension estimates.

    Do not use only the maximum: it can be very sensitive
    to a single unstable local estimate.
    """

    values = np.asarray(
        local_dimensions,
        dtype=np.float64,
    )

    values = values[np.isfinite(values)]

    if len(values) == 0:
        return {
            "mean_local_dim": np.nan,
            "median_local_dim": np.nan,
            "std_local_dim": np.nan,
            "max_local_dim": np.nan,
        }

    return {
        "mean_local_dim": float(np.mean(values)),
        "median_local_dim": float(np.median(values)),
        "std_local_dim": float(np.std(values)),
        "max_local_dim": float(np.max(values)),
    }