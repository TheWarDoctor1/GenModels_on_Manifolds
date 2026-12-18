import numpy as np
from skimage.filters import threshold_otsu


def otsu_rank(singular_values):
    """
    Estimate the number of singular values above
    an Otsu threshold.

    Returns a spectral rank, not automatically an
    intrinsic dimension or codimension.
    """

    values = np.asarray(
        singular_values,
        dtype=np.float64,
    )

    values = values[np.isfinite(values)]

    if len(values) == 0:
        return 0

    if np.allclose(values, values[0]):
        return len(values)

    threshold = threshold_otsu(values)

    return int(np.sum(values > threshold))