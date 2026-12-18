import numpy as np
import torch


def score_spectrum(scores):
    """
    Compute singular values of a matrix of score vectors.

    scores:
        Tensor or array with shape (N, D).

    Returns:
        singular_values
        explained_energy
        cumulative_energy
    """

    if torch.is_tensor(scores):
        scores = scores.detach().cpu().numpy()

    scores = np.asarray(scores, dtype=np.float64)

    if scores.ndim != 2:
        raise ValueError(
            "scores must have shape (N, D)"
        )

    scores = scores - scores.mean(axis=0, keepdims=True)

    singular_values = np.linalg.svd(
        scores,
        compute_uv=False,
    )

    energy = singular_values**2
    total_energy = energy.sum()

    if total_energy <= 1e-12:
        explained_energy = np.zeros_like(energy)
    else:
        explained_energy = energy / total_energy

    cumulative_energy = np.cumsum(explained_energy)

    return {
        "singular_values": singular_values,
        "explained_energy": explained_energy,
        "cumulative_energy": cumulative_energy,
    }