import matplotlib.pyplot as plt
import numpy as np


def plot_score_spectrum(
    spectra_by_time,
    save_path=None,
):
    """
    spectra_by_time:
        Dictionary:
            {
                0.1: singular_values_array,
                0.5: singular_values_array,
                ...
            }
    """

    plt.figure(figsize=(8, 5))

    for t, singular_values in spectra_by_time.items():
        values = np.asarray(singular_values)

        plt.semilogy(
            np.arange(1, len(values) + 1),
            values,
            label=f"t={t}",
        )

    plt.xlabel("Singular value index")
    plt.ylabel("Singular value")
    plt.title("Score matrix singular-value spectrum")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300)

    plt.show()