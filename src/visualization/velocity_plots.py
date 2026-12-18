import matplotlib.pyplot as plt


def plot_velocity_convergence(
    histories,
    save_path=None,
):
    """
    histories:
        {
            "straight": [mse_epoch_1, ...],
            "polynomial": [mse_epoch_1, ...]
        }
    """

    plt.figure(figsize=(8, 5))

    for name, values in histories.items():
        plt.plot(
            values,
            label=name,
        )

    plt.xlabel("Epoch")
    plt.ylabel("Smoothed validation velocity MSE")
    plt.title("Velocity prediction convergence")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300)

    plt.show()