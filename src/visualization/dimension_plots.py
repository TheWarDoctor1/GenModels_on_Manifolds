import matplotlib.pyplot as plt


def plot_dimension_vs_time(
    results,
    save_path=None,
):
    """
    results:
        Dictionary:
            {
                "MNIST": {
                    "t": [...],
                    "estimated_dim": [...]
                },
                ...
            }
    """

    plt.figure(figsize=(8, 5))

    for dataset_name, values in results.items():
        plt.plot(
            values["t"],
            values["estimated_dim"],
            marker="o",
            label=dataset_name,
        )

    plt.xlabel("Interpolation time t")
    plt.ylabel("Estimated dimension")
    plt.title("Estimated dimension vs interpolation time")
    plt.xticks([0.2, 0.4, 0.6, 0.8])
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300)

    plt.show()