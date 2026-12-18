import matplotlib.pyplot as plt
import torch


def plot_2d_manifold(
    samples,
    labels=None,
    title="Synthetic dataset",
    save_path=None,
):
    """
    Plot a two-dimensional synthetic dataset.
    """

    if torch.is_tensor(samples):
        samples = samples.detach().cpu().numpy()

    plt.figure(figsize=(6, 5))

    if labels is None:
        plt.scatter(
            samples[:, 0],
            samples[:, 1],
            s=5,
        )
    else:
        if torch.is_tensor(labels):
            labels = labels.detach().cpu().numpy()

        plt.scatter(
            samples[:, 0],
            samples[:, 1],
            c=labels,
            s=5,
            cmap="tab10",
        )

    plt.title(title)
    plt.xlabel("Dimension 1")
    plt.ylabel("Dimension 2")
    plt.axis("equal")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300)

    plt.show()


def plot_3d_manifold(
    samples,
    title="Synthetic manifold",
    save_path=None,
):
    """
    Plot a three-dimensional synthetic dataset.
    """

    if torch.is_tensor(samples):
        samples = samples.detach().cpu().numpy()

    fig = plt.figure(figsize=(7, 6))
    ax = fig.add_subplot(111, projection="3d")

    ax.scatter(
        samples[:, 0],
        samples[:, 1],
        samples[:, 2],
        s=3,
    )

    ax.set_title(title)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")

    if save_path:
        plt.savefig(save_path, dpi=300)

    plt.show()