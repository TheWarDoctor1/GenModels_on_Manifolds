import matplotlib.pyplot as plt
import torch


def plot_interpolation_images(
    x0,
    x1,
    interpolant_fn,
    time_points,
    image_shape,
    save_path=None,
):
    """
    Visualize an interpolation between image batches.

    x0 and x1:
        Flattened image tensors with shape (B, D).

    interpolant_fn:
        Function taking (x0, x1, t) and returning x_t.

    image_shape:
        For example (1, 28, 28) or (3, 32, 32).
    """

    x0 = x0[:1]
    x1 = x1[:1]

    fig, axes = plt.subplots(
        1,
        len(time_points),
        figsize=(3 * len(time_points), 3),
    )

    if len(time_points) == 1:
        axes = [axes]

    for ax, t_value in zip(axes, time_points):
        t = torch.tensor(
            [t_value],
            device=x0.device,
            dtype=x0.dtype,
        )

        with torch.no_grad():
            xt = interpolant_fn(x0, x1, t)

        image = xt[0].reshape(image_shape).cpu()

        if image.shape[0] == 1:
            ax.imshow(image[0], cmap="gray")
        else:
            ax.imshow(image.permute(1, 2, 0).clamp(0, 1))

        ax.set_title(f"t = {t_value:.2f}")
        ax.axis("off")

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300)

    plt.show()