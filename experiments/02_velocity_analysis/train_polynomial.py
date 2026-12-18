import os
import sys
import numpy as np
import torch
import torch.nn.functional as F

from torch.utils.data import DataLoader

sys.path.append(
    os.path.abspath(
        os.path.join(os.path.dirname(__file__), "../..")
    )
)

from src.utils import set_seed, get_device, ensure_dir
from src.datasets.image_datasets import (
    get_image_dataset,
    get_afhq_dataset,
)
from src.interpolants.polynomial_path import (
    polynomial_interpolant,
    polynomial_velocity,
)
from src.models.velocity_predictor import VelocityPredictor
from src.evaluation.convergence import (
    exponential_moving_average,
)


SEED = 42
BATCH_SIZE = 128
EPOCHS = 100
LR = 1e-4
EMA_BETA = 0.95

# Replace these with the exact values used in your notebook.
ALPHA = 0.0
BETA = 0.0


def get_dataset(name, train=True):
    if name.lower() == "afhq":
        return get_afhq_dataset(
            root="./data/afhq/afhq",
            train=train,
            image_size=64,
        )

    return get_image_dataset(
        name,
        root="./data",
        train=train,
        download=False,
    )


def train_one_dataset(name):
    set_seed(SEED)
    device = get_device()

    train_dataset = get_dataset(name, train=True)
    val_dataset = get_dataset(name, train=False)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        drop_last=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        drop_last=False,
    )

    x_example, _ = train_dataset[0]
    d_in = x_example.numel()

    model = VelocityPredictor(
        d_in=d_in,
        hidden_dim=256,
        depth=4,
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LR,
    )

    train_history = []
    val_history = []

    for epoch in range(EPOCHS):
        model.train()
        train_losses = []

        for x1, _ in train_loader:
            x1 = x1.to(device)
            batch_size = x1.shape[0]

            indices = torch.randperm(
                batch_size,
                device=device,
            )

            x0 = x1[indices]

            t = torch.rand(
                batch_size,
                device=device,
            )

            xt = polynomial_interpolant(
                x0,
                x1,
                t,
                alpha=ALPHA,
                beta=BETA,
            )

            target_velocity = polynomial_velocity(
                x0,
                x1,
                t,
                alpha=ALPHA,
                beta=BETA,
            )

            predicted_velocity = model(xt, t)

            loss = F.mse_loss(
                predicted_velocity,
                target_velocity,
            )

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_losses.append(loss.item())

        model.eval()
        validation_losses = []

        with torch.no_grad():
            for x1, _ in val_loader:
                x1 = x1.to(device)
                batch_size = x1.shape[0]

                indices = torch.randperm(
                    batch_size,
                    device=device,
                )

                x0 = x1[indices]

                t = torch.rand(
                    batch_size,
                    device=device,
                )

                xt = polynomial_interpolant(
                    x0,
                    x1,
                    t,
                    alpha=ALPHA,
                    beta=BETA,
                )

                target_velocity = polynomial_velocity(
                    x0,
                    x1,
                    t,
                    alpha=ALPHA,
                    beta=BETA,
                )

                predicted_velocity = model(xt, t)

                val_loss = F.mse_loss(
                    predicted_velocity,
                    target_velocity,
                )

                validation_losses.append(
                    val_loss.item()
                )

        train_mse = float(np.mean(train_losses))
        val_mse = float(np.mean(validation_losses))

        train_history.append(train_mse)
        val_history.append(val_mse)

        print(
            f"{name} | Epoch {epoch + 1}/{EPOCHS} "
            f"| train={train_mse:.6f} "
            f"| val={val_mse:.6f}"
        )

    smoothed_val = exponential_moving_average(
        val_history,
        beta=EMA_BETA,
    )

    ensure_dir("results/velocity/polynomial")

    torch.save(
        model.state_dict(),
        f"results/velocity/polynomial/{name}_model.pt",
    )

    np.savez(
        f"results/velocity/polynomial/{name}_history.npz",
        train_mse=np.asarray(train_history),
        val_mse=np.asarray(val_history),
        smoothed_val_mse=np.asarray(smoothed_val),
    )

    return {
        "dataset": name,
        "path": "polynomial",
        "alpha": ALPHA,
        "beta": BETA,
        "train_mse": train_history[-1],
        "val_mse": val_history[-1],
        "smoothed_val_mse": smoothed_val[-1],
    }


if __name__ == "__main__":
    datasets = [
        "MNIST",
        "FashionMNIST",
        "CIFAR10",
        "CIFAR100",
        "SVHN",
        "AFHQ",
    ]

    results = []

    for dataset_name in datasets:
        results.append(
            train_one_dataset(dataset_name)
        )

    import pandas as pd

    ensure_dir("results/tables")

    pd.DataFrame(results).to_csv(
        "results/tables/velocity_polynomial.csv",
        index=False,
    )