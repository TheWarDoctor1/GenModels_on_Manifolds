import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.append(
    os.path.abspath(
        os.path.join(os.path.dirname(__file__), "../..")
    )
)

from src.utils import ensure_dir


def main():
    ensure_dir("results/tables")
    ensure_dir("results/figures/velocity")

    straight = pd.read_csv(
        "results/tables/velocity_straight.csv"
    )

    polynomial = pd.read_csv(
        "results/tables/velocity_polynomial.csv"
    )

    comparison = straight.merge(
        polynomial,
        on="dataset",
        suffixes=("_straight", "_polynomial"),
    )

    comparison["val_mse_difference"] = (
        comparison["val_mse_polynomial"]
        - comparison["val_mse_straight"]
    )

    comparison["better_path"] = np.where(
        comparison["val_mse_difference"] < 0,
        "polynomial",
        "straight",
    )

    comparison.to_csv(
        "results/tables/velocity_comparison.csv",
        index=False,
    )

    print(comparison)

    # Plot final validation MSE.
    x = np.arange(len(comparison))
    width = 0.35

    plt.figure(figsize=(10, 5))

    plt.bar(
        x - width / 2,
        comparison["val_mse_straight"],
        width,
        label="Straight",
    )

    plt.bar(
        x + width / 2,
        comparison["val_mse_polynomial"],
        width,
        label="Polynomial",
    )

    plt.xticks(
        x,
        comparison["dataset"],
        rotation=30,
    )

    plt.ylabel("Validation velocity MSE")
    plt.title("Straight vs polynomial interpolation")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        "results/figures/velocity/velocity_mse_comparison.png",
        dpi=300,
    )

    plt.show()

    # Plot smoothed convergence curves.
    for dataset in comparison["dataset"]:
        straight_file = (
            f"results/velocity/straight/{dataset}_history.npz"
        )

        polynomial_file = (
            f"results/velocity/polynomial/{dataset}_history.npz"
        )

        straight_history = np.load(straight_file)
        polynomial_history = np.load(polynomial_file)

        plt.figure(figsize=(8, 5))

        plt.plot(
            straight_history["smoothed_val_mse"],
            label="Straight",
        )

        plt.plot(
            polynomial_history["smoothed_val_mse"],
            label="Polynomial",
        )

        plt.xlabel("Epoch")
        plt.ylabel("Smoothed validation MSE")
        plt.title(f"Velocity convergence: {dataset}")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()

        plt.savefig(
            f"results/figures/velocity/{dataset}_convergence.png",
            dpi=300,
        )

        plt.close()


if __name__ == "__main__":
    main()