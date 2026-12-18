import pandas as pd
import matplotlib.pyplot as plt

from src.utils import ensure_dir


def main():
    path = "results/tables/real_dimension.csv"

    df = pd.read_csv(path)

    ensure_dir("results/figures")

    for dataset_name, group in df.groupby("dataset"):
        group = group.sort_values("t")

        plt.figure(figsize=(7, 4))

        plt.plot(
            group["t"],
            group["selected_spectral_rank"],
            marker="o",
            label="Selected spectral rank",
        )

        plt.plot(
            group["t"],
            group["complementary_dimension"],
            marker="s",
            label="Complementary dimension",
        )

        plt.xlabel("Interpolation time t")
        plt.ylabel("Dimension / spectral rank")
        plt.title(f"Spectral estimates: {dataset_name}")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()

        plt.savefig(
            f"results/figures/{dataset_name}_dimension.png",
            dpi=300,
        )

        plt.close()


if __name__ == "__main__":
    main()