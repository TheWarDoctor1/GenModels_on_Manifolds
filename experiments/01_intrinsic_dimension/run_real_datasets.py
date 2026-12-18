import os
import sys
import numpy as np
import pandas as pd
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
from src.interpolants.stochastic_interpolant import (
    stochastic_interpolant,
    stochastic_interpolant_gamma,
)
from src.models.noise_predictor import NoisePredictor
from src.dimension.score_estimation import estimate_score
from src.dimension.svd_analysis import score_spectrum
from src.dimension.intrinsic_dimension import (
    estimate_intrinsic_dimension,
)


SEED = 42
BATCH_SIZE = 128
EPOCHS = 50
LR = 1e-4
C_SCHED = 0.25

TIME_POINTS = [
    0.05, 0.25, 0.50, 0.75, 0.95
]


def get_dataset(name):
    if name.lower() == "afhq":
        return get_afhq_dataset(
            root="./data/afhq/afhq",
            train=True,
            image_size=64,
        )

    return get_image_dataset(
        name,
        root="./data",
        train=True,
        download=False,
    )


def train_model(model, loader, device):
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LR,
    )

    history = []

    for epoch in range(EPOCHS):
        model.train()
        losses = []

        for x1, _ in loader:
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

            z = torch.randn_like(x1)

            xt = stochastic_interpolant(
                x0,
                x1,
                t,
                noise=z,
                c=C_SCHED,
            )

            predicted_noise = model(xt, t)

            loss = F.mse_loss(
                predicted_noise,
                z,
            )

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            losses.append(loss.item())

        mean_loss = float(np.mean(losses))
        history.append(mean_loss)

        print(
            f"Epoch {epoch + 1}/{EPOCHS}: "
            f"loss={mean_loss:.6f}"
        )

    return history


@torch.no_grad()
def evaluate_model(model, data, device, dataset_name):
    model.eval()

    rows = []
    spectra = {}

    for t_value in TIME_POINTS:
        indices = torch.randperm(
            data.shape[0]
        )[:1000]

        x1 = data[indices].to(device)

        x0_indices = torch.randperm(
            data.shape[0]
        )[:len(indices)]

        x0 = data[x0_indices].to(device)

        t = torch.full(
            (len(indices),),
            t_value,
            device=device,
        )

        z = torch.randn_like(x0)

        xt = stochastic_interpolant(
            x0,
            x1,
            t,
            noise=z,
            c=C_SCHED,
        )

        gamma = stochastic_interpolant_gamma(
            torch.tensor(t_value, device=device),
            c=C_SCHED,
        )

        scores = estimate_score(
            model,
            xt,
            t,
            gamma,
            device=device,
        )

        spectrum = score_spectrum(scores)
        singular_values = spectrum["singular_values"]

        dim_result = estimate_intrinsic_dimension(
            singular_values,
            ambient_dim=data.shape[1],
        )

        spectra[t_value] = singular_values

        rows.append({
            "dataset": dataset_name,
            "t": t_value,
            "ambient_dim": data.shape[1],
            "selected_spectral_rank": (
                dim_result["selected_rank"]
            ),
            "complementary_dimension": (
                dim_result["complementary_dimension"]
            ),
            "largest_gap": dim_result["largest_gap"],
        })

    return rows, spectra


def main():
    set_seed(SEED)
    device = get_device()

    ensure_dir("results/tables")
    ensure_dir("results/models")

    dataset_names = [
        "MNIST",
        "FashionMNIST",
        "CIFAR10",
        "CIFAR100",
        "SVHN",
        "Flowers102",
        "AFHQ",
    ]

    all_rows = []

    for name in dataset_names:
        print(f"\nDataset: {name}")

        dataset = get_dataset(name)

        loader = DataLoader(
            dataset,
            batch_size=BATCH_SIZE,
            shuffle=True,
            drop_last=True,
        )

        # Collect a subset to estimate input dimension.
        samples = []

        for x, _ in loader:
            samples.append(x)

            if sum(len(v) for v in samples) >= 5000:
                break

        data = torch.cat(samples, dim=0)[:5000]

        d_in = data.shape[1]

        model = NoisePredictor(
            d_in=d_in,
            hidden_dim=256,
            depth=4,
        ).to(device)

        history = train_model(
            model,
            loader,
            device,
        )

        rows, spectra = evaluate_model(
            model,
            data,
            device,
            name,
        )

        all_rows.extend(rows)

        torch.save(
            model.state_dict(),
            f"results/models/{name}_noise_model.pt",
        )

    df = pd.DataFrame(all_rows)

    df.to_csv(
        "results/tables/real_dimension.csv",
        index=False,
    )

    print(df)


if __name__ == "__main__":
    main()