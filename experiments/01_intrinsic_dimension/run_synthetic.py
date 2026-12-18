import os
import sys
import json
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from torch.utils.data import DataLoader, TensorDataset

sys.path.append(
    os.path.abspath(
        os.path.join(os.path.dirname(__file__), "../..")
    )
)

from src.utils import set_seed, get_device, ensure_dir
from src.datasets.synthetic import (
    CircleManifold,
    SphereManifold,
    TorusManifold,
    SwissRollManifold,
    TwoMoonsManifold,
    GaussianBlobsManifold,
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
N_SAMPLES = 12000
BATCH_SIZE = 256
EPOCHS = 100
LR = 1e-4
C_SCHED = 0.25

TIME_POINTS = [
    0.02, 0.05, 0.10, 0.25, 0.50, 0.75, 0.95
]


def train_noise_model(
    model,
    data,
    device,
    epochs=EPOCHS,
):
    """
    Train epsilon_theta to predict Gaussian noise Z.

    X_t = (1-t) X_0 + t X_1 + gamma(t) Z
    """

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LR,
    )

    dataset = TensorDataset(data)
    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        drop_last=True,
    )

    history = []

    for epoch in range(epochs):
        model.train()
        epoch_losses = []

        for (x1,) in loader:
            x1 = x1.to(device)
            batch_size = x1.shape[0]

            # Independent endpoint pairing.
            indices = torch.randperm(
                batch_size,
                device=device,
            )
            x0 = x1[indices]

            t = torch.rand(batch_size, device=device)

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

            epoch_losses.append(loss.item())

        mean_loss = float(np.mean(epoch_losses))
        history.append(mean_loss)

        print(
            f"Epoch {epoch + 1}/{epochs}: "
            f"loss={mean_loss:.6f}"
        )

    return history


def evaluate_model(
    model,
    manifold,
    device,
):
    """
    Estimate score spectra at several interpolation times.
    """

    rows = []
    spectra = {}

    for t_value in TIME_POINTS:
        x0 = manifold.sample(
            1000, device=device
        )
        x1 = manifold.sample(
            1000, device=device
        )

        t = torch.full(
            (1000,),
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
            torch.tensor(
                t_value,
                device=device,
            ),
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

        dimension_result = estimate_intrinsic_dimension(
            singular_values,
            ambient_dim=manifold.D,
        )

        spectra[t_value] = singular_values

        rows.append({
            "dataset": manifold.name,
            "t": t_value,
            "ambient_dim": manifold.D,
            "true_dim": manifold.d,
            "selected_spectral_rank": (
                dimension_result["selected_rank"]
            ),
            "complementary_dimension": (
                dimension_result["complementary_dimension"]
            ),
            "largest_gap": dimension_result["largest_gap"],
        })

    return rows, spectra


def main():
    set_seed(SEED)
    device = get_device()

    output_dir = "results/tables"
    ensure_dir(output_dir)
    ensure_dir("results/figures")

    manifolds = [
        CircleManifold(),
        SphereManifold(d=2),
        TorusManifold(),
        SwissRollManifold(),
        TwoMoonsManifold(),
        GaussianBlobsManifold(k=10),
    ]

    all_rows = []

    for manifold in manifolds:
        print(f"\nRunning {manifold.name}")

        data = manifold.sample(
            N_SAMPLES,
            device="cpu",
        )

        model = NoisePredictor(
            d_in=manifold.D,
            hidden_dim=256,
            depth=4,
        ).to(device)

        history = train_noise_model(
            model,
            data,
            device,
        )

        rows, spectra = evaluate_model(
            model,
            manifold,
            device,
        )

        all_rows.extend(rows)

        safe_name = manifold.name.replace("/", "_")

        torch.save(
            model.state_dict(),
            f"results/{safe_name}_noise_model.pt",
        )

        with open(
            f"results/{safe_name}_training.json",
            "w",
        ) as f:
            json.dump(
                {"loss": history},
                f,
                indent=2,
            )

    df = pd.DataFrame(all_rows)

    df.to_csv(
        f"{output_dir}/synthetic_dimension.csv",
        index=False,
    )

    print(df)


if __name__ == "__main__":
    main()