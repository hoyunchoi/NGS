import argparse
import copy
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import numpy as np
import numpy.typing as npt
import pandas as pd
import torch
import torch_geometric.loader as gLoader
import yaml

sys.path.append(str(Path(__file__).parents[1]))
from NGS.data import NGSDataset, add_noise, get_loader, preprocess
from NGS.evaluate import get_nrmse
from NGS.model import NGSModel
from path import DATA_DIR, RESULT_DIR

TIME_HORIZON_IDX = 41  # When T_ext starts
PERTURBATIONS = [0.0, 0.0001, 0.001, 0.01]


def get_args(options: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp_id", type=str, required=True)
    return parser.parse_args(options)


@torch.no_grad()
def simulate(
    model: NGSModel,
    data_loader: gLoader.DataLoader,
    device: torch.device,
) -> tuple[list[npt.NDArray[np.float32]], list[int], list[float]]:
    """
    Same as validate, but return predicted trajectories, nfes, runtimes

    Returns
    trajectories: num_samples * [S+1, N, state_dim], including initial condition
    nfes: [num_samples, ], number of function evaluations for each simulation
    runtimes: [num_samples, ], runtime for each simulation
    """
    model.eval()

    trajectories: list[npt.NDArray[np.float32]] = []
    nfes: list[int] = []
    runtimes: list[float] = []
    for batch_data in data_loader:
        torch.cuda.synchronize()
        start_time = time.perf_counter()

        batch_data = batch_data.to(device)
        model.cache(batch_data.node_attr, batch_data.edge_attr, batch_data.glob_attr)

        state = batch_data.x
        trajectory: list[torch.Tensor] = [state.clone()]
        for dt in batch_data.dts:
            delta_state = model(
                state=state,
                dt=dt,
                edge_index=batch_data.edge_index,
                batch=batch_data.batch,
            )
            state = state + delta_state
            trajectory.append(state.clone())
        model.empty_cache()

        torch.cuda.synchronize()
        end_time = time.perf_counter()

        # Store results
        trajectories.append(torch.stack(trajectory).cpu().numpy())
        nfes.append(len(batch_data.dts))
        runtimes.append(end_time - start_time)

    return trajectories, nfes, runtimes


def measure_lyapunov(
    data: dict[str, list[npt.NDArray[np.float32]]],
    model: NGSModel,
    device: torch.device,
) -> dict[float, list[float]]:

    def get_distance(trajectory1: np.ndarray, trajectory2: np.ndarray) -> np.ndarray:
        """
        Compute distance between two trajectories in 3D Euclidean space

        trajectory1, trajectory2: [S+1, N, 3], including initial state

        Return: [S+1, ]
        """
        delta = trajectory1 - trajectory2
        distance = np.sqrt((delta**2.0).sum(axis=-1))
        mean_distance = distance.mean(axis=1)
        return mean_distance

    true_trajectories = data["trajectories"]  # num_samples * [S, N, 3]
    eval_times = [
        np.insert(np.cumsum(dt), 0, 0.0) for dt in data["dts"]
    ]  # num_samples * [S+1, ]

    exponents: dict[float, list[float]] = {}
    for perturbation in PERTURBATIONS:
        # Add initial perturbation to the true trajectories
        rng = np.random.default_rng(42)
        _, seed_noise = rng.integers(42, size=(2,))
        perturbed_data = copy.deepcopy(data)
        perturbed_data = add_noise(perturbed_data, perturbation, seed_noise)
        perturbed_dataset = NGSDataset(**perturbed_data, window=-1)
        perturbed_loader = get_loader(perturbed_dataset, batch_size=1, shuffle=False)

        # Rollout with perturbed data
        perturbed_trajectories, *_ = simulate(model, perturbed_loader, device)

        # Measure distance between true and perturbed trajectories and and exponent
        distances = [
            get_distance(true_traj, perturbed_traj)
            for true_traj, perturbed_traj in zip(
                true_trajectories, perturbed_trajectories
            )
        ]
        exponents[perturbation] = [
            np.polyfit(eval_time[11:], np.log10(distance[11:]), deg=1)[0]
            for eval_time, distance in zip(eval_times, distances)
        ]

    return exponents


def main() -> None:
    exp_id_args = get_args()
    exp_id = exp_id_args.exp_id
    result_dir = RESULT_DIR / exp_id
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

    # Load hyperparameters and models
    with open(result_dir / "hyperparameter.yaml", "r") as f:
        args = yaml.safe_load(f)
    args = SimpleNamespace(**args)
    assert args.dataset == "rossler"
    model = NGSModel(
        state_in_dim=3,  # 3D position x, y, z
        state_emb_dim=3 * args.emb_dim,
        state_out_dim=3,  # 3D position x, y, z
        dt_emb_dim=args.emb_dim,
        node_in_dim=0,  # None
        node_emb_dim=0,  # None
        edge_in_dim=1,  # Coupling constant K_ij
        edge_emb_dim=args.emb_dim,
        glob_in_dim=3,  # system parameter a, b, c
        glob_emb_dim=3 * args.emb_dim,
        depth=args.depth,
        edge2node_aggr="sum",
        node2glob_aggr="min",
        edge2glob_aggr="min",
    )
    model.load_state_dict(torch.load(result_dir / "checkpoint.pth", map_location="cpu"))
    model.to(device)

    # ------------------------------- Reconstruction -----------------------------
    # Load train dataset for reconstruction
    df = cast(pd.DataFrame, pd.read_pickle(DATA_DIR / "rossler_train.pkl"))
    train_data, _ = preprocess(df, val_ratio=0.2)
    true_trajectories = train_data["trajectories"]

    # Train dataset without corrupted initial condition
    train_dataset = NGSDataset(**train_data, window=-1)
    train_loader = get_loader(train_dataset, batch_size=1, shuffle=False)

    # Simulate
    pred_trajectories, nfes, runtimes = simulate(model, train_loader, device)
    pd.DataFrame(
        {"trajectory": pred_trajectories, "nfe": nfes, "runtime": runtimes}
    ).to_pickle(result_dir / f"rossler_train.pkl")

    # Measure NRMSE
    nrmses = [  # Measure error without initial condition
        get_nrmse(pred_traj[1:], true_traj[1:])
        for pred_traj, true_traj in zip(pred_trajectories, true_trajectories)
    ]
    print(
        f"Reconstruction NRMSE: {np.mean(nrmses):.4f} ± {np.std(nrmses):.4f}",
        flush=True,
    )

    # ------------------------------- Lyapunov Exponent -----------------------------
    exponents = measure_lyapunov(train_data, model, device)
    pd.DataFrame(exponents).to_pickle(result_dir / "lyapunov.pkl")

    for perturbation, exponent in exponents.items():
        print(
            f"Lyapunov exponent at  perturbation ~ N(0, {perturbation}): {np.mean(exponent):.4f}",
            flush=True,
        )

    # ------------------------------- Generalization -----------------------------
    for graph_domain in ["int", "ext"]:
        file_name = f"rossler_test_{graph_domain}.pkl"
        test_df = cast(pd.DataFrame, pd.read_pickle(DATA_DIR / file_name))
        _, test_data = preprocess(test_df, val_ratio=1.0)
        true_trajectories = test_data["trajectories"]

        test_dataset = NGSDataset(**test_data, window=-1)
        test_loader = get_loader(test_dataset, batch_size=1, shuffle=False)

        # Simulate
        pred_trajectories, nfes, runtimes = simulate(model, test_loader, device)

        # Store simulation results
        result_df = pd.DataFrame(
            {"trajectory": pred_trajectories, "nfe": nfes, "runtime": runtimes}
        )
        result_df.to_pickle(result_dir / f"rossler_test_{graph_domain}.pkl")

        # Measure NRMSE at differnt time domain
        nrmses_int = [
            get_nrmse(pred_traj[1:TIME_HORIZON_IDX], true_traj[1:TIME_HORIZON_IDX])
            for pred_traj, true_traj in zip(pred_trajectories, true_trajectories)
        ]
        nrmses_ext = [
            get_nrmse(pred_traj[TIME_HORIZON_IDX:], true_traj[TIME_HORIZON_IDX:])
            for pred_traj, true_traj in zip(pred_trajectories, true_trajectories)
        ]
        print(
            f"Generalization NRMSE at {graph_domain=}, time_domain=int: {np.mean(nrmses_int):.4f} ± {1.96 * np.std(nrmses_int) / np.sqrt(len(nrmses_int)):.4f}",
            flush=True,
        )
        print(
            f"Generalization NRMSE at {graph_domain=}, time_domain=ext: {np.mean(nrmses_ext):.4f} ± {1.96 * np.std(nrmses_ext) / np.sqrt(len(nrmses_ext)):.4f}",
            flush=True,
        )

        # Report efficiency metrics
        print(f"Average NFE of {graph_domain=}: {np.mean(nfes)}", flush=True)
        print(f"Average runtime of {graph_domain=}: {np.mean(runtimes)}", flush=True)


if __name__ == "__main__":
    main()
