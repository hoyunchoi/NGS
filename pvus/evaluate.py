import argparse
import pickle
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import numpy as np
import numpy.typing as npt
import pandas as pd
import torch
import torch_geometric.loader as gLoader
import yaml
from sklearn.preprocessing import MinMaxScaler

sys.path.append(str(Path(__file__).parents[1]))
from NGS.data import get_loader
from path import DATA_DIR, RESULT_DIR
from pvus.train import PVUSDataset, PVUSModel, preprocess

arr32 = npt.NDArray[np.float32]
IN_WINDOW = 12
OUT_WINDOWS = [1, 15, 22]


def get_args(options: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp_id", type=str, required=True)
    return parser.parse_args(options)


@torch.no_grad()
def simulate(
    model: PVUSModel,
    data_loader: gLoader.DataLoader,
    device: torch.device,
    scaler: MinMaxScaler,
) -> dict[int, arr32]:
    """
    Predict trajectory for each out_window
    Returns
    dictionary of predicted trajectory for each out_window
    each trajectory is shape of [S, N]
    """
    model.eval()
    trajectories: dict[int, list[torch.Tensor]] = {
        window: [] for window in OUT_WINDOWS  # S * [N, ] for each window
    }
    for batch_data in data_loader:
        batch_data = batch_data.to(device)

        model.cache(
            batch_data.node_attr, batch_data.edge_attr, batch_data.glob_attr
        )
        delta_state = model(  # [N, W_out]
            state=batch_data.x,  # [N, 5*W_in]
            dt=batch_data.dts[0],  # [1, 0]
            edge_index=batch_data.edge_index,  # [2, E]
            batch=batch_data.batch,  # [N, ]
        )
        model.empty_cache()

        last_generation = batch_data.x[:, IN_WINDOW - 1]  # [N, ]
        pred_y = last_generation.unsqueeze(-1) + delta_state  # [N, W_out]

        for i, window in enumerate(OUT_WINDOWS):
            trajectories[window].append(pred_y[:, i])  # S * [N, ]

    pred_trajectories = {
        window: torch.stack(trajectory, dim=0).cpu().numpy()
        for window, trajectory in trajectories.items()
    }

    return {
        window: (
            cast(np.ndarray, scaler.inverse_transform(trajectory.reshape(-1, 1)))
            .reshape(trajectory.shape)
            .astype(np.float32)
        )
        for window, trajectory in pred_trajectories.items()
    }


def main() -> None:
    exp_id_args = get_args()
    exp_id = exp_id_args.exp_id
    result_dir = RESULT_DIR / exp_id
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

    # Load hyperparameters and models
    with open(result_dir / "hyperparameter.yaml", "r") as f:
        args = yaml.safe_load(f)
    args = SimpleNamespace(**args)
    assert args.dataset == "pv-us"

    # Load test data
    generation = pd.concat(
        [  # type: ignore
            pd.read_hdf(DATA_DIR / f"pv_us/{zone}.h5", key="actual")
            for zone in ["east", "west"]
        ],
        axis=1,
    )
    metadata = pd.concat(
        [  # type: ignore
            pd.read_hdf(DATA_DIR / f"pv_us/{zone}.h5", key="metadata")
            for zone in ["east", "west"]
        ],
        axis=0,
    )
    preprocessed = preprocess(generation, metadata, 0.5)
    scaler = preprocessed.pop("scaler")
    num_nodes = preprocessed["test_generations"].shape[1]

    # Dataset for test
    del preprocessed["train_generations"]
    del preprocessed["val_generations"]
    del preprocessed["train_time_in_day"]
    del preprocessed["val_time_in_day"]
    test_dataset = PVUSDataset(
        trajectory=preprocessed["test_generations"],
        time_in_day=preprocessed["test_time_in_day"],
        edge_index=preprocessed["edge_index"],
        edge_attrs=preprocessed["edge_attr"],
    )
    test_loader = get_loader(test_dataset, batch_size=1, shuffle=False)

    # True trajectories
    true_trajectories: dict[int, npt.NDArray[np.float32]] = {}
    for i, window in enumerate(OUT_WINDOWS):
        true_trajectory: list[npt.NDArray[np.float32]] = []
        for data in test_dataset.data:
            true_traj = data.y[0, :, i].numpy()  # [N, ]

            # [N, ] -> [N, 1] -> [N, ]
            true_traj = (
                scaler.inverse_transform(true_traj.reshape(-1, 1))
                .astype(np.float32)
                .reshape(-1)
            )

            true_trajectory.append(true_traj)
        true_trajectories[window] = np.stack(true_trajectory, axis=0)  # [S, N]

    # Load model
    model = PVUSModel(
        num_nodes=num_nodes,
        state_emb_dim=args.emb_dim,
        node_emb_dim=args.emb_dim,
        edge_emb_dim=args.emb_dim,
        glob_emb_dim=args.emb_dim,
        depth=args.depth,
        edge2node_aggr="sum",
        node2glob_aggr="min",
        edge2glob_aggr="min",
    )

    model.load_state_dict(torch.load(result_dir / "checkpoint.pth", map_location="cpu"))
    model.to(device)

    # Simulate
    pred_trajectories = simulate(model, test_loader, device, scaler)
    with open(result_dir / "pred_trajectory.pkl", "wb") as f:
        pickle.dump(pred_trajectories, f)

    # Report accuracy metrics
    for window in OUT_WINDOWS:
        pred_traj = pred_trajectories[window]
        true_traj = true_trajectories[window]

        mae = np.abs(pred_traj - true_traj).mean()

        print(
            f"{window=}: MAE: {mae:.2f}", flush=True
        )


if __name__ == "__main__":
    main()
