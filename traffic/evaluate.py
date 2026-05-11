import argparse
import pickle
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
from sklearn.preprocessing import StandardScaler

sys.path.append(str(Path(__file__).parents[1]))
from NGS.data import get_loader
from NGS.evaluate import get_mape
from path import DATA_DIR, RESULT_DIR
from traffic.train import TrafficDataset, TrafficModel, preprocess

arr32 = npt.NDArray[np.float32]

IN_WINDOW, OUT_WINDOW = 12, 12
TRAIN_RATIO, VAL_RATIO = 0.7, 0.1
OUT_WINDOWS = [3, 6, 12]  # 3, 6, 12 steps for test


def get_args(options: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp_id", type=str, required=True)
    return parser.parse_args(options)


@torch.no_grad()
def simulate(
    model: TrafficModel,
    data_loader: gLoader.DataLoader,
    device: torch.device,
    out_windows: list[int],
    scaler: StandardScaler,
) -> tuple[dict[int, arr32], float]:
    """
    Predict trajectory for each out_window
    Returns
        pred_traj: dictionary of predicted trajectory for each out_window
                   each trajectory is shape of [S, N]
        runtime
    """
    model.eval()
    trajectories: dict[int, list[torch.Tensor]] = {
        window: [] for window in out_windows  # S * [N, ] for each window
    }

    torch.cuda.synchronize()
    start_time = time.perf_counter()

    for batch_data in data_loader:
        batch_data = batch_data.to(device)

        model.cache(batch_data.node_attr, batch_data.edge_attr, batch_data.glob_attr)
        delta_state = model(  # [N, W_out]
            state=batch_data.x,  # [N, 5*W_in]
            dt=batch_data.dts[0],  # [1, 0]
            edge_index=batch_data.edge_index,  # [2, E]
            batch=batch_data.batch,  # [N, ]
        )
        model.empty_cache()

        last_speed = batch_data.x[:, IN_WINDOW - 1]  # [N, ]
        pred_y = last_speed.unsqueeze(-1) + delta_state  # [N, W_out]

        for window in out_windows:
            trajectories[window].append(pred_y[:, window - 1])  # S * [N, ]

    scaled_pred_trajectories = {
        window: torch.stack(trajectory, dim=0).cpu().numpy()
        for window, trajectory in trajectories.items()
    }
    torch.cuda.synchronize()
    end_time = time.perf_counter()

    # Unscale trajectory
    pred_trajectories = {
        window: (
            cast(np.ndarray, scaler.inverse_transform(trajectory.reshape(-1, 1)))
            .reshape(trajectory.shape)
            .astype(np.float32)
        )
        for window, trajectory in scaled_pred_trajectories.items()
    }

    return pred_trajectories, end_time - start_time


def main() -> None:
    exp_id_args = get_args()
    exp_id = exp_id_args.exp_id
    result_dir = RESULT_DIR / exp_id
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

    # Load hyperparameters and models
    with open(result_dir / "hyperparameter.yaml", "r") as f:
        args = yaml.safe_load(f)
    args = SimpleNamespace(**args)
    assert args.dataset == "pems-bay"

    # Load test data
    df = cast(pd.DataFrame, pd.read_hdf(DATA_DIR / "PEMS-BAY/pems-bay.h5"))
    *_, adj = pd.read_pickle(DATA_DIR / "PEMS-BAY/adj_mx_bay.pkl")
    preprocessed = preprocess(df, adj, IN_WINDOW, OUT_WINDOW, TRAIN_RATIO, VAL_RATIO)
    scaler = preprocessed.pop("scaler")
    num_nodes = preprocessed["trajectory"].shape[1]

    # Dataset for test
    del preprocessed["indices_train"]
    del preprocessed["indices_val"]
    indices_test = preprocessed.pop("indices_test")
    test_dataset = TrafficDataset(**preprocessed, indices=indices_test)
    test_loader = get_loader(test_dataset, batch_size=1, shuffle=False)

    # True trajectories
    true_trajectories: dict[int, npt.NDArray[np.float32]] = {}
    for window in OUT_WINDOWS:
        indices = indices_test[:, 1] + (window - 1)
        true_trajectory = preprocessed["trajectory"][indices]
        true_trajectories[window] = scaler.inverse_transform(
            true_trajectory.reshape(-1, 1)
        ).reshape(true_trajectory.shape)

    # Load model
    model = TrafficModel(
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
    pred_trajectories, runtime = simulate(
        model, test_loader, device, OUT_WINDOWS, scaler
    )
    with open(result_dir / "pred_trajectory.pkl", "wb") as f:
        pickle.dump(pred_trajectories, f)

    # Report accuracy metrics
    for window in OUT_WINDOWS:
        pred_traj = pred_trajectories[window]
        true_traj = true_trajectories[window]

        mae = np.abs(pred_traj - true_traj).mean()
        rmse = np.sqrt(np.square(pred_traj - true_traj).mean())
        mape = get_mape(pred_traj, true_traj)

        print(
            f"{window=}: MAE: {mae:.2f}, RMSE: {rmse:.2f}, MAPE: {mape:.2f}", flush=True
        )
    print(f"{runtime=}")


if __name__ == "__main__":
    main()
