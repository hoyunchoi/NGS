import argparse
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
from kuramoto.train import get_edge_index
from NGS.data import NGSDataset, get_loader, preprocess
from NGS.evaluate import get_nrmse
from NGS.model import NGSModel
from path import DATA_DIR, RESULT_DIR


def get_args(options: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp_id", type=str, required=True)
    return parser.parse_args(options)


@torch.no_grad()
def simulate(
    model: NGSModel,
    data_loader: gLoader.DataLoader,
    threshold: float,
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
            edge_index = get_edge_index(state % (2.0 * torch.pi), threshold)  # [2, E]
            # Update edge embedding according to current state
            model._cached["edge"] = model.edge_encoder(
                state.new_empty(edge_index.shape[1], 0)
            )  # [E, 0] -> [E, edge_emb_dim]

            delta_state = model(
                state=torch.cat([state.cos(), state.sin()], dim=-1),
                dt=dt,
                edge_index=edge_index,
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


def main() -> None:
    exp_id_args = get_args()
    exp_id = exp_id_args.exp_id
    result_dir = RESULT_DIR / exp_id
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

    # Load hyperparameters and models
    with open(result_dir / "hyperparameter.yaml", "r") as f:
        args = yaml.safe_load(f)
    args = SimpleNamespace(**args)
    assert args.dataset == "kuramoto"
    threshold = np.pi / args.threshold
    model = NGSModel(
        state_in_dim=2,  # cos(phase), sin(phase)
        state_emb_dim=2 * args.emb_dim,
        state_out_dim=1,  # phase
        dt_emb_dim=args.emb_dim,
        node_in_dim=1,  # omega
        node_emb_dim=args.emb_dim,
        edge_in_dim=0,  # None
        edge_emb_dim=args.emb_dim,
        glob_in_dim=1,  # Normalized coupling
        glob_emb_dim=args.emb_dim,
        depth=args.depth,
        edge2node_aggr="sum",
        node2glob_aggr="min",
        edge2glob_aggr="min",
    )
    model.load_state_dict(torch.load(result_dir / "checkpoint.pth", map_location="cpu"))
    model.to(device)

    # Load dataset
    # test_df = cast(pd.DataFrame, pd.read_pickle(DATA_DIR / "kuramoto_train.pkl"))
    # _, test_data = preprocess(test_df, val_ratio=0.2)
    test_df = cast(pd.DataFrame, pd.read_pickle(DATA_DIR / "kuramoto_long.pkl"))
    _, test_data = preprocess(test_df, val_ratio=1.0)

    true_trajectories = test_data["trajectories"]
    test_dataset = NGSDataset(**test_data, window=-1)
    test_loader = get_loader(test_dataset, batch_size=1, shuffle=False)

    # Simulate
    pred_trajectories, nfes, runtimes = simulate(model, test_loader, threshold, device)
    pd.DataFrame(
        {"trajectory": pred_trajectories, "nfe": nfes, "runtime": runtimes}
    # ).to_pickle(result_dir / f"kuramoto_th{args.threshold}.pkl")
    ).to_pickle(result_dir / f"kuramoto_long_th{args.threshold}.pkl")

    # Measure NRMSE
    nrmses = [  # Measure error without initial condition
        get_nrmse(pred_traj[1:], true_traj[1:])
        for pred_traj, true_traj in zip(pred_trajectories, true_trajectories)
    ]
    print(
        f"NRMSE at threshold pi/{args.threshold}: {np.mean(nrmses):.4f} ± {1.96 * np.std(nrmses) / np.sqrt(len(nrmses)):.4f}",
        flush=True,
    )

    # Report efficiency metrics
    print(f"Average NFE at threshold pi/{args.threshold}: {np.mean(nfes)}", flush=True)
    print(
        f"Average runtime of at threshold pi/{args.threshold}: {np.mean(runtimes)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
