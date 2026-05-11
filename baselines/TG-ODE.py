import argparse
import copy
import itertools
import string
import sys
import time
from pathlib import Path
from typing import Optional, cast
import pickle

import numpy as np
import numpy.typing as npt
import pandas as pd
import torch
import torch.nn.functional as F
import torch_geometric.data as gData
import torch_geometric.nn as gnn
import yaml
from torch import optim
from torch.nn import Identity, Linear, Module
from torch.utils.data import Dataset
from torch_geometric.loader import DataLoader

sys.path.append(str(Path(__file__).parents[1]))
from NGS.data import get_loader, preprocess
from NGS.ema import EMA
from NGS.evaluate import get_nrmse
from NGS.model import count_trainable_param
from NGS.scheduler import CosineScheduler
from path import DATA_DIR, RESULT_DIR

arr32 = npt.NDArray[np.float32]


######################################################################################
# Imported from official repository of TG-ODE: https://github.com/gravins/TG-ODE
# Modify TAGConv layer to use edge_attr
######################################################################################
class TemporalGraphEuler(Module):
    """
    h^l_v = h^(l-1)_v + e * activ_fun(-L X W)
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dim: Optional[int] = None,
        input_time_dim: Optional[int] = None,  # The dimension of time feature vector
        hidden_time_dim: Optional[int] = None,  # The dimension of time feature vector
        time_aggr: Optional[str] = None,  # How to aggregate time and hidden state
        readout: bool = True,
        K: int = 2,
        normalization: bool = True,  # Optional[str] = 'sym',
        epsilon: float = 0.1,
        activ_fun: Optional[str] = "tanh",
        use_previous_state: bool = False,
        bias: bool = True,
    ) -> None:
        super().__init__()

        self.input_dim = input_dim
        self.output_dim = output_dim
        self.hidden_dim = hidden_dim
        self.epsilon = epsilon
        self.K = K
        self.normalization = normalization
        self.activ_fun = (
            getattr(torch, activ_fun) if activ_fun is not None else Identity()
        )
        self.bias = bias
        self.input_time_dim = input_time_dim
        self.hidden_time_dim = hidden_time_dim
        self.use_previous_state = use_previous_state

        inp = self.input_dim
        self.emb = None
        if self.hidden_dim is not None:
            self.emb = Linear(self.input_dim, self.hidden_dim)
            inp = self.hidden_dim

        self.emb_t = None
        self.time_aggr = None
        if self.input_time_dim is not None:
            # Time encoder
            assert (
                self.hidden_time_dim is not None
            ), "hidden_time_dim cannot be None when input_time_dim is not None"
            self.emb_t = Linear(self.input_time_dim, self.hidden_time_dim)

            assert (
                time_aggr == "concat" or time_aggr == "add"
            ), f"time_aggr can be concat, add or None; not {time_aggr}"
            if time_aggr == "concat":
                self.time_aggr = lambda x, y: torch.cat([x, y], dim=1)
                inp = inp + self.hidden_time_dim
            else:
                # Add by default
                assert inp == self.hidden_time_dim
                self.time_aggr = lambda x, y: x + y

        self.conv = gnn.TAGConv(
            in_channels=inp,
            out_channels=inp,
            K=self.K,
            normalize=self.normalization,
            bias=self.bias,
        )

        if not readout:
            assert (
                inp == self.output_dim
            ), "hidden_dim should be the same as output_dim when there is no readout"
        self.readout = Linear(inp, self.output_dim) if readout else None

    def forward(
        self, data: gData.Data, prev_h: Optional[torch.Tensor] = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x, delta_t = data.x, data.delta_t
        edge_index, edge_attr = data.edge_index, data.edge_attr
        t_enc = data.t_enc if hasattr(data, "t_enc") else None

        # Build (node, timestamp) encoding
        h = self.emb(x) if self.emb else x
        if self.emb_t:
            t_enc = self.emb_t(t_enc)
            h = self.time_aggr(h, t_enc)  # type:ignore

        if self.use_previous_state and prev_h is not None:
            h = h + prev_h  # type:ignore

        for _ in range(delta_t):
            conv = self.conv(h, edge_index, edge_attr)
            h = h + self.epsilon * self.activ_fun(conv)

        y = self.readout(h) if self.readout is not None else h
        return y, h  # type:ignore


######################################################################################


class TG_ODE_Data(gData.Data):
    x: torch.Tensor
    edge_index: torch.LongTensor
    t_enc: torch.Tensor
    node_attr: torch.Tensor
    edge_attr: torch.Tensor
    glob_attr: torch.Tensor
    y: torch.Tensor
    delta_t: torch.LongTensor

    def __init__(
        self,
        x: torch.Tensor,
        edge_index: torch.LongTensor,
        t_enc: torch.Tensor,
        node_attr: torch.Tensor,
        edge_attr: torch.Tensor,
        glob_attr: torch.Tensor,
        y: torch.Tensor,
        delta_t: torch.LongTensor,
    ) -> None:
        """
        pyg Data instance for training of the NGS

        Args
        x: [N, state_dim], input state
        edge_index: [2, E], edge index
        t_enc: [W, N, 1], time point
        node_attr: [N, node_dim], node coefficients
        edge_attr: [E, edge_dim], edge coefficients
        glob_attr: [1, glob_dim], global coefficients
        y: [W, N, state_dim], next state(s)
        delta_t: [1, ], time step (average number of function evaluations)
        """

        super().__init__(
            x=x,
            edge_index=edge_index,
            t_enc=t_enc,
            node_attr=node_attr,
            edge_attr=edge_attr,
            glob_attr=glob_attr,
            y=y,
            delta_t=delta_t,
        )

    def __cat_dim__(self, key: str, value, *args, **kwargs):
        if key in ["t_enc", "time_point", "y"]:
            return 1
        return super().__cat_dim__(key, value, *args, **kwargs)


class TG_ODE_Dataset(Dataset):
    def __init__(
        self,
        edge_indices: list[npt.NDArray[np.int64]],
        trajectories: list[arr32],
        dts: list[arr32],
        node_attrs: list[arr32],
        edge_attrs: list[arr32],
        glob_attrs: list[arr32],
        nfev: int,
        window: int = 1,
    ) -> None:
        super().__init__()
        # Number of samples, time steps per sample, and window size
        num_steps = len(trajectories[0])
        window = window + num_steps if window < 0 else min(window, num_steps - 1)
        delta_t = cast(torch.LongTensor, torch.tensor(nfev, dtype=torch.int64))

        self.data: list[TG_ODE_Data] = []
        for sample_idx in range(len(trajectories)):
            trajectory = torch.as_tensor(trajectories[sample_idx])  # [S+1, N, 1]
            num_nodes = trajectory.shape[1]
            time_points = torch.as_tensor(np.cumsum(dts[sample_idx], axis=0)).unsqueeze(
                -1
            )  # [S, 1, 1]
            node_attr = torch.as_tensor(node_attrs[sample_idx])  # [N, node_dim]
            edge_attr = torch.as_tensor(edge_attrs[sample_idx])  # [E, edge_dim]
            glob_attr = torch.as_tensor(glob_attrs[sample_idx])  # [1, glob_dim]
            edge_index = cast(  # [2, E]
                torch.LongTensor, torch.as_tensor(edge_indices[sample_idx])
            )

            for step in range(num_steps - window):
                self.data.append(
                    TG_ODE_Data(
                        x=trajectory[step],  # [N, 1]
                        edge_index=edge_index,  # [2, E]
                        t_enc=time_points[step : step + window].repeat(
                            1, num_nodes, 1
                        ),  # [W, N, 1]
                        node_attr=node_attr,  # [N, node_dim]
                        edge_attr=edge_attr,  # [E, edge_dim]
                        glob_attr=glob_attr,  # [1, glob_dim]
                        y=trajectory[step + 1 : step + window + 1],  # [W, N, 1]
                        delta_t=delta_t,  # [1, ]
                    )
                )

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> TG_ODE_Data:
        return self.data[idx]

    def to(self, device: torch.device) -> None:
        self.data = [data.to(str(device)) for data in self.data]


def get_args(options: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    # Dataset
    parser.add_argument("--dataset", default="kuramoto")
    parser.add_argument("--threshold", type=int, choices=[3, 4, 6])

    # Model
    parser.add_argument("--model", default="TG-ODE")
    parser.add_argument("--hidden_dim", type=int, default=512)
    parser.add_argument("--hidden_time_dim", type=int, default=512)
    parser.add_argument("--time_aggr", choices=["concat", "add"], default="concat")
    parser.add_argument("--K", type=int, default=4)
    parser.add_argument("--normalization", type=int, choices=[0, 1], default=1)
    parser.add_argument("--epsilon", type=float, default=1e-2)
    parser.add_argument(
        "--activation", choices=["tanh", "relu", "gelu"], default="relu"
    )
    parser.add_argument("--nfev", type=int, default=4)
    parser.add_argument("--use_previous_state", type=int, default=0)

    # Learning rate scheduler
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--lr_max", type=float, default=1e-3)
    parser.add_argument("--period", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--lr_max_mult", type=float, default=0.4)
    parser.add_argument("--period_mult", type=float, default=1.0)

    # Training
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--batch_size", type=int, default=64)

    return parser.parse_args(options)


def get_edge_index(phase: torch.Tensor, threshold: float) -> torch.LongTensor:
    """
    Create adjacency matrix where sin(phase_i - phase_j) > sin(threshold)

    phase: [N, 1]

    Return
    edge_index: [2, E]
    """
    num_nodes = len(phase)
    phase_diff = (phase - phase.T).abs()  # [N, N], in the range of [0, 2pi]

    is_connected = torch.logical_or(
        torch.isclose(
            phase_diff,
            torch.full_like(phase_diff, 0.5 * torch.pi),
            rtol=0.0,
            atol=threshold,
        ),
        torch.isclose(
            phase_diff,
            torch.full_like(phase_diff, 1.5 * torch.pi),
            rtol=0.0,
            atol=threshold,
        ),
    )
    is_connected[torch.arange(num_nodes), torch.arange(num_nodes)] = False

    return cast(torch.LongTensor, is_connected.nonzero().T)


def get_edge(
    phase: torch.Tensor,
    threshold: float,
    glob_attr: torch.Tensor,
    ptr: torch.LongTensor,
) -> tuple[torch.LongTensor, torch.Tensor]:
    """
    phase: [BN, 1]
    threshold: float
    glob_attr: [B, glob_dim] = [B, 1]
    ptr: [B+1, ]

    Returns
    edge_index: [2, BE]
    edge_attr: [BE, ]
    """
    edge_indices: list[torch.Tensor] = []
    edge_attrs: list[torch.Tensor] = []

    # Iterate over graphs
    for graph_idx, (start, end) in enumerate(itertools.pairwise(ptr)):
        edge_index = get_edge_index(phase[start:end], threshold)
        edge_attr = torch.full(  # [E, ]
            size=(edge_index.shape[1],),
            fill_value=glob_attr[graph_idx].item(),
            device=edge_index.device,
        )

        edge_indices.append(edge_index + start)  # Increment count
        edge_attrs.append(edge_attr)

    # Concatenate edges
    return cast(torch.LongTensor, torch.cat(edge_indices, dim=-1)), torch.cat(
        edge_attrs, dim=0
    )


def train_wo_previous_state(
    model: TemporalGraphEuler,
    data_loader: DataLoader,
    threshold: float,
    optimizer: optim.Optimizer,
    ema: EMA,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    model.train()
    mse = torch.tensor(0.0, device=device)
    mae = torch.tensor(0.0, device=device)

    for batch_data in data_loader:
        batch_data = batch_data.to(device)
        batch_data.delta_t = batch_data.delta_t[0]

        phase = batch_data.x  # [N, 1]
        batch_data.edge_index, batch_data.edge_attr = get_edge(
            phase, threshold, batch_data.glob_attr, batch_data.ptr
        )
        batch_data.x = torch.cat(  # [N, 3]
            [torch.cos(phase), torch.sin(phase), batch_data.node_attr], dim=1
        )
        batch_data.t_enc = batch_data.t_enc[0]  # [N, 1]

        pred_y, _ = model(batch_data)

        true_y = batch_data.y[0]
        loss = F.mse_loss(pred_y, true_y)
        with torch.no_grad():
            mse += loss.clone()
            mae += F.l1_loss(pred_y, true_y)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        ema.step()

    return mse / len(data_loader), mae / len(data_loader)


def train_w_previous_state(
    model: TemporalGraphEuler,
    data_loader: DataLoader,
    threshold: float,
    optimizer: optim.Optimizer,
    ema: EMA,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    model.train()
    mse = torch.tensor(0.0, device=device)
    mae = torch.tensor(0.0, device=device)

    for batch_data in data_loader:
        batch_data = batch_data.to(device)
        batch_data.delta_t = batch_data.delta_t[0]
        phase = batch_data.x  # [N, 1]

        h: torch.Tensor | None = None

        pred_ys: list[torch.Tensor] = []
        for time_point in batch_data.t_enc.clone():  # [W, N, 1] -> W * [N, 1]
            batch_data.edge_index, batch_data.edge_attr = get_edge(
                phase, threshold, batch_data.glob_attr, batch_data.ptr
            )
            batch_data.x = torch.cat(  # [N, 3]
                [torch.cos(phase), torch.sin(phase), batch_data.node_attr], dim=1
            )
            batch_data.t_enc = time_point  # [N, 1]
            phase, h = model(batch_data, h)
            pred_ys.append(phase.clone())

        pred_y = torch.stack(pred_ys, dim=0)  # [W, N, 1]
        loss = F.mse_loss(pred_y, batch_data.y)
        with torch.no_grad():
            mse += loss.clone()
            mae += F.l1_loss(pred_y, batch_data.y)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        ema.step()

    return mse / len(data_loader), mae / len(data_loader)


@torch.no_grad()
def validate(
    model: TemporalGraphEuler,
    data_loader: DataLoader,
    threshold: float,
    use_previous_state: bool,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    mse = torch.tensor(0.0, device=device)
    mae = torch.tensor(0.0, device=device)

    for batch_data in data_loader:
        batch_data = batch_data.to(device)

        # Initial state
        phase = batch_data.x  # [N, 1]
        h: torch.Tensor | None = None

        pred_ys: list[torch.Tensor] = []
        for time_point in batch_data.t_enc.clone():  # [W, N, 1] -> W * [N, 1]
            batch_data.edge_index, batch_data.edge_attr = get_edge(
                phase, threshold, batch_data.glob_attr, batch_data.ptr
            )
            batch_data.x = torch.cat(  # [N, 3]
                [torch.cos(phase), torch.sin(phase), batch_data.node_attr], dim=1
            )
            batch_data.t_enc = time_point  # [N, 1]
            if use_previous_state:
                phase, h = model(batch_data, h)
            else:
                phase, _ = model(batch_data)
            pred_ys.append(phase.clone())

        pred_y = torch.stack(pred_ys, dim=0)  # [W, N, 1]
        mse += F.mse_loss(pred_y, batch_data.y)
        mae += F.l1_loss(pred_y, batch_data.y)

    return mse / len(data_loader), mae / len(data_loader)


@torch.no_grad()
def simulate(
    model: TemporalGraphEuler,
    data_loader: DataLoader,
    threshold: float,
    use_previous_state: bool,
    device: torch.device,
) -> tuple[list[npt.NDArray[np.float32]], list[int], list[float]]:
    model.eval()

    trajectories: list[torch.Tensor] = []
    nfes: list[int] = []
    runtimes: list[float] = []

    for batch_data in data_loader:
        torch.cuda.synchronize()
        start = time.perf_counter()

        batch_data = batch_data.to(device)

        # Initial state
        phase = batch_data.x  # [N, 1]
        h: torch.Tensor | None = None

        pred_ys: list[torch.Tensor] = []  # W * [N, 1]

        for time_point in batch_data.t_enc.clone():  # [W, N, 1] -> W * [N, 1]
            batch_data.edge_index, batch_data.edge_attr = get_edge(
                phase, threshold, batch_data.glob_attr, batch_data.ptr
            )
            batch_data.x = torch.cat(  # [N, 3]
                [torch.cos(phase), torch.sin(phase), batch_data.node_attr], dim=1
            )
            batch_data.t_enc = time_point  # [N, 1]
            if use_previous_state:
                phase, h = model(batch_data, h)
            else:
                phase, _ = model(batch_data)
            pred_ys.append(phase.clone())

        torch.cuda.synchronize()
        end = time.perf_counter()

        trajectories.append(torch.stack(pred_ys, dim=0))
        nfes.append(len(pred_ys))
        runtimes.append(end - start)

    return [traj.cpu().numpy() for traj in trajectories], nfes, runtimes


def main() -> None:
    args = get_args()
    threshold = np.pi / args.threshold
    use_previous_state = bool(args.use_previous_state)
    # Overwrite batch size when using previous state for prediction
    if use_previous_state:
        args.batch_size = 1

    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    exp_id = "".join(np.random.choice(list(string.ascii_lowercase + string.digits), 8))

    # Load data
    df = cast(pd.DataFrame, pd.read_pickle(DATA_DIR / "kuramoto_train.pkl"))
    train_data, val_data = preprocess(df, val_ratio=0.2)
    del train_data["is_missings"]
    del val_data["is_missings"]

    # if use previous state, train entire trajectory at once
    train_window = -1 if use_previous_state else 1
    train_dataset = TG_ODE_Dataset(**train_data, window=train_window, nfev=args.nfev)
    val_dataset = TG_ODE_Dataset(**val_data, window=-1, nfev=args.nfev)
    train_loader = get_loader(train_dataset, shuffle=True, batch_size=args.batch_size)
    val_loader = get_loader(val_dataset, shuffle=False, batch_size=1)

    # Model
    model = TemporalGraphEuler(
        input_dim=3,
        output_dim=1,
        hidden_dim=args.hidden_dim,
        input_time_dim=1,
        hidden_time_dim=args.hidden_time_dim,
        time_aggr=args.time_aggr,
        readout=True,
        K=args.K,
        normalization=args.normalization,
        epsilon=args.epsilon,
        activ_fun=args.activation,
        use_previous_state=use_previous_state,
        bias=True,
    ).to(device)
    ema = EMA(model)

    # Training configuration
    optimizer = optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = CosineScheduler(
        optimizer,
        args.lr_max,
        args.period,
        args.warmup,
        args.lr_max_mult,
        args.period_mult,
    )
    train = train_w_previous_state if use_previous_state else train_wo_previous_state

    # Training trajectory
    train_mses: list[torch.Tensor] = []
    train_maes: list[torch.Tensor] = []
    val_mses: list[torch.Tensor] = []
    val_maes: list[torch.Tensor] = []
    best_val_mae = np.inf
    best_state_dict = copy.deepcopy(ema.state_dict())

    # Ready to train
    print(f"Start running experiment {exp_id}", flush=True)
    print(f"Number of trainable parameters : {count_trainable_param(model)}", flush=True)

    # ---------------------------------- Start training --------------------------------
    for epoch in range(args.epochs):
        train_mse, train_mae = train(
            model, train_loader, threshold, optimizer, ema, device
        )

        scheduler.step()
        with ema():
            val_mse, val_mae = validate(
                model, val_loader, threshold, use_previous_state, device
            )

        # Logging
        train_mses.append(train_mse)
        train_maes.append(train_mae)
        val_mses.append(val_mse)
        val_maes.append(val_mae)

        # Save best model
        if val_mae < best_val_mae:
            best_val_mae = val_mae
            best_state_dict = copy.deepcopy(ema.state_dict())
            print(f"Best at {epoch=}, {train_mae=:.4e}, {val_mae=:.4e}", flush=True)

    # ---------------------------------- Finish training --------------------------------
    result_dir = RESULT_DIR / exp_id
    result_dir.mkdir(parents=True, exist_ok=True)

    # Hyperparameter
    with open(result_dir / "hyperparameter.yaml", "w") as f:
        yaml.safe_dump(vars(args), f)

    # State dictionary
    ema.load_state_dict(best_state_dict)
    with ema():
        torch.save(model.state_dict(), result_dir / "checkpoint.pth")

    # Loss history
    loss_df = pd.DataFrame.from_dict(
        {
            "train_mse": [mse.item() for mse in train_mses],
            "train_mae": [mae.item() for mae in train_maes],
            "val_mse": [mse.item() for mse in val_mses],
            "val_mae": [mae.item() for mae in val_maes],
        }
    )
    loss_df.to_csv(result_dir / "loss.txt", sep="\t", index=False)

    # ------------------------------- Rollout evaluation -----------------------------
    true_trajectories = [batch_data.y.numpy() for batch_data in val_loader]
    with ema():
        pred_trajectories, nfes, runtimes = simulate(
            model, val_loader, threshold, use_previous_state, device
        )

    nrmse = np.array(
        [
            get_nrmse(pred_traj, true_traj)
            for pred_traj, true_traj in zip(pred_trajectories, true_trajectories)
        ]
    )

    # Report performance
    print(f"nfe: {np.mean(nfes)}", flush=True)
    print(f"runtime: {np.mean(runtimes)}", flush=True)
    print(f"NRMSE: {nrmse.mean():.4e} ± {1.96 * nrmse.std() / np.sqrt(len(nrmse)):.4e}", flush=True)





    # ------------------------------- Rollout evaluation2 -----------------------------
    # Load data
    df = cast(pd.DataFrame, pd.read_pickle(DATA_DIR / "kuramoto_long.pkl"))
    _, test_data = preprocess(df, val_ratio=1.0)
    del test_data["is_missings"]

    # if use previous state, train entire trajectory at once
    train_window = -1 if use_previous_state else 1
    test_dataset = TG_ODE_Dataset(**test_data, window=-1, nfev=args.nfev)
    test_loader = get_loader(test_dataset, shuffle=False, batch_size=1)

    true_trajectories = [batch_data.y.numpy() for batch_data in test_loader]
    with ema():
        pred_trajectories, nfes, runtimes = simulate(
            model, test_loader, threshold, use_previous_state, device
        )

    with open(result_dir / "trajectories.pkl", "wb") as f:
        pickle.dump(
            {
                "true_trajectories": true_trajectories,
                "pred_trajectories": pred_trajectories,
            },
            f,
        )
    nrmse = np.array(
        [
            get_nrmse(pred_traj, true_traj)
            for pred_traj, true_traj in zip(pred_trajectories, true_trajectories)
        ]
    )


    # Report performance
    print(f"nfe: {np.mean(nfes)}", flush=True)
    print(f"runtime: {np.mean(runtimes)}", flush=True)
    print(f"NRMSE: {nrmse.mean():.4e} ± {1.96 * nrmse.std() / np.sqrt(len(nrmse)):.4e}", flush=True)

if __name__ == "__main__":
    main()
