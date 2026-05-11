import argparse
import copy
import string
import sys
import time
from pathlib import Path
from typing import cast
import pickle

import numpy as np
import numpy.typing as npt
import pandas as pd
import torch
import torch.nn.functional as F
import torchdiffeq as ode
import yaml
from sklearn.preprocessing import MinMaxScaler
from torch import nn, optim
from torch_geometric.loader import DataLoader

sys.path.append(str(Path(__file__).parents[1]))
from NGS.data import NGSData, NGSDataset, add_noise, get_loader, preprocess
from NGS.ema import EMA
from NGS.evaluate import get_nrmse
from NGS.model import count_trainable_param
from NGS.scheduler import CosineScheduler
from path import DATA_DIR, RESULT_DIR

NOISE = 1e-3
MISSING = 0.0
INPUT_DIM = {"heat": 1, "rossler": 6}
OUTPUT_DIM = {"heat": 1, "rossler": 3}
TIME_HORIZON_IDX = {"heat": 21, "rossler": 41}  # When T_ext starts


######################################################################################
# Imported from official repository of NDCN: https://github.com/calvin-zcx/ndcn
# Add self.nfe in ODEFunc class to track nfe
######################################################################################
class ODEFunc(nn.Module):  # A kind of ODECell in the view of RNN
    def __init__(self, hidden_size, A, dropout=0.0, no_graph=False, no_control=False):
        super(ODEFunc, self).__init__()
        self.hidden_size = hidden_size
        self.dropout = dropout
        self.dropout_layer = nn.Dropout(dropout)
        self.A = A  # N_node * N_node
        self.nfe = 0
        self.wt = nn.Linear(hidden_size, hidden_size)
        self.no_graph = no_graph
        self.no_control = no_control

    def forward(self, t, x):  # How to use t?
        """
        :param t:  end time tick, if t is not used, it is an autonomous system
        :param x:  initial value   N_node * N_dim   400 * hidden_size
        :return:
        """
        self.nfe += 1
        if not self.no_graph:
            if hasattr(self.A, "is_sparse") and self.A.is_sparse:
                x = torch.sparse.mm(self.A, x)
            else:
                x = torch.mm(self.A, x)
        if not self.no_control:
            x = self.wt(x)
        x = self.dropout_layer(x)
        # x = torch.tanh(x)
        x = F.relu(x)
        # !!!!! Not use relu seems doesn't  matter!!!!!! in theory. Converge faster !!! Better than tanh??
        # x = torch.sigmoid(x)
        return x


class ODEBlock(nn.Module):
    def __init__(
        self,
        odefunc,
        rtol=0.01,
        atol=0.001,
        method="dopri5",
        adjoint=False,
        terminal=False,
    ):  # vt,         :param vt:
        """
        :param odefunc: X' = f(X, t, G, W)
        :param rtol: optional float64 Tensor specifying an upper bound on relative error,
            per element of `y`.
        :param atol: optional float64 Tensor specifying an upper bound on absolute error,
            per element of `y`.
        :param method:
            'explicit_adams': AdamsBashforth,
            'fixed_adams': AdamsBashforthMoulton,
            'adams': VariableCoefficientAdamsBashforth,
            'tsit5': Tsit5Solver,
            'dopri5': Dopri5Solver,
            'euler': Euler,
            'midpoint': Midpoint,
            'rk4': RK4,
        """

        super(ODEBlock, self).__init__()
        self.odefunc = odefunc
        # self.integration_time_vector = vt  # time vector
        self.rtol = rtol
        self.atol = atol
        self.method = method
        self.adjoint = adjoint
        self.terminal = terminal

    def forward(self, vt, x):
        integration_time_vector = vt.type_as(x)
        if self.adjoint:
            out = ode.odeint_adjoint(
                self.odefunc,
                x,
                integration_time_vector,
                rtol=self.rtol,
                atol=self.atol,
                method=self.method,
            )
        else:
            out = ode.odeint(
                self.odefunc,
                x,
                integration_time_vector,
                rtol=self.rtol,
                atol=self.atol,
                method=self.method,
            )
        # return out[-1]
        return out[-1] if self.terminal else out  # type:ignore


class NDCN(nn.Module):  # myModel
    def __init__(
        self,
        input_size,
        hidden_size,
        A,
        num_classes,
        dropout=0.0,
        no_embed=False,
        no_graph=False,
        no_control=False,
        rtol=0.01,
        atol=0.001,
        method="dopri5",
        adjoint=False,
    ):
        super(NDCN, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.A = A  # N_node * N_node
        self.num_classes = num_classes

        self.dropout = dropout
        self.dropout_layer = nn.Dropout(dropout)

        self.no_embed = no_embed
        self.no_graph = no_graph
        self.no_control = no_control

        self.rtol = rtol
        self.atol = atol
        self.method = method

        self.input_layer = nn.Sequential(
            nn.Linear(input_size, hidden_size, bias=True),
            nn.Tanh(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.neural_dynamic_layer = ODEBlock(
            ODEFunc(
                hidden_size,
                A,
                dropout=dropout,
                no_graph=no_graph,
                no_control=no_control,
            ),  # OM
            rtol=rtol,
            atol=atol,
            method=method,
            adjoint=adjoint,
        )  # t is like  continuous depth
        self.output_layer = nn.Linear(hidden_size, num_classes, bias=True)

    #! This is modified from the original code so that it can be used for different graphs
    def forward(self, vt, x, A):  # How to use t?
        """
        :param t:  end time tick, if t is not used, it is an autonomous system
        :param x:  initial value   N_node * N_dim   400 * hidden_size
        :return:
        """
        #! set new graph
        self.A = A
        self.neural_dynamic_layer.odefunc.A = A

        #! back to original code
        if not self.no_embed:
            x = self.input_layer(x)
        hvx = self.neural_dynamic_layer(vt, x)
        output = self.output_layer(hvx)
        return output


######################################################################################
def get_weighted_normalized_laplacian(batch_data: NGSData) -> torch.Tensor:
    num_nodes, device = len(batch_data.x), batch_data.x.device

    weighted_adj = torch.sparse_coo_tensor(
        batch_data.edge_index, batch_data.edge_attr.squeeze(), (num_nodes, num_nodes)
    )

    # Sum along dim=1 keeping result as sparse tensor
    weighted_degree = torch.sparse.sum(weighted_adj, dim=1).to_dense()

    # Create sparse diagonal matrix of degree^(-0.5)
    weighted_degree_inv_sqrt = torch.sparse_coo_tensor(
        indices=torch.stack([torch.arange(num_nodes, device=device)] * 2),
        values=weighted_degree.pow(-0.5),
        size=(num_nodes, num_nodes),
    )

    # Create sparse identity matrix
    identity = torch.sparse_coo_tensor(
        indices=torch.stack([torch.arange(num_nodes, device=device)] * 2),
        values=torch.ones(num_nodes, device=device),
        size=(num_nodes, num_nodes),
    )

    # Compute normalized Laplacian using sparse operations
    weighted_normalized_lap = (
        identity - weighted_degree_inv_sqrt @ weighted_adj @ weighted_degree_inv_sqrt
    )
    return weighted_normalized_lap


def get_args(options: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    # Dataset
    parser.add_argument("--dataset", choices=["heat", "rossler"])
    parser.add_argument(
        "--seed", type=int, default=42, help="Seed for train data corruption"
    )
    parser.add_argument(
        "--missing",
        type=float,
        default=MISSING,
        help="Missing fraction for train data corruption",
    )
    parser.add_argument(
        "--noise",
        type=float,
        default=NOISE,
        help="Standard deviation of Gaussian noise for train data corruption",
    )

    # Model
    parser.add_argument("--hidden_dim", type=int, default=1024)
    parser.add_argument("--method", choices=["euler", "dopri5"], default="euler")
    parser.add_argument("--adjoint", type=int, default=0, choices=[0, 1])
    parser.add_argument("--dropout", type=float, default=0.0)

    # Learning rate scheduler
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--lr_max", type=float, default=1e-3)
    parser.add_argument("--period", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--lr_max_mult", type=float, default=0.5)
    parser.add_argument("--period_mult", type=float, default=1.5)

    # Training
    parser.add_argument("--epochs", type=int, default=405)
    parser.add_argument("--weight_decay", type=float, default=1e-2)
    parser.add_argument("--batch_size", type=int, default=1)

    return parser.parse_args(options)


def train(
    model: NDCN,
    data_loader: DataLoader,
    optimizer: optim.Optimizer,
    ema: EMA,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    model.train()
    mse = torch.tensor(0.0, device=device)
    mae = torch.tensor(0.0, device=device)

    for batch_data in data_loader:
        batch_data = batch_data.to(device)

        # batch_data.dts: [W, B, 1]
        eval_times = batch_data.dts.cumsum(dim=0).squeeze(-1)  # [W, B]
        window_size, num_samples = eval_times.shape

        # Combine all evaluation times
        combined_eval_times, inverse_indices = torch.unique(
            eval_times.reshape(-1), sorted=True, return_inverse=True
        )

        # Mapping from sample index to its time indices in combined_eval_times
        time_indices_map: dict[int, torch.LongTensor] = {}
        for sample_idx in range(num_samples):
            time_indices_map[sample_idx] = inverse_indices[
                sample_idx * window_size : (sample_idx + 1) * window_size
            ]

        x = torch.cat([batch_data.x, batch_data.glob_attr[batch_data.batch]], dim=1)
        weighted_normalized_lap = get_weighted_normalized_laplacian(batch_data)

        combined_pred = model(combined_eval_times, x, weighted_normalized_lap)

        pred_ys: list[torch.Tensor] = []  # Ns * [W, N, state_dim]
        for sample_idx in range(num_samples):
            start_node, end_node = (
                batch_data.ptr[sample_idx],
                batch_data.ptr[sample_idx + 1],
            )
            time_index = time_indices_map[sample_idx]
            pred_ys.append(combined_pred[time_index, start_node:end_node, :])

        pred_y = torch.cat(pred_ys, dim=1)  # [W, BN, state_dim]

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
    model: NDCN, data_loader: DataLoader, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    mse = torch.tensor(0.0, device=device)
    mae = torch.tensor(0.0, device=device)

    for batch_data in data_loader:
        batch_data = batch_data.to(device)

        eval_times = batch_data.dts.cumsum(0).squeeze()  # [S, ]
        x = torch.cat([batch_data.x, batch_data.glob_attr[batch_data.batch]], dim=1)
        weighted_normalized_lap = get_weighted_normalized_laplacian(batch_data)

        pred_y = model(eval_times, x, weighted_normalized_lap)
        mse += F.mse_loss(pred_y, batch_data.y)
        mae += F.l1_loss(pred_y, batch_data.y)

    return mse / len(data_loader), mae / len(data_loader)


@torch.no_grad()
def simulate(
    model: NDCN, data_loader: DataLoader, device: torch.device
) -> tuple[list[npt.NDArray[np.float32]], list[int], list[float]]:
    """
    Returns
    trajectories: [Ns, S+1, N, state_dim], including initial condition
    nfes: [Ns, ], number of function evaluations for each simulation
    runtimes: [Ns, ], runtime for each simulation
    """

    model.eval()

    trajectories: list[torch.Tensor] = []
    nfes: list[int] = []
    runtimes: list[float] = []

    for batch_data in data_loader:
        torch.cuda.synchronize()
        start = time.perf_counter()

        batch_data = batch_data.to(device)
        model.neural_dynamic_layer.odefunc.nfe = 0

        eval_times = batch_data.dts.cumsum(0).squeeze()  # [S, ]
        x = torch.cat([batch_data.x, batch_data.glob_attr[batch_data.batch]], dim=1)
        weighted_normalized_lap = get_weighted_normalized_laplacian(batch_data)

        trajectory = model(eval_times, x, weighted_normalized_lap)

        torch.cuda.synchronize()
        end = time.perf_counter()

        trajectories.append(trajectory)
        nfes.append(model.neural_dynamic_layer.odefunc.nfe)
        runtimes.append(end - start)

    return [traj.cpu().numpy() for traj in trajectories], nfes, runtimes


def measure_lyapunov(
    data: dict[str, list[npt.NDArray[np.float32]]],
    model: NDCN,
    ema: EMA,
    scaler: MinMaxScaler,
    device: torch.device,
) -> list[float]:
    """
    Laypunov exponent for initial perturbation ~ N(0, 0.001)
    """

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

    true_trajectories = [  # num_samples * [S, N, 3]
        scaler.inverse_transform(traj.reshape(-1, 3)).reshape(traj.shape)[1:]
        for traj in data["trajectories"]
    ]
    eval_times = [np.cumsum(dt) for dt in data["dts"]]  # num_samples * [S, ]

    # Add initial perturbation to the true trajectories
    rng = np.random.default_rng(42)
    _, seed_noise = rng.integers(42, size=(2,))
    perturbed_data = copy.deepcopy(data)
    perturbed_data = add_noise(perturbed_data, 0.001, seed_noise)
    perturbed_dataset = NGSDataset(**perturbed_data, window=-1)
    perturbed_loader = get_loader(perturbed_dataset, batch_size=1, shuffle=False)

    # Rollout with perturbed data
    with ema():
        perturbed_trajectories, *_ = simulate(model, perturbed_loader, device)
    perturbed_trajectories = [
        scaler.inverse_transform(traj.reshape(-1, 3)).reshape(traj.shape)
        for traj in perturbed_trajectories
    ]

    distances = [
        get_distance(true_traj, perturbed_traj)
        for true_traj, perturbed_traj in zip(true_trajectories, perturbed_trajectories)
    ]
    exponents: list[float] = [
        np.polyfit(eval_time[11:], np.log10(distance[11:]), deg=1)[0]
        for eval_time, distance in zip(eval_times, distances)
    ]

    return exponents


def main() -> None:
    args = get_args()
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    exp_id = "".join(np.random.choice(list(string.ascii_lowercase + string.digits), 8))

    # Load data
    df = cast(pd.DataFrame, pd.read_pickle(DATA_DIR / f"{args.dataset}_train.pkl"))
    train_data, val_data = preprocess(df, val_ratio=0.2)
    rng = np.random.default_rng(42)
    _, seed_noise = rng.integers(42, size=(2,))
    assert args.missing == 0.0
    train_data = add_noise(train_data, args.noise, seed_noise)

    # Min-Max scaing
    scaler = MinMaxScaler()
    scaler.fit(
        np.concatenate(  # [Ns * (S+1) * N, state_dim=3]
            [
                traj.reshape(-1, OUTPUT_DIM[args.dataset])
                for traj in train_data["trajectories"]
            ],
            axis=0,
        )
    )
    train_trajectory_shapes = [traj.shape for traj in train_data["trajectories"]]
    train_data["trajectories"] = [
        scaler.transform(traj.reshape(-1, OUTPUT_DIM[args.dataset])).reshape(*shape)
        for shape, traj in zip(train_trajectory_shapes, train_data["trajectories"])
    ]
    val_trajectory_shapes = [traj.shape for traj in val_data["trajectories"]]
    val_data["trajectories"] = [
        scaler.transform(traj.reshape(-1, OUTPUT_DIM[args.dataset])).reshape(*shape)
        for shape, traj in zip(val_trajectory_shapes, val_data["trajectories"])
    ]

    # Dataset and data loader
    train_dataset = NGSDataset(**train_data, window=-1)
    val_dataset = NGSDataset(**val_data, window=-1)
    train_loader = get_loader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = get_loader(val_dataset, batch_size=1, shuffle=False)

    # Model
    model = NDCN(
        input_size=INPUT_DIM[args.dataset],
        hidden_size=args.hidden_dim,
        A=torch.empty(0, 0),  #! A will be updated in the forward process
        num_classes=OUTPUT_DIM[args.dataset],
        dropout=args.dropout,
        method=args.method,
        adjoint=bool(args.adjoint),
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
            model, train_loader, optimizer, ema, device
        )
        scheduler.step()
        with ema():
            val_mse, val_mae = validate(model, val_loader, device)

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

    # ------------------------------- Simulation -----------------------------
    for graph_domain in ["int", "ext"]:
        file_name = f"{args.dataset}_test_{graph_domain}.pkl"
        test_df = cast(pd.DataFrame, pd.read_pickle(DATA_DIR / file_name))
        _, test_data = preprocess(test_df, val_ratio=1.0)

        # Min-Max scaling for rossler dataset
        true_trajectory_shapes = [
            traj[1:].shape for traj in test_data["trajectories"]
        ]
        test_data["trajectories"] = [
            scaler.transform(traj[1:].reshape(-1, OUTPUT_DIM[args.dataset])).reshape(*shape)
            for shape, traj in zip(
                true_trajectory_shapes, test_data["trajectories"]
            )
        ]
        test_dataset = NGSDataset(**test_data, window=-1)
        test_loader = get_loader(test_dataset, batch_size=1, shuffle=False)
        true_trajectories = [batch_data.y.numpy() for batch_data in test_loader]

        with ema():
            pred_trajectories, nfes, runtimes = simulate(
                model, test_loader, device
            )

        time_horizon_idx = TIME_HORIZON_IDX[args.dataset]
        nrmses = {}

        # NRMSE in T_int domain
        nrmses["int"] = np.array(
            [
                get_nrmse(pred_traj[1:time_horizon_idx], true_traj[1:time_horizon_idx])
                for pred_traj, true_traj in zip(pred_trajectories, true_trajectories)
            ]
        )

        # NRMSE in T_ext domain
        nrmses["ext"] = np.array(
            [
                get_nrmse(pred_traj[time_horizon_idx:], true_traj[time_horizon_idx:])
                for pred_traj, true_traj in zip(pred_trajectories, true_trajectories)
            ]
        )

        # Report performance
        print(file_name, flush=True)
        print(f"nfe in {graph_domain=}: {np.mean(nfes)}", flush=True)
        print(f"runtime in {graph_domain=}: {np.mean(runtimes)}", flush=True)
        for time_domain, nrmse in nrmses.items():
            print(f"NRMSE in {graph_domain=}, {time_domain=}: ", end="", flush=True)
            print(
                f"{np.mean(nrmse):.4e} ± {1.96 * nrmse.std() / np.sqrt(len(nrmse)):.4e}", flush=True
            )

    # Get lyapunov exponent if dataset is rossler
    if args.dataset == "rossler":
        exponents = measure_lyapunov(val_data, model, ema, scaler, device)
        print(
            f"Lyapunov exponent at perturbation ~ N(0, 0.001): {np.mean(exponents):.4e} ± {1.96 * np.std(exponents) / np.sqrt(len(exponents)):.4e}", flush=True
        )


    # ------------------------------- Simulation -----------------------------
    file_name = f"{args.dataset}_longer_{graph_domain}.pkl"
    test_df = cast(pd.DataFrame, pd.read_pickle(DATA_DIR / file_name))
    _, test_data = preprocess(test_df, val_ratio=1.0)

    # Min-Max scaling
    true_trajectory_shapes = [traj[1:].shape for traj in test_data["trajectories"]]
    test_data["trajectories"] = [
        scaler.transform(traj[1:].reshape(-1, 3)).reshape(*shape)
        for shape, traj in zip(true_trajectory_shapes, test_data["trajectories"])
    ]
    test_dataset = NGSDataset(**test_data, window=-1)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)  # type: ignore
    true_trajectories = [batch_data.y.numpy() for batch_data in test_loader]

    with ema():
        pred_trajectories, nfes, runtimes = simulate(model, test_loader, device)


    with open(result_dir / "trajectories.pkl", "wb") as f:
        pickle.dump(
            {
                "true_trajectories": true_trajectories,
                "pred_trajectories": pred_trajectories,
            },
            f,
        )


    time_horizon_idx = TIME_HORIZON_IDX[args.dataset]
    nrmses = {}

    # NRMSE in T_int domain
    nrmses["int"] = np.array(
        [
            get_nrmse(pred_traj[1:time_horizon_idx], true_traj[1:time_horizon_idx])
            for pred_traj, true_traj in zip(pred_trajectories, true_trajectories)
        ]
    )

    # NRMSE in T_ext domain
    nrmses["ext"] = np.array(
        [
            get_nrmse(pred_traj[time_horizon_idx:], true_traj[time_horizon_idx:])
            for pred_traj, true_traj in zip(pred_trajectories, true_trajectories)
        ]
    )

    # Report performance
    print(file_name, flush=True)
    print(f"nfe in {graph_domain=}: {np.mean(nfes)}", flush=True)
    print(f"runtime in {graph_domain=}: {np.mean(runtimes)}", flush=True)
    for time_domain, nrmse in nrmses.items():
        print(f"NRMSE in {graph_domain=}, {time_domain=}: ", end="", flush=True)
        print(
            f"{np.mean(nrmse):.4e} ± {1.96 * nrmse.std() / np.sqrt(len(nrmse)):.4e}", flush=True
        )
    print()

    # Get lyapunov exponent if dataset is rossler
    if args.dataset == "rossler":
        exponents = measure_lyapunov(val_data, model, ema, scaler, device)
        print(
            f"Lyapunov exponent at perturbation ~ N(0, 0.001): {np.mean(exponents):.4e} ± {1.96 * np.std(exponents) / np.sqrt(len(exponents)):.4e}", flush=True
        )




if __name__ == "__main__":
    main()
