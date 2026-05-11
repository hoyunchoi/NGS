import argparse
import copy
import itertools
import string
import sys
from pathlib import Path
from typing import Any, Self, cast

import numpy as np
import numpy.typing as npt
import pandas as pd
import torch
import torch.nn.functional as F
import torch_geometric.loader as gLoader
import yaml
from sklearn.preprocessing import StandardScaler
from torch import nn, optim

sys.path.append(str(Path(__file__).parents[1]))
from NGS.data import NGSData, NGSDataset, get_loader
from NGS.ema import EMA
from NGS.model import MLP, NGSModel, count_trainable_param
from NGS.scheduler import CosineScheduler
from path import DATA_DIR, RESULT_DIR

arr32 = npt.NDArray[np.float32]
arr64 = npt.NDArray[np.float64]

IN_WINDOW, OUT_WINDOW = 12, 12
TRAIN_RATIO, VAL_RATIO = 0.7, 0.1


def preprocess(
    df: pd.DataFrame,
    adj: arr32,
    in_window: int,
    out_window: int,
    train_ratio: float,
    val_ratio: float,
) -> dict[str, Any]:
    """
    Preprocess the Traffic speeds
    N: number of nodes
    E: number of edges
    S: number of time steps

    Args:
    df: [S, N], dataframe containing speed of each node
    adj: [N, N], weighted adjacency matrix
    in_window: int, number of input time steps
    out_window: int, number of output time steps
    train_ratio: ratio of training speeds
    val_ratio: ratio of validation speeds

    Return:
    Dictionary containing the following keys
        - scaler: StandardScaler, scaler for normalization
        - trajectory: [S, N], normalized speed speeds
        - time_in_day: [S, ], time in day in a unit of 5 minuts
        - day_in_week: [S, ], day in week in a unit of day
        - indices_train: [num_samples_train, 3], start, middle, end
        - indices_val: [num_samples_val, 3], start, middle, end
        - indices_test: [num_samples_test, 3], start, middle, end
        - edge_index: [2, E], edge index
        - edge_attr: [E, ], edge attribute
    """
    # Number of steps, samples
    trajectory = df.values.astype(np.float32)  # [num_steps, num_nodes]
    num_steps, num_nodes = trajectory.shape
    num_samples = num_steps - in_window - out_window + 1

    # Train, val, test split
    num_samples_train = round(num_samples * train_ratio)
    num_samples_val = round(num_samples * val_ratio)
    indices = np.stack(  # start, middle, end indices
        [
            np.arange(num_samples),
            np.arange(num_samples) + in_window,
            np.arange(num_samples) + in_window + out_window,
        ],
        axis=-1,
    )
    indices_train = indices[:num_samples_train]
    indices_val = indices[num_samples_train : num_samples_train + num_samples_val]
    indices_test = indices[num_samples_train + num_samples_val :]

    # Normalize: fit on training speeds
    scaler = StandardScaler()
    scaler.fit(trajectory[: num_samples_train + in_window - 1].reshape(-1, 1))
    trajectory = (
        cast(arr64, scaler.transform(trajectory.reshape(-1, 1)))
        .reshape(trajectory.shape)
        .astype(np.float32)
    )

    # Timestamps
    # Time in day in a unit of 5 minuts
    time_in_day = np.divide(
        df.index.values - df.index.values.astype("datetime64[D]"),
        np.timedelta64(5, "m"),
    ).astype(np.int64)
    time_in_day = np.clip(time_in_day, 0, 287)  # [S, ]

    # Day in week in a unit of day
    day_in_week = df.index.dayofweek.values.astype(np.int64)  # type: ignore
    day_in_week = np.clip(day_in_week, 0, 6)  # [S, ]

    # Graph
    edge_index, edge_attr = [], []
    adj -= np.eye(num_nodes, dtype=np.float32)  # remove self-loops
    for i, j in itertools.product(range(num_nodes), range(num_nodes)):
        if i != j and adj[i, j] != 0:
            edge_index.append([i, j])
            edge_attr.append(1.0 - adj[i, j])

    # Store
    return {
        "scaler": scaler,
        "trajectory": trajectory,
        "time_in_day": time_in_day,
        "day_in_week": day_in_week,
        "indices_train": indices_train,
        "indices_val": indices_val,
        "indices_test": indices_test,
        "edge_index": np.array(edge_index, dtype=np.int64).T,  # [2, E]
        "edge_attr": np.array(edge_attr, dtype=np.float32),  # [E, ]
    }


class TrafficDataset(NGSDataset):
    def __init__(
        self,
        trajectory: arr32,
        time_in_day: npt.NDArray[np.int64],
        day_in_week: npt.NDArray[np.int64],
        indices: npt.NDArray[np.int64],
        edge_index: npt.NDArray[np.int64],
        edge_attr: arr32,
    ) -> None:
        """
        trajectory: [num_steps, num_nodes]
        time_in_day: [num_steps, ]
        day_in_week: [num_steps, ]
        indices: [num_samples, 3], start, middle, end
        edge_index: [2, E]
        edge_attr: [E, ]
        """
        num_nodes = trajectory.shape[1]
        node_attr = torch.arange(num_nodes).unsqueeze(-1)  # [N, 1]
        is_missing = torch.zeros(num_nodes, dtype=torch.bool)
        dts = torch.empty(1, 1, 0)  # [1, 1, 0]

        self.data: list[NGSData] = []
        for idx in indices:
            start, middle, end = idx

            x = torch.tensor(trajectory[start:middle]).T  # [N, W_in]
            y = torch.tensor(trajectory[middle:end]).T  # [N, W_out]

            tid = int(time_in_day[middle])  # int64, scalar
            diw = int(day_in_week[middle])  # int64, scalar
            glob_attr = torch.tensor([tid, diw], dtype=torch.int64).unsqueeze(
                0
            )  # [1, 2]

            self.data.append(
                NGSData(
                    x=x,  # [N, W_in]
                    # x=x,  # [N, 5 * W_in]
                    edge_index=cast(  # [2, E]
                        torch.LongTensor, torch.as_tensor(edge_index).clone()
                    ),
                    dts=dts.clone(),  # [1, 1, 0]
                    node_attr=node_attr.clone(),  # [N, 1]
                    edge_attr=torch.as_tensor(edge_attr)
                    .unsqueeze(-1)
                    .clone(),  # [E, 1]
                    glob_attr=glob_attr,  # [1, 2]
                    is_missing=cast(torch.BoolTensor, is_missing.clone()),  # [N, ]
                    y=y.unsqueeze(0),  # [1, N, W_out]
                )
            )


class TrafficModel(NGSModel):
    """
    NGS model with specialized encoders/decoder for traffic data
    """

    def __init__(
        self,
        num_nodes: int,
        state_emb_dim: int,
        node_emb_dim: int,
        edge_emb_dim: int,
        glob_emb_dim: int,
        depth: int,
        edge2node_aggr: str,
        node2glob_aggr: str,
        edge2glob_aggr: str,
    ) -> None:
        super().__init__(
            # state_in_dim=5 * IN_WINDOW,  # speed and time/day for past in_window steps
            state_in_dim=IN_WINDOW,  # speed
            state_emb_dim=state_emb_dim,
            state_out_dim=1,  # (normalized) speed
            dt_emb_dim=0,  # dt is not given since every dt=1
            node_in_dim=1,  # node id
            node_emb_dim=node_emb_dim,
            edge_in_dim=1,  # based on road distance
            edge_emb_dim=edge_emb_dim,
            glob_in_dim=2,  # time in day (tid) and day in week (diw)
            glob_emb_dim=2 * glob_emb_dim,  # Embedding for both tid and diw
            depth=depth,
            edge2node_aggr=edge2node_aggr,
            node2glob_aggr=node2glob_aggr,
            edge2glob_aggr=edge2glob_aggr,
        )

        ############### Specialized encoders ###############
        # Embedding for each node
        self.node_encoder = nn.Embedding(num_nodes, node_emb_dim)

        # Embedding for global coefficients: time in day (tid) and day in week (diw)
        self.glob_encoder = nn.ModuleDict(
            {
                "tid": nn.Embedding(288, glob_emb_dim),
                "diw": nn.Embedding(7, glob_emb_dim),
            }
        )

        ############### Specialized decoder ###############
        node_emb_dim += state_emb_dim
        self.decoder = nn.ModuleList(
            MLP(node_emb_dim, node_emb_dim, 1, last=True) for _ in range(OUT_WINDOW)
        )

    def cache(
        self: Self,
        node_attr: torch.Tensor,
        edge_attr: torch.Tensor,
        glob_attr: torch.Tensor,
    ) -> None:
        """
        node_attr: [BN, node_in_dim=1] -> [BN, node_emb_dim]
        edge_attr: [BE, edge_in_dim=1] -> [BE, edge_emb_dim]
        glob_attr: [B, glob_in_dim=2] -> [B, 2*glob_emb_dim]
        """
        self._cached["node"] = self.node_encoder(node_attr.squeeze(-1))
        self._cached["edge"] = self.edge_encoder(edge_attr)
        #! This is changed from original NGS model
        self._cached["glob"] = torch.cat(  # [B, 2*glob_emb_dim]
            [
                self.glob_encoder["tid"](glob_attr[:, 0]),  # [B, glob_emb_dim]
                self.glob_encoder["diw"](glob_attr[:, 1]),  # [B, glob_emb_dim]
            ],
            dim=-1,
        )

    def forward(
        self: Self,
        state: torch.Tensor,
        dt: torch.Tensor,
        edge_index: torch.LongTensor,
        batch: torch.LongTensor,
    ) -> torch.Tensor:
        # Get embeddings
        state_emb = self.state_encoder(state)  # [BN, state_emb_dim]
        dt_emb = self.dt_encoder(dt)  # [B, 0]
        node_emb = self._cached["node"]  # [BN, node_emb_dim]
        edge_emb = self._cached["edge"]  # [BE, edge_emb_dim]
        glob_emb = self._cached["glob"]  # [B, glob_emb_dim]

        # Concatenate same type
        node_emb = torch.cat(  # [BN, state_emb_dim + node_emb_dim]
            [state_emb, node_emb], dim=1
        )
        glob_emb = torch.cat([dt_emb, glob_emb], dim=1)  # [B, 0 + glob_emb_dim]

        # Graph Network layers
        for gn_layer in self.gn_layers:
            node_emb, edge_emb, glob_emb = gn_layer(
                node_emb, edge_emb, glob_emb, edge_index, batch
            )

        #! This is changed from original NGS model
        # Decoding: [BN, node_emb] -> [BN, W_out]
        return torch.cat([decoder(node_emb) for decoder in self.decoder], dim=-1)


def get_args(options: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    # Dataset
    parser.add_argument("--dataset", default="pems-bay")

    # Model
    parser.add_argument("--depth", type=int, default=2, help="Number of GN layers")
    parser.add_argument(
        "--emb_dim",
        type=int,
        default=128,
        help="Base embedding dim, will be multiplied by number of input features",
    )

    # Learning rate scheduler
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--lr_max", type=float, default=0.0002)
    parser.add_argument("--period", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--lr_max_mult", type=float, default=0.5)
    parser.add_argument("--period_mult", type=float, default=1.0)

    # Training
    parser.add_argument("--epochs", type=int, default=275)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--batch_size", type=int, default=16)

    return parser.parse_args(options)


def train(
    model: TrafficModel,
    data_loader: gLoader.DataLoader,
    optimizer: optim.Optimizer,
    ema: EMA,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    model.train()
    mse = torch.tensor(0.0, device=device)
    mae = torch.tensor(0.0, device=device)

    for batch_data in data_loader:
        batch_data = batch_data.to(device)

        model.cache(batch_data.node_attr, batch_data.edge_attr, batch_data.glob_attr)
        delta_state = model(  # [BN, W_out]
            state=batch_data.x,  # [BN, 5*W_IN]
            dt=batch_data.dts[0],  # [B, 0]
            edge_index=batch_data.edge_index,  # [2, BE]
            batch=batch_data.batch,  # [BN, ]
        )
        model.empty_cache()

        last_speed = batch_data.x[:, IN_WINDOW - 1]  # [BN, ]
        pred_y = last_speed.unsqueeze(-1) + delta_state  # [BN, W_out]
        true_y = batch_data.y[0]  # [BN, W_out]

        # Loss
        loss = F.mse_loss(pred_y, true_y)
        with torch.no_grad():
            mse += loss
            mae += F.l1_loss(pred_y, true_y)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        ema.step()

    return mse / len(data_loader), mae / len(data_loader)


@torch.no_grad()
def validate(
    model: TrafficModel, data_loader: gLoader.DataLoader, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    mse = torch.tensor(0.0, device=device)
    mae = torch.tensor(0.0, device=device)

    for batch_data in data_loader:
        batch_data = batch_data.to(device)

        model.cache(batch_data.node_attr, batch_data.edge_attr, batch_data.glob_attr)
        delta_state = model(
            state=batch_data.x,
            dt=batch_data.dts[0],
            edge_index=batch_data.edge_index,
            batch=batch_data.batch,
        )
        model.empty_cache()

        last_speed = batch_data.x[:, IN_WINDOW - 1]  # [BN, ]
        pred_y = last_speed.unsqueeze(-1) + delta_state  # [BN, W_out]
        true_y = batch_data.y[0]  # [BN, W_out]

        # Loss
        mse += F.mse_loss(pred_y, true_y)
        mae += F.l1_loss(pred_y, true_y)

    return mse / len(data_loader), mae / len(data_loader)


def main() -> None:
    args = get_args()
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    # device = torch.device("cpu")
    exp_id = "".join(np.random.choice(list(string.ascii_lowercase + string.digits), 8))

    result_dir = RESULT_DIR / exp_id
    result_dir.mkdir(parents=True)

    # Hyperparameter
    with open(result_dir / "hyperparameter.yaml", "w") as f:
        yaml.safe_dump(vars(args), f)

    # Load data
    df = cast(pd.DataFrame, pd.read_hdf(DATA_DIR / "PEMS-BAY/pems-bay.h5"))
    *_, adj = pd.read_pickle(DATA_DIR / "PEMS-BAY/adj_mx_bay.pkl")
    preprocessed = preprocess(df, adj, IN_WINDOW, OUT_WINDOW, TRAIN_RATIO, VAL_RATIO)
    del preprocessed["scaler"]
    num_nodes = preprocessed["trajectory"].shape[1]

    # Dataset for train, validation
    indices_train = preprocessed.pop("indices_train")
    indices_val = preprocessed.pop("indices_val")
    del preprocessed["indices_test"]
    train_dataset = TrafficDataset(**preprocessed, indices=indices_train)
    val_dataset = TrafficDataset(**preprocessed, indices=indices_val)
    train_loader = get_loader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = get_loader(val_dataset, batch_size=args.batch_size, shuffle=False)

    # Model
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

    # Training history
    train_mses: list[torch.Tensor] = []
    train_maes: list[torch.Tensor] = []
    val_mses: list[torch.Tensor] = []
    val_maes: list[torch.Tensor] = []
    best_val_mae = np.inf
    best_state_dict = copy.deepcopy(ema.state_dict())

    # Ready to train
    print(f"Start running experiment {exp_id}", flush=True)
    print(
        f"Number of trainable parameters : {count_trainable_param(model)}", flush=True
    )

    # ---------------------------------- Start training --------------------------------
    for epoch in range(args.epochs):
        # Train and validate
        train_mse, train_mae = train(model, train_loader, optimizer, ema, device)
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

        if epoch % 10 == 0:
            print(
                f"Epoch {epoch}/{args.epochs}, {train_mae=:.4e}, {val_mae=:.4e}",
                flush=True,
            )

    # ---------------------------------- Finish training --------------------------------
    # Save best model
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


if __name__ == "__main__":
    main()
