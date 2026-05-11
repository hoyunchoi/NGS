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
import pandas.tseries.frequencies as pd_freq
import torch
import torch.nn.functional as F
import torch_geometric.loader as gLoader
import yaml
from sklearn.metrics.pairwise import haversine_distances
from sklearn.preprocessing import MinMaxScaler
from torch import nn, optim

sys.path.append(str(Path(__file__).parents[1]))
from NGS.data import NGSData, NGSDataset, get_loader
from NGS.ema import EMA
from NGS.model import MLP, NGSModel, count_trainable_param
from NGS.scheduler import CosineScheduler
from path import DATA_DIR, RESULT_DIR

arr32 = npt.NDArray[np.float32]
arr64 = npt.NDArray[np.float64]

IN_WINDOW = 12
OUT_WINDOWS = [1, 15, 22]


def geographical_distance(x: pd.DataFrame, to_rad: bool = True) -> pd.DataFrame:
    """Compute the as-the-crow-flies distance between every pair of samples in
    :obj:`x`. The first dimension of each point is assumed to be the latitude,
    the second is the longitude. The inputs is assumed to be in degrees. If it
    is not the case, :obj:`to_rad` must be set to :obj:`False`. The dimension of
    the data must be 2.

    Args:
        x (pd.DataFrame or np.ndarray): Array-like structure of shape :math:`(N,
            2)`.
        to_rad (bool): Whether to convert inputs to radians (provided that they
            are in degrees). (default :obj:`True`)

    Returns:
        The distance between the points in kilometers. The type is the same as
        :obj:`x`.
    """
    _AVG_EARTH_RADIUS_KM = 6371.0088

    # Extract values of X if it is a DataFrame
    # Assume it is 2-dim array_like of lat-lon pairs
    latlon_pairs = x.values

    # If the input values are in degrees, convert them in radians
    if to_rad:
        latlon_pairs = np.vectorize(np.radians)(latlon_pairs)

    distances = haversine_distances(latlon_pairs) * _AVG_EARTH_RADIUS_KM

    # Cast response
    return pd.DataFrame(distances, x.index, x.index)


def gaussian_kernel(x: arr32, theta: np.float32 | float | None = None) -> arr32:
    if theta is None:
        theta = np.std(x)
    weights = np.exp(-np.square(x / theta))
    return weights


def preprocess(
    generation: pd.DataFrame, metadata: pd.DataFrame, threshold: float
) -> dict[str, Any]:
    """
    Return:
    Dictionary containing the following keys
        - scaler: MinMaxScaler, scaler for normalization
        - train_generations: [S, N], normalized generation values
        - val_generations: [S, N], normalized generation values
        - test_generations: [S, N], normalized generation values
        - train_time_in_day: [S, ], time in day in a unit of 30 minutes
        - val_time_in_day: [S, ], time in day in a unit of 30 minutes
        - test_time_in_day: [S, ], time in day in a unit of 30 minutes
        - edge_index: [2, E], edge index
        - edge_attr: [E, ], edge attribute
    """
    # Aggregate time dynamics
    freq = pd_freq.to_offset("30min")  # 30 minutes
    generation_30min = generation.resample(freq).mean()

    # train, val, test split
    train_generations = generation_30min.loc["2006-01-01":"2006-04-30"]
    val_generations = generation_30min.loc["2006-05-01":"2006-05-31"]
    test_generations = generation_30min.loc["2006-06-01":"2006-06-30"]

    train_num_steps, num_nodes = train_generations.shape
    train_num_samples = train_num_steps - IN_WINDOW - OUT_WINDOWS[-1] + 1

    # Time in day in a unit of 30 minutes
    train_time_in_day = np.divide(
        train_generations.index.values
        - train_generations.index.values.astype("datetime64[D]"),
        np.timedelta64(30, "m"),
    ).astype(np.int64)

    val_time_in_day = np.divide(
        val_generations.index.values
        - val_generations.index.values.astype("datetime64[D]"),
        np.timedelta64(30, "m"),
    ).astype(np.int64)

    test_time_in_day = np.divide(
        test_generations.index.values
        - test_generations.index.values.astype("datetime64[D]"),
        np.timedelta64(30, "m"),
    ).astype(np.int64)

    # Extract only generation values
    train_generations = train_generations.values
    val_generations = val_generations.values
    test_generations = test_generations.values

    # MinMax scaling
    scaler = MinMaxScaler()
    scaler.fit(train_generations[: train_num_samples + IN_WINDOW - 1].reshape(-1, 1))
    train_generations = (
        scaler.transform(train_generations.reshape(-1, 1))
        .reshape(train_generations.shape)
        .astype(np.float32)
    )
    val_generations = (
        scaler.transform(val_generations.reshape(-1, 1))
        .reshape(val_generations.shape)
        .astype(np.float32)
    )
    test_generations = (
        scaler.transform(test_generations.reshape(-1, 1))
        .reshape(test_generations.shape)
        .astype(np.float32)
    )

    # Get weighted adjacency matrix from geographical distance
    loc_coord = metadata.loc[:, ["lat", "lon"]]
    dist = geographical_distance(loc_coord).values.astype(np.float32)
    adj = gaussian_kernel(dist, theta=150).astype(np.float32)

    # adjacency matrix to edge index and attribute
    edge_index, edge_attr = [], []
    for i, j in itertools.product(range(num_nodes), range(num_nodes)):
        # Remove self-loops
        if i == j:
            continue

        if adj[i, j] > threshold:
            edge_index.append([i, j])
            edge_attr.append(1.0 - adj[i, j])

    return {
        "scaler": scaler,
        "train_generations": train_generations,
        "val_generations": val_generations,
        "test_generations": test_generations,
        "train_time_in_day": train_time_in_day,
        "val_time_in_day": val_time_in_day,
        "test_time_in_day": test_time_in_day,
        "edge_index": np.array(edge_index, dtype=np.int64).T,  # [2, E]
        "edge_attr": np.array(edge_attr, dtype=np.float32),  # [E, ]
    }


class PVUSDataset(NGSDataset):
    def __init__(
        self,
        trajectory: arr32,
        time_in_day: npt.NDArray[np.int64],
        edge_index: npt.NDArray[np.int64],
        edge_attrs: arr32,
    ) -> None:
        """
        trajectory: [num_steps, num_nodes]
        time_in_day: [num_steps, ]
        edge_index: [2, E]
        edge_attr: [E, ]
        """
        num_steps, num_nodes = trajectory.shape
        edge_attr = torch.as_tensor(edge_attrs).unsqueeze(-1)  # [E, 1]
        node_attr = torch.arange(num_nodes).unsqueeze(-1)  # [N, 1]
        is_missing = cast(
            torch.BoolTensor, torch.zeros(num_nodes, dtype=torch.bool)
        )  # [N, ]
        dts = torch.empty(1, 1, 0)  # [1, 1, 0]

        num_samples = num_steps - IN_WINDOW - OUT_WINDOWS[-1] + 1

        self.data: list[NGSData] = []
        for idx in range(num_samples):
            input_start_idx = idx
            input_end_idx = idx + IN_WINDOW
            output_indices = [
                idx + IN_WINDOW + out_window - 1 for out_window in OUT_WINDOWS
            ]

            x = torch.tensor(trajectory[input_start_idx:input_end_idx]).T  # [N, W_in]
            y = torch.tensor(trajectory[output_indices]).T  # [N, W_out]

            tid = int(time_in_day[input_end_idx])  # int64, scalar
            glob_attr = torch.tensor([tid], dtype=torch.int64).unsqueeze(0)  # [1, 1]

            self.data.append(
                NGSData(
                    x=x,  # [N, W_in]
                    edge_index=cast(  # [2, E]
                        torch.LongTensor, torch.as_tensor(edge_index)
                    ),
                    dts=dts,  # [1, 1, 0]
                    node_attr=node_attr,  # [N, 1]
                    edge_attr=edge_attr,  # [E, 1]
                    glob_attr=glob_attr,  # [1, 1]
                    is_missing=is_missing,  # [N, ]
                    y=y.unsqueeze(0),  # [1, N, W_out]
                )
            )


class PVUSModel(NGSModel):
    """
    NGS model with specialized encoders/decoder for PVUS data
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
            state_in_dim=IN_WINDOW,  # generation
            state_emb_dim=state_emb_dim,
            state_out_dim=1,  # (normalized) generation
            dt_emb_dim=0,  # dt is not given since every dt=1
            node_in_dim=1,  # node id
            node_emb_dim=node_emb_dim,
            edge_in_dim=1,  # based on geographical distance
            edge_emb_dim=edge_emb_dim,
            glob_in_dim=1,  # time in day (tid)
            glob_emb_dim=glob_emb_dim,  # Embedding for tid
            depth=depth,
            edge2node_aggr=edge2node_aggr,
            node2glob_aggr=node2glob_aggr,
            edge2glob_aggr=edge2glob_aggr,
        )

        ############### Specialized encoders ###############
        # Embedding for each node
        self.node_encoder = nn.Embedding(num_nodes, node_emb_dim)

        # Embedding for global coefficients: time in day (tid)
        self.glob_encoder = nn.Embedding(48, glob_emb_dim)

        ############### Specialized decoder ###############
        node_emb_dim += state_emb_dim
        self.decoder = nn.ModuleList(
            MLP(node_emb_dim, node_emb_dim, 1, last=True) for _ in OUT_WINDOWS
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
        super().cache(node_attr.squeeze(), edge_attr, glob_attr)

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
    parser.add_argument("--dataset", default="pv-us")

    # Model
    parser.add_argument("--depth", type=int, default=2, help="Number of GN layers")
    parser.add_argument(
        "--emb_dim",
        type=int,
        default=128,
        help="Base embedding dim, will be multiplied by number of input features",
    )
    parser.add_argument("--threshold", type=float, default=0.5)

    # Learning rate scheduler
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--lr_max", type=float, default=1e-3)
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
    model: PVUSModel,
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
            state=batch_data.x,  # [BN, W_IN]
            dt=batch_data.dts[0],  # [B, 0]
            edge_index=batch_data.edge_index,  # [2, BE]
            batch=batch_data.batch,  # [BN, ]
        )
        model.empty_cache()

        last_generation = batch_data.x[:, IN_WINDOW - 1]  # [BN, ]
        pred_y = last_generation.unsqueeze(-1) + delta_state  # [BN, W_out]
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
    model: PVUSModel, data_loader: gLoader.DataLoader, device: torch.device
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

        last_generation = batch_data.x[:, IN_WINDOW - 1]  # [BN, ]
        pred_y = last_generation.unsqueeze(-1) + delta_state  # [BN, W_out]
        true_y = batch_data.y[0]  # [BN, W_out]

        # Loss
        mse += F.mse_loss(pred_y, true_y)
        mae += F.l1_loss(pred_y, true_y)

    return mse / len(data_loader), mae / len(data_loader)


def main() -> None:
    args = get_args()
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    exp_id = "".join(np.random.choice(list(string.ascii_lowercase + string.digits), 8))

    result_dir = RESULT_DIR / exp_id
    result_dir.mkdir(parents=True)

    # Hyperparameter
    with open(result_dir / "hyperparameter.yaml", "w") as f:
        yaml.safe_dump(vars(args), f)

    # Load data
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

    preprocessed = preprocess(generation, metadata, args.threshold)
    del preprocessed["scaler"]
    del preprocessed["test_generations"]
    del preprocessed["test_time_in_day"]
    num_nodes = preprocessed["train_generations"].shape[1]

    # Dataset for train, validation
    train_dataset = PVUSDataset(
        trajectory=preprocessed["train_generations"],
        time_in_day=preprocessed["train_time_in_day"],
        edge_index=preprocessed["edge_index"],
        edge_attrs=preprocessed["edge_attr"],
    )
    val_dataset = PVUSDataset(
        trajectory=preprocessed["val_generations"],
        time_in_day=preprocessed["val_time_in_day"],
        edge_index=preprocessed["edge_index"],
        edge_attrs=preprocessed["edge_attr"],
    )
    train_loader = get_loader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = get_loader(val_dataset, batch_size=args.batch_size, shuffle=False)

    # Model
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
