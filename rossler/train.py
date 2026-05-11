import argparse
import copy
import string
import sys
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torch_geometric.loader as gLoader
import yaml
from torch import optim

sys.path.append(str(Path(__file__).parents[1]))
from NGS.data import NGSDataset, add_missing, add_noise, get_loader, preprocess
from NGS.ema import EMA
from NGS.model import NGSModel, count_trainable_param
from NGS.scheduler import CosineScheduler
from path import DATA_DIR, RESULT_DIR


def get_args(options: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    # Dataset
    parser.add_argument("--dataset", default="rossler")
    parser.add_argument(
        "--seed", type=int, default=42, help="Seed for train data corruption"
    )
    parser.add_argument(
        "--missing",
        type=float,
        default=0.1,
        help="Missing fraction for train data corruption",
    )
    parser.add_argument(
        "--noise",
        type=float,
        default=0.001,
        help="Standard deviation of Gaussian noise for train data corruption",
    )

    # Model
    parser.add_argument("--depth", type=int, default=2, help="Number of GN layers")
    parser.add_argument(
        "--emb_dim",
        type=int,
        default=32,
        help="Base embedding dim, will be multiplied by number of input features",
    )

    # Learning rate scheduler
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-5,
        help="Base learning rate, will be used as minimum learning rate for CosineScheduler",
    )
    parser.add_argument(
        "--lr_max", type=float, default=1e-3, help="See CosineScheduler for description"
    )
    parser.add_argument(
        "--period", type=int, default=200, help="See CosineScheduler for description"
    )
    parser.add_argument(
        "--warmup", type=int, default=20, help="See CosineScheduler for description"
    )
    parser.add_argument(
        "--lr_max_mult",
        type=float,
        default=0.5,
        help="See CosineScheduler for description",
    )
    parser.add_argument(
        "--period_mult",
        type=float,
        default=1.0,
        help="See CosineScheduler for description",
    )
    # Training
    parser.add_argument("--epochs", type=int, default=1540)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--batch_size", type=int, default=16)

    return parser.parse_args(options)


def train(
    model: NGSModel,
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
        delta_state = model(  # [BN, 3]
            state=batch_data.x,  # [BN, 3]
            dt=batch_data.dts[0],  # [B, 1]
            edge_index=batch_data.edge_index,  # [2, BE]
            batch=batch_data.batch,  # [BN, ]
        )
        model.empty_cache()

        pred_y = batch_data.x + delta_state  # [BN, 3]
        true_y = batch_data.y[0]  # [BN, 3]

        # Do not use non-trainable data, affected by missing values
        pred_y = pred_y[~batch_data.is_missing]
        true_y = true_y[~batch_data.is_missing]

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
    model: NGSModel, data_loader: gLoader.DataLoader, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    mse = torch.tensor(0.0, device=device)
    mae = torch.tensor(0.0, device=device)

    for batch_data in data_loader:
        batch_data = batch_data.to(device)

        pred_states: list[torch.Tensor] = []
        model.cache(batch_data.node_attr, batch_data.edge_attr, batch_data.glob_attr)
        state = batch_data.x  # [BN, 3]
        for dt in batch_data.dts:
            delta_state = model(
                state=state,
                dt=dt,
                edge_index=batch_data.edge_index,
                batch=batch_data.batch,
            )
            state = state + delta_state
            pred_states.append(state.clone())
        model.empty_cache()

        pred_y = torch.stack(pred_states)  # [S, BN, 3]
        true_y = batch_data.y  # [S, BN, 3]

        mse += F.mse_loss(pred_y, true_y)
        mae += F.l1_loss(pred_y, true_y)

    return mse / len(data_loader), mae / len(data_loader)


def main() -> None:
    # Experiment setting
    args = get_args()
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    exp_id = "".join(  # will be used at result directory
        np.random.choice(list(string.ascii_lowercase + string.digits), 8)
    )

    result_dir = RESULT_DIR / exp_id
    result_dir.mkdir(parents=True)

    # Hyperparameter
    with open(result_dir / "hyperparameter.yaml", "w") as f:
        yaml.safe_dump(vars(args), f)

    # Load data
    df = cast(pd.DataFrame, pd.read_pickle(DATA_DIR / f"{args.dataset}_train.pkl"))
    train_data, val_data = preprocess(df, val_ratio=0.2)

    # Corrupt train data
    rng = np.random.default_rng(args.seed)
    seed_missing, seed_noise = rng.integers(42, size=(2,))
    train_data = add_missing(train_data, args.missing, seed_missing, args.depth)
    train_data = add_noise(train_data, args.noise, seed_noise)

    # Dataset for train, validation
    train_dataset = NGSDataset(**train_data, window=1)  # Single step prediction
    val_dataset = NGSDataset(**val_data, window=-1)  # Rollout prediction
    train_loader = get_loader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = get_loader(val_dataset, batch_size=args.batch_size, shuffle=False)

    # Model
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
