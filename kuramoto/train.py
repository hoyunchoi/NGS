import argparse
import copy
import itertools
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
from NGS.data import NGSDataset, get_loader, preprocess
from NGS.ema import EMA
from NGS.model import NGSModel, count_trainable_param
from NGS.scheduler import CosineScheduler
from path import DATA_DIR, RESULT_DIR


def get_args(options: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    # Dataset
    parser.add_argument("--dataset", default="kuramoto")
    parser.add_argument("--threshold", type=float, choices=[3, 4, 6], default=6)

    # Model
    parser.add_argument("--depth", type=int, default=2, help="Number of GN layers")
    parser.add_argument(
        "--emb_dim",
        type=int,
        default=64,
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


def get_edge_index(phase: torch.Tensor, threshold: float) -> torch.LongTensor:
    """
    Create adjacency matrix where sin(phase_i - phase_j) > sin(threshold)

    phase: [N, 1] in the range of [0, 2pi]

    Return
    edge_index: [2, E]
    """
    num_nodes = len(phase)
    phase_diff = (phase - phase.T).abs()  # [N, N], in the range of [0, 2pi]

    # Adjacency matrix depending on phase difference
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

    # Remove self-loops
    is_connected[torch.arange(num_nodes), torch.arange(num_nodes)] = False

    return cast(torch.LongTensor, is_connected.nonzero().T)


def train(
    model: NGSModel,
    data_loader: gLoader.DataLoader,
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

        # Graph structure changes depending on current state (phase)
        state = batch_data.x  # [BN, 1]
        edge_index = torch.cat(  # [2, BE]
            [
                get_edge_index(state[start:end] % (2.0 * torch.pi), threshold)  # [2, E]
                for start, end in itertools.pairwise(batch_data.ptr)
            ],
            dim=1,
        )
        edge_attr = state.new_empty(edge_index.shape[1], 0)  # [BE, 0]

        model.cache(batch_data.node_attr, edge_attr, batch_data.glob_attr)
        delta_state = model(  # [BN, 1]
            state=torch.cat([state.cos(), state.sin()], dim=-1),  # [BN, 2]
            dt=batch_data.dts[0],  # [B, 1]
            edge_index=edge_index,  # [2, BE]
            batch=batch_data.batch,  # [BN, ]
        )
        model.empty_cache()

        pred_y = batch_data.x + delta_state  # [BN, 1]
        true_y = batch_data.y[0]  # [BN, 1]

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
    model: NGSModel,
    data_loader: gLoader.DataLoader,
    threshold: float,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    mse = torch.tensor(0.0, device=device)
    mae = torch.tensor(0.0, device=device)

    for batch_data in data_loader:
        batch_data = batch_data.to(device)

        pred_states: list[torch.Tensor] = []
        model.cache(batch_data.node_attr, batch_data.edge_attr, batch_data.glob_attr)
        state = batch_data.x  # [BN, 1]
        for dt in batch_data.dts:
            edge_index = torch.cat(  # [2, BE]
                [
                    get_edge_index(  # [2, E]
                        state[start:end] % (2.0 * torch.pi), threshold
                    )
                    for start, end in itertools.pairwise(batch_data.ptr)
                ],
                dim=1,
            )
            # Update edge embedding according to current state
            model._cached["edge"] = model.edge_encoder(
                state.new_empty(edge_index.shape[1], 0)
            )  # [BE, 0] -> [BE, edge_emb_dim]

            delta_state = model(
                state=torch.cat([state.cos(), state.sin()], dim=-1),  # [BN, 2]
                dt=dt,  # [B, 1]
                edge_index=edge_index,  # [2, BE]
                batch=batch_data.batch,  # [BN, ]
            )
            state = state + delta_state
            pred_states.append(state.clone())
        model.empty_cache()

        pred_y = torch.stack(pred_states)  # [S, BN, 1]
        true_y = batch_data.y  # [S, BN, 1]

        mse += F.mse_loss(pred_y, true_y)
        mae += F.l1_loss(pred_y, true_y)

    return mse / len(data_loader), mae / len(data_loader)


def main() -> None:
    args = get_args()
    threshold = np.pi / args.threshold
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    exp_id = "".join(np.random.choice(list(string.ascii_lowercase + string.digits), 8))

    result_dir = RESULT_DIR / exp_id
    result_dir.mkdir(parents=True)

    # Hyperparameter
    with open(result_dir / "hyperparameter.yaml", "w") as f:
        yaml.safe_dump(vars(args), f)

    # Load data
    df = cast(pd.DataFrame, pd.read_pickle(DATA_DIR / f"{args.dataset}_train.pkl"))
    train_data, val_data = preprocess(df, val_ratio=0.2)

    # Dataset for train, validation
    train_dataset = NGSDataset(**train_data, window=1)  # Single step prediction
    val_dataset = NGSDataset(**val_data, window=-1)  # Rollout prediction
    train_loader = get_loader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = get_loader(val_dataset, batch_size=args.batch_size, shuffle=False)

    # Model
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
        train_mse, train_mae = train(
            model, train_loader, threshold, optimizer, ema, device
        )
        scheduler.step()
        with ema():
            val_mse, val_mae = validate(model, val_loader, threshold, device)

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
