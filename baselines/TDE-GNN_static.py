import argparse
import copy
import string
import sys
import time
from typing import cast

import numpy as np
import numpy.typing as npt
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torch_geometric.data as gData
import yaml
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import Dataset
from torch_geometric.loader import DataLoader
from torch_geometric.nn.inits import glorot, zeros
from torch_geometric.utils import add_self_loops, get_laplacian, remove_self_loops

sys.path.append("..")
from NGS.data import add_noise, get_loader, preprocess
from NGS.ema import EMA
from NGS.evaluate import get_nrmse
from NGS.model import count_trainable_param
from NGS.scheduler import CosineScheduler
from path import DATA_DIR, RESULT_DIR, WORKING_DIR

arr32 = npt.NDArray[np.float32]
NOISE = 1e-3
MISSING = 0.0
INPUT_DIM = {"heat": 1, "rossler": 6}
OUTPUT_DIM = {"heat": 1, "rossler": 3}
TIME_HORIZON_IDX = {"heat": 21, "rossler": 41}  # When T_ext starts
MAX_TIMES = {"heat": 2.0, "rossler": 50.0}


######################################################################################
# Imported from official repository of TDE-GNN: https://github.com/MosheEliasof/TDE-GNN
######################################################################################


class tdegnn_temporal(nn.Module):
    def __init__(
        self,
        nlayers,
        nhid,
        nin,
        nout,
        dropout=0.5,
        dropoutOC=0.5,
        h=0.1,
        timeEmbeddingFreqs=10,
        sharedWeights=False,
        multiplicativeReaction=True,
        addU0=True,
        explicit=False,
        metrpems=True,
        mha_dropout=0,
        useMHA=True,
        order=None,
        baseline=False,
    ):
        super(tdegnn_temporal, self).__init__()
        self.baseline = baseline
        self.order = order if order is not None else min(nlayers, nin)
        self.useMHA = useMHA
        self.mha_dropout = mha_dropout
        self.metrpems = metrpems
        self.dropoutOC = dropoutOC
        self.explicit = explicit
        self.multiplicativeReaction = multiplicativeReaction
        self.addU0 = addU0
        self.sharedWeights = sharedWeights
        self.timeEmbeddingFreqs = timeEmbeddingFreqs
        self.dropout = dropout
        self.h = h
        self.nin = nin
        self.nhid = nhid
        self.nout = nout
        self.nlayers = nlayers
        # Open parameters:
        self.KopenHist = torch.nn.Linear(nin, nhid)
        self.KopenState = torch.nn.Linear(1, nhid)
        self.KopenHistBN = torch.nn.BatchNorm1d(nhid)
        self.KopenStateBN = torch.nn.BatchNorm1d(nhid)
        self.HistEmbed_conv1d = torch.nn.Conv1d(
            in_channels=1, out_channels=nhid, kernel_size=1
        )

        # Reaction parameters
        self.KR1 = torch.nn.ModuleList()
        self.KR2 = torch.nn.ModuleList()
        self.reactionBNs = torch.nn.ModuleList()

        if self.addU0:
            self.KRU0_1 = torch.nn.ModuleList()

        for i in range(self.nlayers):
            self.reactionBNs.append(torch.nn.BatchNorm1d(nhid))
            self.KR1.append(torch.nn.Linear(nhid, 1 * nhid))
            self.KR2.append(torch.nn.Linear(1 * nhid, nhid))
            if self.addU0:
                self.KRU0_1.append(torch.nn.Linear(nhid, nhid))

        # Diffusion coefficients:
        self.Kappa = torch.nn.ParameterList()

        for i in range(self.nlayers):
            self.Kappa.append(torch.nn.Parameter(1e-3 * torch.randn(nhid)))

        # Hist embedding:
        self.HistEmbeds = torch.nn.ModuleList()
        self.HistBNs = torch.nn.ModuleList()
        for i in range(self.nlayers):
            self.HistEmbeds.append(torch.nn.Linear(3 * nhid, nhid))
            self.HistBNs.append(torch.nn.BatchNorm1d(nhid))
        # Time Embedding layers:
        self.initTimeEmbed = torch.nn.Conv1d(
            in_channels=2 * self.timeEmbeddingFreqs,
            out_channels=1,
            kernel_size=1,
            padding=0,
        )
        self.rescales = torch.nn.ModuleList()
        self.rescalesBNs = torch.nn.ModuleList()

        for i in range(self.nlayers):
            self.rescales.append(torch.nn.Linear((self.nin) + self.nhid, self.nhid))
            self.rescalesBNs.append(torch.nn.BatchNorm1d(nhid))
        # Closing parameters:
        self.Kclose = torch.nn.Linear(nhid, nout)

        self.edge_scale = torch.nn.Linear(1, self.nhid)

        # Create optimization groups:
        # Create reaction groups:
        self.reactionParams = torch.nn.ModuleList()
        self.reactionParams.append(self.reactionBNs)
        self.reactionParams.append(self.KR1)
        self.reactionParams.append(self.KR2)
        if self.addU0:
            self.reactionParams.append(self.KRU0_1)

        # Create diffusion groups:
        self.diffusionParams = torch.nn.ModuleList()
        self.diffusionParams.append(self.Kappa)

        # Create open close group:
        self.projParams = torch.nn.ModuleList()
        self.projParams.append(self.Kclose)
        self.projParams.append(self.rescales)
        self.projParams.append(self.rescalesBNs)
        self.projParams.append(self.edge_scale)
        self.projParams.append(self.KopenState)
        self.projParams.append(self.KopenHist)
        self.projParams.append(self.KopenStateBN)
        self.projParams.append(self.KopenHistBN)
        self.projParams.append(self.initTimeEmbed)
        self.projParams.append(self.HistEmbed_conv1d)

        self.mha = torch.nn.MultiheadAttention(
            embed_dim=nhid, num_heads=1, dropout=self.mha_dropout
        )
        self.mha_factor = torch.nn.Parameter(torch.Tensor([10]))

        self.C = torch.nn.ParameterList()
        for jj in range(nlayers):
            tmp = torch.zeros(jj + 1)
            tmp[-1] = 1
            self.C.append(torch.nn.Parameter(tmp))

    def reset_parameters(self):
        for i in range(self.nlayers):
            self.KR1[i].weight = torch.nn.Parameter(
                torch.eye(n=self.KR1[i].weight.shape[0], m=self.KR1[i].weight.shape[1])
                + 1e-2 * torch.randn(self.KR1[i].weight.shape)
            )
            self.KR2[i].weight = torch.nn.Parameter(
                torch.eye(self.KR2[i].weight.shape[0], self.KR2[i].weight.shape[1])
                + +1e-2 * torch.randn(self.KR2[i].weight.shape)
            )
            self.KR1[i].bias = torch.nn.Parameter(torch.zeros_like(self.KR1[i].bias))
            self.KR2[i].bias = torch.nn.Parameter(torch.zeros_like(self.KR2[i].bias))

            if self.addU0:
                self.KRU0_1[i].weight = torch.nn.Parameter(
                    torch.eye(
                        self.KRU0_1[i].weight.shape[0], self.KRU0_1[i].weight.shape[1]
                    )
                    + 1e-2 * torch.randn(self.KRU0_1[i].weight.shape)
                )
                self.KRU0_1[i].bias = torch.nn.Parameter(
                    torch.zeros_like(self.KRU0_1[i].bias)
                )

        glorot(self.KopenHist.weight)
        glorot(self.KopenState.weight)

        glorot(self.Kclose.weight)

        zeros(self.KopenHist.bias)
        zeros(self.KopenState.bias)

        zeros(self.Kclose.bias)

    def reaction(self, Tstate, Thist, T0, layer):
        dT = self.KR1[layer](Thist)
        if self.addU0:
            dT += self.KRU0_1[layer](T0)
        if self.multiplicativeReaction:
            dT2 = self.KR2[layer](Thist)
            dT = dT + (Tstate * F.hardtanh(dT2))

        Tstate = F.relu(self.reactionBNs[layer](Tstate + self.h * dT))

        return Tstate

    def diffusion(
        self, Tstate, Thist, edge_index, layer, explicit=False, edge_attr=None
    ):
        cgiter = 5
        Kd = self.Kappa[layer]  # (Tstate)
        Kd = F.hardtanh(Kd, max_val=1, min_val=0)
        if explicit:
            lap_edge_index, lap_edge_weight = get_laplacian(
                edge_index,
                normalization="sym",
                num_nodes=Tstate.shape[0],
                edge_weight=edge_attr,
            )
            lap_op = torch.sparse_coo_tensor(
                indices=lap_edge_index,
                values=lap_edge_weight,
                size=(Tstate.shape[0], Tstate.shape[0]),
            )

            LapY = torch.sparse.mm(lap_op, Tstate)
            return Tstate - self.h * LapY * Kd

        def matvec(Y, edge_index, h=self.h):
            lap_edge_index, lap_edge_weight = get_laplacian(
                edge_index,
                normalization="sym",
                num_nodes=Y.shape[0],
                edge_weight=edge_attr,
            )
            lap_op = torch.sparse_coo_tensor(
                indices=lap_edge_index,
                values=lap_edge_weight,
                size=(Y.shape[0], Y.shape[0]),
            )

            LapY = torch.sparse.mm(lap_op, Y)
            # Diffusion coeff
            LapY = Kd * LapY
            out = Y + h * (LapY)
            return out

        X = Tstate.clone()
        R = Tstate.clone() - matvec(X, edge_index)
        P = R.clone()
        normRold = (R * R).mean()
        for i in range(cgiter):
            LP = matvec(P, edge_index)
            alpha = (R * R).mean() / (torch.mean(P * LP) + 1e-6)
            X = X + alpha * P
            R = R - alpha * LP
            normR = (R * R).mean()
            if normR < 1e-5:
                break
            beta = normR / (normRold + 1e-6)
            normRold = normR.clone()
            P = R + beta * P

        return X

    def forward(self, T, time_feature, edge_index, regression=False, edge_attr=None):
        if not self.metrpems:
            T = F.dropout(T, p=self.dropout, training=self.training)
        else:
            edge_index, _ = remove_self_loops(edge_index)
            edge_index, _ = add_self_loops(edge_index, num_nodes=T.shape[0])

        Thist = T.clone()
        Thist = F.relu(self.KopenHistBN(self.KopenHist(Thist)))  # n x 5
        Thist_embed = T.clone().unsqueeze(1)
        Thist_embed = F.relu(self.KopenStateBN(self.HistEmbed_conv1d(Thist_embed)))
        Thist_embed = Thist_embed.permute(2, 0, 1)
        acts = Thist_embed.clone()[: self.order, :, :]
        Tstate = Thist_embed[-1, :, :]
        T0Hist = Thist.clone()

        timeEmbedding0 = F.silu(self.initTimeEmbed(time_feature).squeeze())
        if timeEmbedding0.dim() == 1:
            timeEmbedding0 = timeEmbedding0.unsqueeze(-1)
        TimeEmbedding = timeEmbedding0.clone()
        if edge_attr is not None:
            edge_attr = (F.relu(self.edge_scale(edge_attr.unsqueeze(-1)))).mean(dim=-1)

        for jj in range(self.nlayers):
            if self.sharedWeights:
                layerIndex = 0
            else:
                layerIndex = jj
            Tstate = F.dropout(Tstate, p=self.dropout, training=self.training)

            Tstate = F.relu(
                self.rescalesBNs[layerIndex](
                    self.rescales[layerIndex](
                        torch.cat([TimeEmbedding, Tstate], dim=-1)
                    )
                )
            )
            Thist = F.relu(
                self.HistBNs[layerIndex](
                    self.HistEmbeds[layerIndex](
                        torch.cat([T0Hist, Thist, Tstate], dim=-1)
                    )
                )
            )

            if self.useMHA:
                mha_out, mha_out_weights = self.mha(acts, acts, acts)
                C = torch.log(mha_out_weights * F.relu(self.mha_factor) + 0.0001)
                C = C.mean(dim=0)
                C = 0.5 * (C + C.t())
                C = C[-1, :]
                C = C / C.sum()
                C = C.unsqueeze(-1).unsqueeze(-1)
            else:
                C = self.C[self.order - 1]
                C = C / C.sum()
                C = C.unsqueeze(-1).unsqueeze(-1)

            if self.baseline:
                Tstate1 = Tstate
            else:
                Tstate1 = (C * acts).sum(dim=0)
                Tstate1 = Tstate1.squeeze()

            # Spatial Part:
            dState = self.reaction(Tstate1, Thist, T0Hist, layerIndex) - Tstate1
            Tstate = Tstate1 + dState
            Tstate = self.diffusion(
                Tstate,
                Tstate,
                edge_index,
                layerIndex,
                explicit=self.explicit,
                edge_attr=edge_attr,
            )
            acts = torch.cat([acts[1:, :, :], Tstate.unsqueeze(0)], dim=0)

        Tstate = F.dropout(Tstate, p=self.dropoutOC, training=self.training)
        Tstate = self.Kclose(Tstate)

        if regression:
            return Tstate
        return F.log_softmax(Tstate, dim=-1)


######################################################################################


def create_time_embedding(
    time_point: float, num_freqs: int, lag: int, max_time: float
) -> torch.Tensor:
    """
    Creates temporal features by encoding time using sinusoidal functions.

    Args:
        time_point: Current time point (can be between 0 and max_time)
        num_freqs : Number of frequency components to use for embedding
        lag : Number of lagged time steps to consider
        max_time : Maximum time

    Return:
        time_embedding: [2*num_freqs, lag] containing sin and cos embeddings for each frequency and lag
    """
    # Create frequency components [1,2,...,num_freqs]
    freqs = np.arange(1, num_freqs + 1) / max_time

    # lagged timesteps
    # freqs * [t, t + t_max / lag, ..., t + (lag - 1) * t_max / lag]
    time_embedding = np.linspace(
        time_point, time_point + max_time / lag, lag, endpoint=False
    )

    # shape: [lag, num_freqs]
    scaled_time_points = time_embedding[:, None] * freqs[None, :]

    # Create sinusoidal encoding: [lag, num_freqs]
    cos_time = np.cos(2 * np.pi * scaled_time_points)
    sin_time = np.sin(2 * np.pi * scaled_time_points)

    # Concatenate sin and cos features: [lag, 2*num_freqs]
    time_embedding = np.concatenate([cos_time, sin_time], axis=-1)

    # [2*num_freqs, lag]
    return torch.as_tensor(time_embedding, dtype=torch.float32).T


class TDE_GNN_Data(gData.Data):
    x: torch.Tensor
    edge_index: torch.LongTensor
    time_embedding: torch.Tensor
    node_attr: torch.Tensor
    edge_attr: torch.Tensor
    glob_attr: torch.Tensor
    y: torch.Tensor

    def __init__(
        self,
        x: torch.Tensor,
        edge_index: torch.LongTensor,
        time_embedding: torch.Tensor,
        node_attr: torch.Tensor,
        edge_attr: torch.Tensor,
        glob_attr: torch.Tensor,
        y: torch.Tensor,
    ) -> None:
        """
        pyg Data instance for training of the NGS

        Args
        x: [N, state_dim], input state
        edge_index: [2, E], edge index
        time_embedding: [W, N, 2*num_freqs, lag], time embedding
        node_attr: [N, node_dim], node coefficients
        edge_attr: [E, edge_dim], edge coefficients
        glob_attr: [1, glob_dim], global coefficients
        y: [W, N, state_dim], next state(s)
        """

        super().__init__(
            x=x,
            edge_index=edge_index,
            time_embedding=time_embedding,
            node_attr=node_attr,
            edge_attr=edge_attr,
            glob_attr=glob_attr,
            y=y,
        )

    def __cat_dim__(self, key: str, value, *args, **kwargs):
        if key in ["time_embedding", "y"]:
            return 1
        return super().__cat_dim__(key, value, *args, **kwargs)


class TDE_GNN_Dataset(Dataset):
    def __init__(
        self,
        edge_indices: list[npt.NDArray[np.int64]],
        trajectories: list[arr32],
        dts: list[arr32],
        node_attrs: list[arr32],
        edge_attrs: list[arr32],
        glob_attrs: list[arr32],
        dataset: str,
        time_embedding_freqs: int,
        max_time: float,
        window: int = 1,
    ) -> None:
        super().__init__()
        # Time steps per sample, and window size
        num_steps = len(trajectories[0])
        window = window + num_steps if window < 0 else min(window, num_steps - 1)

        self.data: list[TDE_GNN_Data] = []
        for sample_idx in range(len(trajectories)):
            trajectory = torch.as_tensor(trajectories[sample_idx])  # [S+1, N, 1]
            num_nodes = trajectory.shape[1]
            time_points = np.cumsum(dts[sample_idx], axis=0)  # [S, 1]
            time_embeddings = torch.stack(  # [S, 1, 2*num_freqs, lag]
                [
                    create_time_embedding(  # [2*num_freqs, lag]
                        time_point.item(),
                        num_freqs=time_embedding_freqs,
                        lag=INPUT_DIM[dataset],
                        max_time=max_time,
                    ).unsqueeze(0)
                    for time_point in time_points
                ]
            )

            node_attr = torch.as_tensor(node_attrs[sample_idx])  # [N, node_dim]
            edge_attr = torch.as_tensor(edge_attrs[sample_idx])  # [E, edge_dim]
            glob_attr = torch.as_tensor(glob_attrs[sample_idx])  # [1, glob_dim]
            edge_index = cast(  # [2, E]
                torch.LongTensor, torch.as_tensor(edge_indices[sample_idx])
            )

            for step in range(num_steps - window):
                self.data.append(
                    TDE_GNN_Data(
                        x=trajectory[step],  # [N, 1]
                        edge_index=edge_index,  # [2, E]
                        time_embedding=time_embeddings[  # [W, N, 2*num_freqs, lag]
                            step : step + window
                        ].repeat(1, num_nodes, 1, 1),
                        node_attr=node_attr,  # [N, node_dim]
                        edge_attr=edge_attr,  # [E, edge_dim]
                        glob_attr=glob_attr,  # [1, glob_dim]
                        y=trajectory[step + 1 : step + window + 1],  # [W, N, 1]
                    )
                )

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> TDE_GNN_Data:
        return self.data[idx]

    def to(self, device: torch.device) -> None:
        self.data = [data.to(str(device)) for data in self.data]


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
    parser.add_argument("--num_layers", type=int, default=4)
    parser.add_argument("--hidden_dim", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--step_size", type=float, default=0.1)
    parser.add_argument("--time_embedding_freqs", type=int, default=10)
    parser.add_argument("--shared_weights", type=int, default=0, choices=[0, 1])
    parser.add_argument(
        "--multiplicative_reaction", type=int, default=1, choices=[0, 1]
    )
    parser.add_argument("--add_u0", type=int, default=1, choices=[0, 1])
    parser.add_argument("--explicit", type=int, default=1, choices=[0, 1])
    parser.add_argument("--mha_dropout", type=float, default=0.1)
    parser.add_argument("--use_mha", type=int, default=1, choices=[0, 1])

    # Learning rate scheduler
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--lr_max", type=float, default=1e-3)
    parser.add_argument("--period", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--lr_max_mult", type=float, default=0.5)
    parser.add_argument("--period_mult", type=float, default=1.0)

    # Training
    parser.add_argument("--epochs", type=int, default=220)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--batch_size", type=int, default=128)

    return parser.parse_args(options)


def train(
    model: tdegnn_temporal,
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

        pred_y = model(  # [BN, 1]
            T=torch.cat([batch_data.x, batch_data.glob_attr[batch_data.batch]], dim=1),
            time_feature=batch_data.time_embedding[0],  # [BN, 2*num_freqs, lag]
            edge_index=batch_data.edge_index,
            edge_attr=batch_data.edge_attr.squeeze(-1),
            regression=True,
        )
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


@torch.no_grad()
def validate(
    model: tdegnn_temporal, data_loader: DataLoader, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    mse = torch.tensor(0.0, device=device)
    mae = torch.tensor(0.0, device=device)

    for batch_data in data_loader:
        batch_data = batch_data.to(device)
        pred_ys: list[torch.Tensor] = []  # W * [N, 1]
        pred_y = batch_data.x.clone()
        for time_embedding in batch_data.time_embedding:
            pred_y = model(  # [N, 1]
                T=torch.cat(
                    [pred_y, batch_data.glob_attr[batch_data.batch]],
                    dim=1,
                ),
                time_feature=time_embedding,
                edge_index=batch_data.edge_index,
                edge_attr=batch_data.edge_attr.squeeze(-1),
                regression=True,
            )
            pred_ys.append(pred_y.clone())

        pred_y = torch.stack(pred_ys, dim=0)  # [W, N, 1]
        mse += F.mse_loss(pred_y, batch_data.y)
        mae += F.l1_loss(pred_y, batch_data.y)

    return mse / len(data_loader), mae / len(data_loader)


@torch.no_grad()
def simulate(
    model: tdegnn_temporal,
    data_loader: DataLoader,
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
        pred_ys: list[torch.Tensor] = []  # W * [N, 1]
        pred_y = batch_data.x.clone()
        for time_embedding in batch_data.time_embedding:
            pred_y = model(  # [N, 1]
                T=torch.cat(
                    [pred_y, batch_data.glob_attr[batch_data.batch]],
                    dim=1,
                ),
                time_feature=time_embedding,
                edge_index=batch_data.edge_index,
                edge_attr=batch_data.edge_attr.squeeze(-1),
                regression=True,
            )
            pred_ys.append(pred_y.clone())

        torch.cuda.synchronize()
        end = time.perf_counter()

        trajectories.append(torch.stack(pred_ys, dim=0))
        nfes.append(len(batch_data.time_embedding))
        runtimes.append(end - start)

    return [traj.cpu().numpy() for traj in trajectories], nfes, runtimes


def measure_lyapunov(
    data: dict[str, list[npt.NDArray[np.float32]]],
    model: tdegnn_temporal,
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
    perturbed_dataset = TDE_GNN_Dataset(
        **perturbed_data,
        dataset="rossler",
        time_embedding_freqs=10,
        max_time=MAX_TIMES["rossler"],
        window=-1,
    )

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
    del train_data["is_missings"]
    del val_data["is_missings"]

    train_dataset = TDE_GNN_Dataset(
        **train_data,
        dataset=args.dataset,
        time_embedding_freqs=args.time_embedding_freqs,
        max_time=MAX_TIMES[args.dataset],
        window=1,
    )
    val_dataset = TDE_GNN_Dataset(
        **val_data,
        dataset=args.dataset,
        time_embedding_freqs=args.time_embedding_freqs,
        max_time=MAX_TIMES[args.dataset],
        window=-1,
    )
    train_loader = get_loader(train_dataset, shuffle=True, batch_size=args.batch_size)
    val_loader = get_loader(val_dataset, shuffle=False, batch_size=1)

    model = tdegnn_temporal(
        nlayers=args.num_layers,
        nhid=args.hidden_dim,
        nin=INPUT_DIM[args.dataset],
        nout=OUTPUT_DIM[args.dataset],
        dropout=args.dropout,
        dropoutOC=args.dropout,
        h=args.step_size,
        timeEmbeddingFreqs=args.time_embedding_freqs,
        sharedWeights=bool(args.shared_weights),
        multiplicativeReaction=bool(args.multiplicative_reaction),
        addU0=bool(args.add_u0),
        explicit=bool(args.explicit),
        metrpems=False,
        mha_dropout=args.mha_dropout,
        useMHA=bool(args.use_mha),
        baseline=False,
    )
    model.reset_parameters()
    model = model.to(device)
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

    exp_id = "".join(np.random.choice(list(string.ascii_lowercase + string.digits), 8))

    # Ready to train
    print(f"Start running experiment {exp_id}", flush=True)
    print(
        f"Number of trainable parameters : {count_trainable_param(model)}", flush=True
    )

    # ---------------------------------- Start training --------------------------------
    for epoch in range(args.epochs):
        train_mse, train_mae = train(model, train_loader, optimizer, ema, device)
        scheduler.step()
        with ema():
            val_mse, val_mae = validate(model, val_loader, device)

        # Logging
        train_mses.append(train_mse)
        train_maes.append(train_mae)
        val_mses.append(val_mse)
        val_maes.append(val_mae)

        print(f"{epoch=}, {train_mae=:.4e}, {val_mae=:.4e}", flush=True)
        # Save best model
        if val_mae < best_val_mae:
            best_val_mae = val_mae
            best_state_dict = copy.deepcopy(ema.state_dict())
            print(f"Best at {epoch=}", flush=True)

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
        true_trajectory_shapes = [traj[1:].shape for traj in test_data["trajectories"]]
        test_data["trajectories"] = [
            scaler.transform(traj[1:].reshape(-1, OUTPUT_DIM[args.dataset])).reshape(
                *shape
            )
            for shape, traj in zip(true_trajectory_shapes, test_data["trajectories"])
        ]
        del test_data["is_missings"]

        test_dataset = TDE_GNN_Dataset(
            **test_data,
            dataset=args.dataset,
            time_embedding_freqs=args.time_embedding_freqs,
            max_time=MAX_TIMES[args.dataset],
            window=-1,
        )
        test_loader = get_loader(test_dataset, batch_size=1, shuffle=False)
        true_trajectories = [batch_data.y.numpy() for batch_data in test_loader]

        with ema():
            pred_trajectories, nfes, runtimes = simulate(model, test_loader, device)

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
        print(file_name)
        print(f"nfe in {graph_domain=}: {np.mean(nfes)}")
        print(f"runtime in {graph_domain=}: {np.mean(runtimes)}")
        for time_domain, nrmse in nrmses.items():
            print(f"NRMSE in {graph_domain=}, {time_domain=}: ", end="")
            print(
                f"{np.mean(nrmse):.4e} ± {1.96 * nrmse.std() / np.sqrt(len(nrmse)):.4e}"
            )

    # Get lyapunov exponent if dataset is rossler
    if args.dataset == "rossler":
        exponents = measure_lyapunov(val_data, model, ema, scaler, device)
        print(
            f"Lyapunov exponent at perturbation ~ N(0, 0.001): {np.mean(exponents):.4e} ± {1.96 * np.std(exponents) / np.sqrt(len(exponents)):.4e}"
        )


if __name__ == "__main__":
    main()
