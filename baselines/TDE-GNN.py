import argparse
import copy
import itertools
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
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torch_geometric.data as gData
import yaml
from torch.utils.data import Dataset
from torch_geometric.loader import DataLoader
from torch_geometric.nn.inits import glorot, zeros
from torch_geometric.utils import add_self_loops, get_laplacian, remove_self_loops

sys.path.append(str(Path(__file__).parents[1]))
from NGS.data import get_loader, preprocess
from NGS.ema import EMA
from NGS.evaluate import get_nrmse
from NGS.model import count_trainable_param
from NGS.scheduler import CosineScheduler
from path import DATA_DIR, RESULT_DIR

arr32 = npt.NDArray[np.float32]

MAX_TIME = 5.0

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
                        lag=3,  # in_dim=3: [cos(phase), sin(phase), omega]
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
    parser.add_argument("--dataset", default="kuramoto")
    parser.add_argument("--threshold", type=int, choices=[3, 4, 6])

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
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--lr_max_mult", type=float, default=0.4)
    parser.add_argument("--period_mult", type=float, default=1.0)

    # Training
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--batch_size", type=int, default=128)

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


def train(
    model: tdegnn_temporal,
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
        phase = batch_data.x  # [N, 1]

        # edge_index: [2, BE], edge_attr: [BE, 1]
        edge_index, edge_attr = get_edge(
            phase, threshold, batch_data.glob_attr, batch_data.ptr
        )
        pred_y = model(  # [BN, 1]
            T=torch.cat(  # [BN, 3]
                [torch.cos(phase), torch.sin(phase), batch_data.node_attr], dim=1
            ),
            time_feature=batch_data.time_embedding[0],  # [BN, 2*num_freqs, lag]
            edge_index=edge_index,
            edge_attr=edge_attr,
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
    model: tdegnn_temporal,
    data_loader: DataLoader,
    threshold: float,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    mse = torch.tensor(0.0, device=device)
    mae = torch.tensor(0.0, device=device)

    for batch_data in data_loader:
        batch_data = batch_data.to(device)
        pred_ys: list[torch.Tensor] = []  # W * [N, 1]
        phase = batch_data.x
        for time_embedding in batch_data.time_embedding:
            edge_index, edge_attr = get_edge(
                phase, threshold, batch_data.glob_attr, batch_data.ptr
            )
            phase = model(  # [N, 1]
                T=torch.cat(
                    [torch.cos(phase), torch.sin(phase), batch_data.node_attr],
                    dim=1,
                ),
                time_feature=time_embedding,
                edge_index=edge_index,
                edge_attr=edge_attr,
                regression=True,
            )
            pred_ys.append(phase.clone())

        pred_y = torch.stack(pred_ys, dim=0)  # [W, N, 1]
        mse += F.mse_loss(pred_y, batch_data.y)
        mae += F.l1_loss(pred_y, batch_data.y)

    return mse / len(data_loader), mae / len(data_loader)


@torch.no_grad()
def simulate(
    model: tdegnn_temporal,
    data_loader: DataLoader,
    threshold: float,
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
        phase = batch_data.x
        for time_embedding in batch_data.time_embedding:
            edge_index, edge_attr = get_edge(
                phase, threshold, batch_data.glob_attr, batch_data.ptr
            )
            phase = model(  # [N, 1]
                T=torch.cat(
                    [torch.cos(phase), torch.sin(phase), batch_data.node_attr],
                    dim=1,
                ),
                time_feature=time_embedding,
                edge_index=edge_index,
                edge_attr=edge_attr,
                regression=True,
            )
            pred_ys.append(phase.clone())

        torch.cuda.synchronize()
        end = time.perf_counter()

        trajectories.append(torch.stack(pred_ys, dim=0))
        nfes.append(len(batch_data.time_embedding))
        runtimes.append(end - start)

    return [traj.cpu().numpy() for traj in trajectories], nfes, runtimes


def main() -> None:
    args = get_args()
    threshold = np.pi / args.threshold
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    exp_id = "".join(np.random.choice(list(string.ascii_lowercase + string.digits), 8))

    # Load data
    df = cast(pd.DataFrame, pd.read_pickle(DATA_DIR / "kuramoto_train.pkl"))
    train_data, val_data = preprocess(df, val_ratio=0.2)
    train_dataset = TDE_GNN_Dataset(
        **train_data,
        time_embedding_freqs=args.time_embedding_freqs,
        max_time=MAX_TIME,
        window=1,
    )
    val_dataset = TDE_GNN_Dataset(
        **val_data,
        time_embedding_freqs=args.time_embedding_freqs,
        max_time=MAX_TIME,
        window=-1,
    )
    train_loader = get_loader(train_dataset, shuffle=True, batch_size=args.batch_size)
    val_loader = get_loader(val_dataset, shuffle=False, batch_size=1)

    model = tdegnn_temporal(
        nlayers=args.num_layers,
        nhid=args.hidden_dim,
        nin=3,
        nout=1,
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

    # Ready to train
    print(f"Start running experiment {exp_id}")
    print(f"Number of trainable parameters : {count_trainable_param(model)}")

    # ---------------------------------- Start training --------------------------------
    for epoch in range(args.epochs):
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
            print(f"Best at {epoch=}, {train_mae=:.4e}, {val_mae=:.4e}")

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
    true_trajectories = [batch_data.y.numpy() for batch_data in val_loader]
    with ema():
        pred_trajectories, nfes, runtimes = simulate(
            model, val_loader, threshold, device
        )

    nrmse = np.array(
        [
            get_nrmse(pred_traj, true_traj)
            for pred_traj, true_traj in zip(pred_trajectories, true_trajectories)
        ]
    )

    # ------------------------------- Rollout evaluation2 -----------------------------
    # Load data
    df = cast(pd.DataFrame, pd.read_pickle(DATA_DIR / "kuramoto_long.pkl"))
    _, test_data = preprocess(df, val_ratio=1.0)

    test_dataset = TDE_GNN_Dataset(
        **test_data,
        time_embedding_freqs=args.time_embedding_freqs,
        max_time=20.0,
        window=-1,
    )
    test_loader = get_loader(test_dataset, shuffle=False, batch_size=1)

    true_trajectories = [batch_data.y.numpy() for batch_data in test_loader]
    with ema():
        pred_trajectories, nfes, runtimes = simulate(
            model, test_loader, threshold, device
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
    print(f"nfe: {np.mean(nfes)}")
    print(f"runtime: {np.mean(runtimes)}")
    print(f"NRMSE: {nrmse.mean():.4e} ± {1.96 * nrmse.std() / np.sqrt(len(nrmse)):.4e}")


if __name__ == "__main__":
    main()
