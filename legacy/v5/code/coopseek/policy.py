"""Explorer policy: v5 (θ, go, stop) heads, Coordinator token in the SMT bank."""
from __future__ import annotations

import torch
from torch import nn

from rfseek.models.policy import RecurrentActorCritic

from coopseek.spec import COORD_MSG_DIM, MIMO_DIM, OBS_DIM
from adwa_env import POSE_DIM, PREV_ACTION_DIM


def split_coop_observation(observation: torch.Tensor):
    mimo = observation[..., :MIMO_DIM]
    prev = observation[..., MIMO_DIM:MIMO_DIM + PREV_ACTION_DIM]
    pose = observation[..., MIMO_DIM + PREV_ACTION_DIM:MIMO_DIM + PREV_ACTION_DIM + POSE_DIM]
    coord = observation[..., -COORD_MSG_DIM:]
    return mimo, prev, pose, coord


class CoordEncoder(nn.Module):
    def __init__(self, embedding_size: int = 16):
        super().__init__()
        self.embedding_size = embedding_size
        self.net = nn.Sequential(
            nn.Linear(COORD_MSG_DIM, embedding_size),
            nn.Tanh(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CoopExplorerPolicy(RecurrentActorCritic):
    """Same three heads as v5. Extra CoordEncoder is concatenated into z_t
    so Coordinator advice sits in the SMT memory with Explorer CSI."""

    def __init__(self, observation_size: int = OBS_DIM, hidden_size: int = 128,
                 memory_size: int = 16, use_memory: bool = True):
        super().__init__(observation_size=observation_size, hidden_size=hidden_size,
                         memory_size=memory_size, use_memory=use_memory)
        self.coord_encoder = CoordEncoder(embedding_size=16)
        extra = self.coord_encoder.embedding_size
        self.feature_size = (self.mimo_encoder.embedding_size
                             + self.pose_encoder.embedding_size
                             + self.action_encoder.embedding_size
                             + extra)
        if self.use_memory:
            from encoders import SceneMemoryEncoder
            self.memory_encoder = SceneMemoryEncoder(
                self.feature_size, embedding_size=hidden_size)
        else:
            self.ff_state = nn.Sequential(
                nn.Linear(self.feature_size, hidden_size),
                nn.ReLU(),
                nn.Linear(hidden_size, hidden_size),
                nn.ReLU(),
            )

    def encode_observation(self, observation: torch.Tensor) -> torch.Tensor:
        if observation.dim() == 1:
            observation = observation.unsqueeze(0)
        mimo, prev, pose, coord = split_coop_observation(observation)
        return torch.cat(
            (self.mimo_encoder(mimo), self.pose_encoder(pose),
             self.action_encoder(prev), self.coord_encoder(coord)),
            dim=-1,
        )
