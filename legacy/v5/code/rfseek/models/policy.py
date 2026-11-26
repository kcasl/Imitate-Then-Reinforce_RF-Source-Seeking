"""Actor-critic: MIMO/pose/action encoders + optional SMT + (theta, go, stop)."""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.distributions import Bernoulli, VonMises
from torch.nn import functional as F

from encoders import (
    ActionEncoder, MIMOChannelEncoder, PoseEncoder, SceneMemoryEncoder,
    split_observation,
)


def von_mises_entropy(kappa: torch.Tensor) -> torch.Tensor:
    i0 = torch.special.i0(kappa)
    i1 = torch.special.i1(kappa)
    return torch.log(2.0 * math.pi * i0) - kappa * (i1 / i0.clamp_min(1e-12))


class RecurrentActorCritic(nn.Module):
    """``use_memory=False`` is the SMT-off baseline: same encoders, FF on z_t."""

    def __init__(self, observation_size: int, hidden_size: int = 128,
                 memory_size: int = 16, use_memory: bool = True):
        super().__init__()
        self.mimo_encoder = MIMOChannelEncoder(embedding_size=128)
        self.pose_encoder = PoseEncoder(embedding_size=16)
        self.action_encoder = ActionEncoder(embedding_size=16)
        self.feature_size = (self.mimo_encoder.embedding_size
                             + self.pose_encoder.embedding_size
                             + self.action_encoder.embedding_size)
        self.use_memory = bool(use_memory)
        if self.use_memory:
            self.memory_encoder = SceneMemoryEncoder(
                self.feature_size, embedding_size=hidden_size)
            self.ff_state = None
        else:
            self.memory_encoder = None
            self.ff_state = nn.Sequential(
                nn.Linear(self.feature_size, hidden_size),
                nn.ReLU(),
                nn.Linear(hidden_size, hidden_size),
                nn.ReLU(),
            )
        self.actor_mu = nn.Linear(hidden_size, 1)
        self.actor_go = nn.Linear(hidden_size, 1)
        self.actor_stop = nn.Linear(hidden_size, 1)
        nn.init.constant_(self.actor_go.bias, 1.0)
        nn.init.constant_(self.actor_stop.bias, -2.0)
        self.critic = nn.Linear(hidden_size, 1)
        self.log_concentration = nn.Parameter(torch.tensor(2.8))
        self.hidden_size = hidden_size
        self.memory_size = memory_size
        self.observation_size = observation_size

    def concentration(self) -> torch.Tensor:
        return F.softplus(self.log_concentration) + 0.1

    def _dist(self, mu: torch.Tensor) -> VonMises:
        return VonMises(mu, self.concentration().expand_as(mu))

    def _stop_dist(self, logit: torch.Tensor) -> Bernoulli:
        return Bernoulli(logits=logit)

    def _go_dist(self, logit: torch.Tensor) -> Bernoulli:
        return Bernoulli(logits=logit)

    def _action_vector(self, theta: torch.Tensor, go: torch.Tensor,
                       stop: torch.Tensor) -> torch.Tensor:
        go_f = torch.where(stop.float() > 0.5, torch.zeros_like(go.float()), go.float())
        return torch.stack([torch.cos(theta), torch.sin(theta), go_f, stop.float()])

    def encode_observation(self, observation: torch.Tensor) -> torch.Tensor:
        if observation.dim() == 1:
            observation = observation.unsqueeze(0)
        mimo, prev, pose = split_observation(observation)
        return torch.cat(
            (self.mimo_encoder(mimo), self.pose_encoder(pose), self.action_encoder(prev)),
            dim=-1,
        )

    def blank_memory(self, device=None):
        device = device or next(self.parameters()).device
        memory = torch.zeros(self.memory_size, 1, self.feature_size, device=device)
        mask = torch.zeros(1, self.memory_size, device=device)
        return memory, mask

    def _attend(self, fused: torch.Tensor, memory: torch.Tensor, mask: torch.Tensor):
        if self.use_memory:
            state = self.memory_encoder(fused, memory, mask)
            memory = torch.cat([memory[1:], fused.unsqueeze(0)], dim=0)
            mask = torch.cat(
                [mask[:, 1:], torch.ones(mask.shape[0], 1, device=mask.device)],
                dim=1,
            )
            return state, memory, mask
        state = self.ff_state(fused)
        return state, memory, mask

    def _reset_if_needed(self, memory, mask, episode_start):
        if not episode_start:
            return memory, mask
        return memory * 0, mask * 0

    def forward_sequence(self, observations, episode_starts, initial_hidden=None):
        if initial_hidden is None:
            memory, mask = self.blank_memory(observations.device)
        else:
            memory, mask = initial_hidden[0].clone(), initial_hidden[1].clone()
        fused = self.encode_observation(observations)
        mus, go_logits, stop_logits, values = [], [], [], []
        for t in range(observations.shape[0]):
            memory, mask = self._reset_if_needed(
                memory, mask, bool(episode_starts[t].item()))
            state, memory, mask = self._attend(fused[t:t + 1], memory, mask)
            mus.append(self.actor_mu(state[0]).reshape(-1)[0])
            go_logits.append(self.actor_go(state[0]).reshape(-1)[0])
            stop_logits.append(self.actor_stop(state[0]).reshape(-1)[0])
            values.append(self.critic(state[0]).reshape(-1)[0])
        return (torch.stack(mus), torch.stack(go_logits),
                torch.stack(stop_logits), torch.stack(values))

    @torch.no_grad()
    def act(self, observation, hidden, episode_start, sample_stop: bool = True):
        memory, mask = self._reset_if_needed(hidden[0], hidden[1], episode_start)
        fused = self.encode_observation(observation)
        state, memory, mask = self._attend(fused, memory, mask)
        mu = self.actor_mu(state[0]).squeeze(-1)
        go_logit = self.actor_go(state[0]).squeeze(-1)
        stop_logit = self.actor_stop(state[0]).squeeze(-1)
        dist = self._dist(mu)
        go_dist = self._go_dist(go_logit)
        stop_dist = self._stop_dist(stop_logit)
        theta = dist.sample()
        stop = stop_dist.sample() if sample_stop else (stop_logit > 0.0).float()
        go = go_dist.sample() if sample_stop else (go_logit > 0.0).float()
        direction = self._action_vector(theta, go, stop)
        value = self.critic(state[0]).squeeze()
        heading_lp = dist.log_prob(theta)
        log_prob = heading_lp
        if sample_stop:
            log_prob = heading_lp + go_dist.log_prob(go) + stop_dist.log_prob(stop)
        return direction.cpu().numpy(), log_prob, value, (memory, mask), theta, stop

    @torch.no_grad()
    def greedy_direction(self, observation, hidden, episode_start):
        memory, mask = self._reset_if_needed(hidden[0], hidden[1], episode_start)
        fused = self.encode_observation(observation)
        state, memory, mask = self._attend(fused, memory, mask)
        theta = self.actor_mu(state[0]).squeeze(-1)
        go_logit = self.actor_go(state[0]).squeeze(-1)
        stop_logit = self.actor_stop(state[0]).squeeze(-1)
        stop = (stop_logit > 0.0).float()
        go = (go_logit > 0.0).float()
        direction = self._action_vector(theta, go, stop)
        return direction.cpu().numpy(), (memory, mask)

    @torch.no_grad()
    def value(self, observation, hidden, episode_start):
        memory, mask = hidden[0].clone(), hidden[1].clone()
        memory, mask = self._reset_if_needed(memory, mask, episode_start)
        fused = self.encode_observation(observation)
        state, _, _ = self._attend(fused, memory, mask)
        return self.critic(state[0]).squeeze()


def policy_from_checkpoint(ckpt) -> RecurrentActorCritic:
    policy = RecurrentActorCritic(
        ckpt["observation_size"],
        memory_size=int(ckpt.get("memory_size", 16)),
        use_memory=bool(ckpt.get("use_memory", True)),
    )
    policy.load_state_dict(ckpt["model"])
    return policy


def gae(rewards, values, dones, bootstrap, gamma=0.99, lam=0.95):
    advantages, carry = torch.zeros_like(rewards), torch.tensor(0.0)
    for t in reversed(range(len(rewards))):
        next_value = bootstrap if t == len(rewards) - 1 else values[t + 1]
        not_done = 1.0 - dones[t]
        carry = (rewards[t] + gamma * next_value * not_done - values[t]
                 + gamma * lam * not_done * carry)
        advantages[t] = carry
    return advantages
