"""Encoder f_θ, action-conditioned transition g_ω, and the shared policy backbone.

All methods: RFEncoder(Φ) -> z_t ⊕ proprio -> GRU -> heads {STOP, move(5), progress, value}.
  dyn_mode='none'      B0/B1/B2/B3
  dyn_mode='response'  P1  (Variant A): GRU also gets [ẑ_t, z_t − ẑ_t], ẑ_t = g(z_{t−1}, a_{t−1}, m_{t−1})
  dyn_mode='candidate' P1-cand (Variant B): + proj[g(z_t, a) − z_t for every move a]
  conditioned=False    A2: g sees neither action nor movement metadata
The progress head is trained on a train-time label only; value is used by the PPO critic.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from rfdyn import config as C
from rfdyn.models.csi import CSIRepresentation, split_obs


class RFEncoder(nn.Module):
    def __init__(self, phi: str = "cfr", z_dim: int = 128, width: int = 256):
        super().__init__()
        self.rep = CSIRepresentation(phi)
        self.net = nn.Sequential(
            nn.LayerNorm(self.rep.dim), nn.Linear(self.rep.dim, width), nn.GELU(),
            nn.Linear(width, width), nn.GELU(), nn.Linear(width, z_dim))
        self.z_dim = z_dim

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        cfr, rss, _ = split_obs(obs)
        return self.net(self.rep(cfr, rss))


class Dynamics(nn.Module):
    """ẑ_{t+1} = z_t + MLP(z_t, e(a_t), m_t). m_t = (moved fraction, bump)."""

    def __init__(self, z_dim: int = 128, conditioned: bool = True, width: int = 256):
        super().__init__()
        self.conditioned = conditioned
        self.emb = nn.Embedding(C.N_ACTIONS, 32)
        self.net = nn.Sequential(nn.Linear(z_dim + 32 + 2, width), nn.GELU(),
                                 nn.Linear(width, width), nn.GELU(), nn.Linear(width, z_dim))

    def forward(self, z, a, m):
        e = self.emb(a.clamp_min(0).long())
        if not self.conditioned:
            e, m = torch.zeros_like(e), torch.zeros_like(m)
        return z + self.net(torch.cat((z, e, m), -1))


def prev_action_from_prop(prop):
    onehot = prop[..., :C.N_ACTIONS]
    has = onehot.sum(-1) > 0.5
    return onehot.argmax(-1), prop[..., C.N_ACTIONS:C.N_ACTIONS + 2], has


class Policy(nn.Module):
    def __init__(self, phi: str = "cfr", dyn_mode: str = "none", conditioned: bool = True,
                 z_dim: int = 128, hidden: int = 256):
        super().__init__()
        assert dyn_mode in ("none", "response", "candidate")
        self.cfg = {"phi": phi, "dyn_mode": dyn_mode, "conditioned": conditioned,
                    "z_dim": z_dim, "hidden": hidden}
        self.encoder = RFEncoder(phi, z_dim)
        self.prop = nn.Sequential(nn.Linear(C.PROPRIO_DIM, 32), nn.GELU())
        self.dyn_mode = dyn_mode
        self.dynamics = Dynamics(z_dim, conditioned) if dyn_mode != "none" else None
        in_dim = z_dim + 32
        if dyn_mode == "response":
            in_dim += 2 * z_dim
        elif dyn_mode == "candidate":
            in_dim += 2 * z_dim + z_dim
            self.cand_proj = nn.Linear(C.N_MOVES * z_dim, z_dim)
        self.gru = nn.GRU(in_dim, hidden, batch_first=True)
        self.stop_head = nn.Linear(hidden, 1)
        self.move_head = nn.Linear(hidden, C.N_MOVES)
        self.prog_head = nn.Linear(hidden, 1)
        self.value_head = nn.Linear(hidden, 1)
        nn.init.constant_(self.stop_head.bias, -3.0)
        self.hidden = hidden
        self.z_dim = z_dim

    # ------------------------------------------------------------- features
    def _inputs(self, obs, z, z_prev):
        """obs (B,T,D), z (B,T,z), z_prev (B,T,z) = z_{t-1} (zeros where unknown)."""
        _, _, prop = split_obs(obs)
        parts = [z, self.prop(prop)]
        if self.dyn_mode != "none":
            a_prev, m_prev, has = prev_action_from_prop(prop)
            zhat = self.dynamics(z_prev, a_prev, m_prev)
            valid = (has & (a_prev != C.STOP)).unsqueeze(-1).float()
            zhat = zhat * valid
            parts += [zhat, (z - zhat) * valid]
            if self.dyn_mode == "candidate":
                cands = []
                nominal = torch.zeros(*z.shape[:-1], 2, device=z.device)
                for a in C.MOVE_ACTIONS:
                    m = nominal.clone()
                    if a == C.FORWARD:
                        m[..., 0] = 1.0
                    aa = torch.full(z.shape[:-1], a, device=z.device, dtype=torch.long)
                    cands.append(self.dynamics(z, aa, m) - z)
                parts.append(self.cand_proj(torch.cat(cands, -1)))
        return torch.cat(parts, -1)

    def initial_state(self, batch: int, device):
        return (torch.zeros(1, batch, self.hidden, device=device),
                torch.zeros(batch, self.z_dim, device=device))

    def forward_seq(self, obs, state=None, starts=None):
        """obs (B,T,D). starts (B,T) bool marks episode starts (state reset).

        Returns dict of per-step outputs and the final recurrent state.
        """
        B, T, _ = obs.shape
        z = self.encoder(obs)
        h0, zp0 = state if state is not None else self.initial_state(B, obs.device)
        if starts is None:
            z_prev = torch.cat((zp0.unsqueeze(1), z[:, :-1]), 1)
            x = self._inputs(obs, z, z_prev)
            out, hT = self.gru(x, h0)
        else:
            outs, h = [], h0
            zp = zp0
            for t in range(T):
                keep = (~starts[:, t]).float()
                h = h * keep.view(1, B, 1)
                zp = zp * keep.view(B, 1)
                x = self._inputs(obs[:, t:t + 1], z[:, t:t + 1], zp.unsqueeze(1))
                o, h = self.gru(x, h)
                outs.append(o)
                zp = z[:, t]
            out, hT = torch.cat(outs, 1), h
        return {
            "stop": self.stop_head(out).squeeze(-1),
            "move": self.move_head(out),
            "prog": self.prog_head(out).squeeze(-1),
            "value": self.value_head(out).squeeze(-1),
            "z": z,
        }, (hT, z[:, -1])

    @staticmethod
    def action_logprobs(stop_logit, move_logits):
        """Joint 6-way log π(a): STOP vs (not STOP) x move."""
        ls = F.logsigmoid(stop_logit).unsqueeze(-1)
        lns = F.logsigmoid(-stop_logit).unsqueeze(-1)
        return torch.cat((ls, lns + F.log_softmax(move_logits, -1)), -1)

    @staticmethod
    def greedy(stop_logit, move_logits, tau_stop: float = 0.5):
        move = move_logits.argmax(-1) + 1
        stop = torch.sigmoid(stop_logit) > tau_stop
        return torch.where(stop, torch.zeros_like(move), move)


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


def save_policy(path, policy: Policy, extra: dict | None = None) -> None:
    torch.save({"cfg": policy.cfg, "model": policy.state_dict(), **(extra or {})}, path)


def load_policy(path, device="cpu") -> tuple[Policy, dict]:
    ck = torch.load(path, map_location=device, weights_only=False)
    p = Policy(**ck["cfg"]).to(device)
    p.load_state_dict(ck["model"])
    return p, ck
