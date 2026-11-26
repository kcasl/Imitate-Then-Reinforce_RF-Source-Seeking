"""Φ(H): CSI representations computed on-GPU from the stored unit-power CFR.

  cfr  raw re/im CFR (default)       cir  per-link delay profile |IFFT_k H|
  aoa  RX ULA angular spectrum       ad   angle x delay power map
Combine with '+', e.g. 'cfr+ad'. Every representation also gets the RSS scalar.
"""
from __future__ import annotations

import math

import torch
from torch import nn

from rfdyn import config as C
from rfdyn.sim.physics import ELEMENT_SPACING, WAVELENGTH

PHIS = ("cfr", "cir", "aoa", "ad", "cfr+ad")


def split_obs(obs: torch.Tensor):
    """obs[..., OBS_DIM] -> cfr (..., 2, 4, 4, K), rss (..., 1), proprio (..., 8)."""
    cfr = obs[..., :C.CFR_DIM].reshape(*obs.shape[:-1], *C.CFR_SHAPE)
    rss = obs[..., C.CFR_DIM:C.CFR_DIM + 1]
    prop = obs[..., C.CFR_DIM + 1:]
    return cfr, rss, prop


class CSIRepresentation(nn.Module):
    """Φ(H): raw CFR, CIR (delay), RX angular spectrum, or angle-delay map."""

    def __init__(self, phi: str = "cfr", n_angles: int = 16):
        super().__init__()
        assert phi in PHIS, phi
        self.phi = phi
        k = C.CFR_SHAPE[-1]
        nrx = C.CFR_SHAPE[1]
        sin_az = torch.linspace(-1 + 1 / n_angles, 1 - 1 / n_angles, n_angles)
        m = torch.arange(nrx) - (nrx - 1) / 2
        steer = torch.exp(-1j * 2 * math.pi * ELEMENT_SPACING / WAVELENGTH
                          * sin_az[:, None] * m[None, :])          # (A, R)
        self.register_buffer("steer", steer.to(torch.complex64), persistent=False)
        dims = {"cfr": C.CFR_DIM, "cir": 16 * k, "aoa": n_angles, "ad": n_angles * k}
        self.dim = 1 + sum(dims[p] for p in phi.split("+"))

    def forward(self, cfr: torch.Tensor, rss: torch.Tensor) -> torch.Tensor:
        h = torch.complex(cfr[..., 0, :, :, :], cfr[..., 1, :, :, :])   # (..., R, T, K)
        feats = [rss]
        for p in self.phi.split("+"):
            if p == "cfr":
                feats.append(cfr.flatten(-4))
            elif p == "cir":
                cir = torch.fft.ifft(h, dim=-1).abs()
                feats.append(torch.log(cir.flatten(-3) + 1e-3))
            elif p in ("aoa", "ad"):
                beam = torch.einsum("ar,...rtk->...atk", self.steer.conj(), h)  # (..., A, T, K)
                if p == "aoa":
                    pw = beam.abs().pow(2).sum((-1, -2))
                    feats.append(torch.log(pw / pw.sum(-1, keepdim=True) + 1e-4))
                else:
                    tau = torch.fft.ifft(beam, dim=-1).abs().pow(2).sum(-2)   # (..., A, K)
                    tau = tau / tau.sum((-1, -2), keepdim=True)
                    feats.append(torch.log(tau.flatten(-2) + 1e-4))
        return torch.cat(feats, -1)
