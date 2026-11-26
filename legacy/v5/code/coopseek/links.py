"""Three RF links and the Coordinator's closed-form fusion.

    S ── SE ── E (Explorer; seeking CSI, SMT)
    S ── SC ── C (Coordinator; second view of the source)
    C ── CE ── E (calibrated inter-agent channel + relative pose)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from rf_physics import path_rf_features, simulate_mimo_link

from coopseek.spec import CALIB_CORR_FLOOR, K_USABLE, SIGMA_LOS_M, SIGMA_NLOS_M


def wrap(angle: float) -> float:
    return float((angle + np.pi) % (2.0 * np.pi) - np.pi)


def _intensity(h: np.ndarray) -> float:
    return float(np.log10(np.mean(np.abs(h) ** 2) + 1e-30))


def _direct(paths: list[dict]):
    return next((p for p in paths if p.get("kind") == "direct"),
                max(paths, key=lambda p: float(p["amp"])))


def _corr(h: np.ndarray, h0: np.ndarray) -> float:
    a = np.asarray(h, dtype=np.complex128).ravel()
    b = np.asarray(h0, dtype=np.complex128).ravel()
    den = float(np.linalg.norm(a) * np.linalg.norm(b)) + 1e-12
    return float(np.abs(np.vdot(a, b)) / den)


@dataclass
class LinkView:
    delay_m: float
    aoa: float
    k_factor: float
    los: bool
    intensity: float
    h: np.ndarray
    features: np.ndarray

    @property
    def usable(self) -> bool:
        return self.los or self.k_factor >= K_USABLE

    @property
    def sigma_m(self) -> float:
        return SIGMA_LOS_M if self.los else SIGMA_NLOS_M


def measure_link(rx_xy, tx_xy, world, rx_heading: float, resolution_m: float) -> LinkView:
    h, paths = simulate_mimo_link(rx_xy, tx_xy, world, rx_heading, resolution_m)
    peak = _direct(paths)
    los = str(peak.get("kind")) == "direct" and int(peak.get("walls", 1)) == 0
    feats = path_rf_features(paths, rx_heading)
    return LinkView(
        delay_m=float(peak["dist"]),
        aoa=float(peak["aoa"]),
        k_factor=float(feats[0]),
        los=bool(los),
        intensity=_intensity(h),
        h=h,
        features=feats.astype(np.float32),
    )


def polar_fix(rx_xy: np.ndarray, delay_m: float, aoa: float, resolution_m: float) -> np.ndarray:
    """p = p_rx + (d / Δ) u(θ)  — delay in metres, pose in occupancy cells."""
    cells = delay_m / max(float(resolution_m), 1e-6)
    return np.asarray(rx_xy, dtype=np.float64) + cells * np.array(
        (np.cos(aoa), np.sin(aoa)), dtype=np.float64)


def fuse_source(p_e, p_c, se: LinkView, sc: LinkView, resolution_m: float
                ) -> tuple[np.ndarray | None, float]:
    """Inverse-variance blend of two polar source fixes (cells)."""
    acc = np.zeros(2, dtype=np.float64)
    wsum = 0.0
    if se.usable:
        w = 1.0 / (se.sigma_m ** 2)
        acc += w * polar_fix(p_e, se.delay_m, se.aoa, resolution_m)
        wsum += w
    if sc.usable:
        w = 1.0 / (sc.sigma_m ** 2)
        acc += w * polar_fix(p_c, sc.delay_m, sc.aoa, resolution_m)
        wsum += w
    if wsum < 1e-9:
        return None, 0.0
    return acc / wsum, float(np.clip(wsum / (wsum + 8.0), 0.0, 1.0))


def intensity_heading(p_e, p_c, i_e: float, i_c: float) -> np.ndarray | None:
    """ĝ direction: toward the agent with stronger source intensity."""
    dlt = np.asarray(p_e, dtype=np.float64) - np.asarray(p_c, dtype=np.float64)
    nrm = float(np.linalg.norm(dlt))
    if nrm < 1e-6:
        return None
    u = dlt / nrm
    return u if (i_e >= i_c) else -u


def mix_heading(polar_xy, grad_xy, p_e, blend: float) -> tuple[float, float]:
    """Return (θ_adv, confidence). θ is a world heading."""
    vec = None
    conf = 0.0
    if polar_xy is not None:
        v = np.asarray(polar_xy, dtype=np.float64) - np.asarray(p_e, dtype=np.float64)
        if float(np.linalg.norm(v)) > 1e-6:
            vec = v
            conf = 1.0
    if grad_xy is not None:
        g = np.asarray(grad_xy, dtype=np.float64)
        vec = g if vec is None else (1.0 - blend) * vec + blend * g * float(np.linalg.norm(vec))
        conf = max(conf, 0.45)
    if vec is None or float(np.linalg.norm(vec)) < 1e-8:
        return 0.0, 0.0
    return float(np.arctan2(vec[1], vec[0])), float(conf)


class CECalib:
    """LOS CSI template of C↔E, taken at spawn (nothing between the pair)."""

    def __init__(self, h0: np.ndarray, delay_m: float, intensity: float):
        self.h0 = np.asarray(h0, dtype=np.complex128)
        self.delay_m = float(delay_m)
        self.intensity = float(intensity)

    def residual(self, h: np.ndarray) -> float:
        rho = _corr(h, self.h0)
        return float(np.clip(1.0 - max(rho, CALIB_CORR_FLOOR), 0.0, 1.0))
