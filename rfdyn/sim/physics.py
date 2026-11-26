"""numba ports of the rf_physics hot paths + a wideband (multi-subcarrier) CFR.

Semantics match ``rf_physics`` (same ray tracer, same wall-loss model, same
bresenham rasterisation) so the v6 channel is the v5 channel extended along
frequency. Grid convention: a point is (x, y); ``world[y, x]`` True == wall.
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit

from rf_physics import (
    CAPTURE_RADIUS_M, CARRIER_HZ, ELEMENT_SPACING, LIGHT_SPEED, MAX_BOUNCES,
    MAX_PATH_DIST_M, N_RX, N_SPECULAR_RAYS, N_TX, NOISE_POWER_W, REFLECTION_GAIN,
    TX_POWER_W, WALL_LOSS_DB, WAVELENGTH,
)

# Wideband CFR: K subcarriers over B Hz centred on the 2.4 GHz carrier.
# 160 MHz -> 1.9 m delay resolution; 10 MHz spacing -> 30 m unambiguous range.
N_SUBCARRIERS = 16
BANDWIDTH_HZ = 160e6
SUBCARRIER_HZ = CARRIER_HZ + (np.arange(N_SUBCARRIERS) - (N_SUBCARRIERS - 1) / 2) * (
    BANDWIDTH_HZ / N_SUBCARRIERS)
# Receiver noise referred to the channel gain: var(n) = N0 / P_tx per entry.
CHANNEL_NOISE_VAR = NOISE_POWER_W / TX_POWER_W


# ----------------------------------------------------------------------------
# Rasterisation
# ----------------------------------------------------------------------------
@njit(cache=True)
def count_wall_crossings(ax, ay, bx, by, world):
    """Occupied-region entries along the pixel line a->b (OOB counts as wall)."""
    ny, nx = world.shape
    x0 = int(round(ax)); y0 = int(round(ay))
    x1 = int(round(bx)); y1 = int(round(by))
    dx = abs(x1 - x0); dy = -abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx + dy
    hits = 0
    prev = False
    while True:
        wall = not (0 <= x0 < nx and 0 <= y0 < ny) or world[y0, x0]
        if wall and not prev:
            hits += 1
        prev = wall
        if x0 == x1 and y0 == y1:
            break
        e2 = 2 * err
        if e2 >= dy:
            err += dy
            x0 += sx
        if e2 <= dx:
            err += dx
            y0 += sy
    return hits


@njit(cache=True)
def line_has_wall(x0, y0, x1, y1, world):
    """Any wall on the bresenham line, skipping the first cell (adwa_env semantics)."""
    sx0, sy0 = x0, y0
    dx = abs(x1 - x0); dy = -abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx + dy
    while True:
        if not (x0 == sx0 and y0 == sy0):
            if world[y0, x0]:
                return True
        if x0 == x1 and y0 == y1:
            return False
        e2 = 2 * err
        if e2 >= dy:
            err += dy
            x0 += sx
        if e2 <= dx:
            err += dx
            y0 += sy


@njit(cache=True)
def _clear_los(ax, ay, bx, by, world):
    ny, nx = world.shape
    x0 = int(round(ax)); y0 = int(round(ay))
    x1 = int(round(bx)); y1 = int(round(by))
    # count cells first (bresenham length = max(|dx|,|dy|)+1)
    n = max(abs(x1 - x0), abs(y1 - y0)) + 1
    dx = abs(x1 - x0); dy = -abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx + dy
    i = 0
    while True:
        check = (n <= 2) or (0 < i < n - 1)
        if check and 0 <= x0 < nx and 0 <= y0 < ny and world[y0, x0]:
            return False
        if x0 == x1 and y0 == y1:
            return True
        e2 = 2 * err
        if e2 >= dy:
            err += dy
            x0 += sx
        if e2 <= dx:
            err += dx
            y0 += sy
        i += 1


@njit(cache=True)
def bfs_distance_field(world, sx, sy):
    """4-neighbour BFS step count to (sx, sy); -1 where unreachable."""
    ny, nx = world.shape
    dist = np.full((ny, nx), -1, dtype=np.int32)
    qx = np.empty(ny * nx, dtype=np.int32)
    qy = np.empty(ny * nx, dtype=np.int32)
    head = 0; tail = 0
    dist[sy, sx] = 0
    qx[tail] = sx; qy[tail] = sy; tail += 1
    while head < tail:
        cx = qx[head]; cy = qy[head]; head += 1
        d = dist[cy, cx] + 1
        for k in range(4):
            if k == 0:
                px, py = cx + 1, cy
            elif k == 1:
                px, py = cx - 1, cy
            elif k == 2:
                px, py = cx, cy + 1
            else:
                px, py = cx, cy - 1
            if 0 <= px < nx and 0 <= py < ny and not world[py, px] and dist[py, px] == -1:
                dist[py, px] = d
                qx[tail] = px; qy[tail] = py; tail += 1
    return dist


# ----------------------------------------------------------------------------
# Ray tracer (port of rf_physics._specular_paths)
# ----------------------------------------------------------------------------
@njit(cache=True)
def _first_wall_hit(x, y, dx, dy, world, max_dist):
    ny, nx = world.shape
    length = math.hypot(dx, dy)
    if length < 1e-15 or max_dist <= 1e-9:
        return False, 0.0, 0.0, 0.0, 0.0, 0.0
    dx /= length; dy /= length
    map_x = int(math.floor(x)); map_y = int(math.floor(y))
    delta_x = abs(1.0 / dx) if abs(dx) > 1e-15 else 1e30
    delta_y = abs(1.0 / dy) if abs(dy) > 1e-15 else 1e30
    step_x = 1 if dx > 0 else -1
    step_y = 1 if dy > 0 else -1
    side_x = ((map_x + 1 - x) if dx > 0 else (x - map_x)) * delta_x
    side_y = ((map_y + 1 - y) if dy > 0 else (y - map_y)) * delta_y
    while True:
        if side_x < side_y:
            dist = side_x; side_x += delta_x; map_x += step_x; side = 0
        else:
            dist = side_y; side_y += delta_y; map_y += step_y; side = 1
        if dist > max_dist:
            return False, 0.0, 0.0, 0.0, 0.0, 0.0
        if not (0 <= map_x < nx and 0 <= map_y < ny) or world[map_y, map_x]:
            if side == 0:
                nnx, nny = -float(step_x), 0.0
            else:
                nnx, nny = 0.0, -float(step_y)
            return True, x + dx * dist, y + dy * dist, nnx, nny, dist


@njit(cache=True)
def specular_paths(rx, ry, sx, sy, world, resolution_m):
    """Returns (dist_m, amp, aoa, aod, bounces) arrays, unmerged."""
    n_max = N_SPECULAR_RAYS * (MAX_BOUNCES + 2)
    out = np.zeros((n_max, 5))
    n = 0
    max_cells = MAX_PATH_DIST_M / resolution_m
    radius = CAPTURE_RADIUS_M / resolution_m
    scatter_eps = 0.18 / resolution_m
    ny, nx = world.shape
    for k in range(N_SPECULAR_RAYS):
        ang = 2 * math.pi * k / N_SPECULAR_RAYS
        dx = math.cos(ang); dy = math.sin(ang)
        x = rx; y = ry
        travelled = 0.0
        bounces = 0
        while travelled < max_cells and bounces <= MAX_BOUNCES:
            ok, hx, hy, nxn, nyn, seg = _first_wall_hit(x, y, dx, dy, world, max_cells - travelled)
            if not ok:
                break
            # capture test
            t = (sx - x) * dx + (sy - y) * dy
            t = min(max(t, 0.0), seg)
            qx = x + t * dx; qy = y + t * dy
            if math.hypot(sx - qx, sy - qy) <= radius and bounces > 0:
                dist_m = (travelled + t) * resolution_m
                amp = (WAVELENGTH / (4 * math.pi * max(dist_m, 1e-3))) * (REFLECTION_GAIN ** bounces)
                out[n, 0] = dist_m; out[n, 1] = amp; out[n, 2] = ang
                out[n, 3] = math.atan2(-dy, -dx); out[n, 4] = bounces
                n += 1
                break
            if bounces == 0:
                px = hx - dx * scatter_eps; py = hy - dy * scatter_eps
                ix = int(math.floor(px)); iy = int(math.floor(py))
                if 0 <= ix < nx and 0 <= iy < ny and not world[iy, ix]:
                    if _clear_los(px, py, sx, sy, world):
                        d1 = travelled + max(seg - scatter_eps, 0.0)
                        d2 = math.hypot(sx - px, sy - py)
                        dist_m = (d1 + d2) * resolution_m
                        amp = (WAVELENGTH / (4 * math.pi * max(dist_m, 1e-3))) * 0.35
                        out[n, 0] = dist_m; out[n, 1] = amp; out[n, 2] = ang
                        out[n, 3] = math.atan2(py - sy, px - sx); out[n, 4] = 1
                        n += 1
            travelled += seg
            if abs(nxn) >= abs(nyn):
                dx = -dx
            else:
                dy = -dy
            bounces += 1
            x = hx + dx * 1e-3
            y = hy + dy * 1e-3
    return out[:n]


def merge_paths(p: np.ndarray) -> np.ndarray:
    """Keep the shortest path per (bounce count, coarse AoA) — rf_physics._merge_paths."""
    if len(p) == 0:
        return p
    bin_w = 2 * np.pi / N_SPECULAR_RAYS
    keys = p[:, 4].astype(np.int64) * 100000 + np.round(p[:, 2] / bin_w).astype(np.int64)
    order = np.lexsort((p[:, 0], keys))
    keys_s = keys[order]
    first = np.ones(len(order), dtype=bool)
    first[1:] = keys_s[1:] != keys_s[:-1]
    return p[order[first]]


@njit(cache=True)
def _direct_wideband(rx, ry, sx, sy, heading, world, resolution_m, freqs):
    """Exact per-element (spherical) direct path with 18 dB per wall crossing."""
    K = freqs.shape[0]
    h = np.zeros((N_RX, N_TX, K), dtype=np.complex128)
    half_rx = (N_RX - 1) / 2.0
    half_tx = (N_TX - 1) / 2.0
    pr_x = -math.sin(heading); pr_y = math.cos(heading)
    for r in range(N_RX):
        off_r = (r - half_rx) * ELEMENT_SPACING / resolution_m
        rxx = rx + off_r * pr_x; rxy = ry + off_r * pr_y
        for t in range(N_TX):
            off_t = (t - half_tx) * ELEMENT_SPACING / resolution_m
            txx = sx; txy = sy + off_t  # TX ULA heading 0 -> perpendicular (0, 1)
            d = max(math.hypot(rxx - txx, rxy - txy) * resolution_m, 1e-3)
            walls = count_wall_crossings(txx, txy, rxx, rxy, world)
            amp = (WAVELENGTH / (4 * math.pi * d)) * 10.0 ** (-WALL_LOSS_DB * walls / 20.0)
            for k in range(K):
                ph = -2 * math.pi * freqs[k] * d / LIGHT_SPEED
                h[r, t, k] = amp * complex(math.cos(ph), math.sin(ph))
    return h


def _steering(n: int, heading: float, bearing: np.ndarray) -> np.ndarray:
    """ULA steering for each bearing -> (len(bearing), n)."""
    sin_az = np.cos(bearing) * (-np.sin(heading)) + np.sin(bearing) * np.cos(heading)
    m = np.arange(n) - (n - 1) / 2
    return np.exp(-1j * 2 * np.pi * ELEMENT_SPACING / WAVELENGTH * sin_az[:, None] * m[None, :])


def wideband_cfr(robot, source, world, heading: float, resolution_m: float,
                 freqs: np.ndarray = SUBCARRIER_HZ) -> tuple[np.ndarray, np.ndarray]:
    """H[rx, tx, k] = direct (exact, wall-attenuated) + far-field specular paths.

    Returns (H complex128 [4,4,K], merged paths [P,5]). Narrowband steering is
    used for reflections (array aperture << c / B).
    """
    rx, ry = float(robot[0]), float(robot[1])
    sx, sy = float(source[0]), float(source[1])
    paths = merge_paths(specular_paths(rx, ry, sx, sy, world, resolution_m))
    h = _direct_wideband(rx, ry, sx, sy, float(heading), world, resolution_m, freqs)
    if len(paths):
        a_rx = _steering(N_RX, heading, paths[:, 2])            # (P, R)
        a_tx = _steering(N_TX, 0.0, paths[:, 3])                # (P, T)
        phase = np.exp(-1j * 2 * np.pi * paths[:, 0:1] * freqs[None, :] / LIGHT_SPEED)  # (P, K)
        alpha = paths[:, 1:2] * phase
        h = h + np.einsum("pr,pt,pk->rtk", a_rx, np.conj(a_tx), alpha)
    return h, paths


def warmup() -> None:
    """Trigger JIT compilation (call in the parent before forking workers)."""
    w = np.zeros((40, 40), dtype=np.bool_)
    w[0, :] = w[-1, :] = w[:, 0] = w[:, -1] = True
    w[20, 5:30] = True
    bfs_distance_field(w, 5, 5)
    line_has_wall(3, 3, 30, 30, w)
    count_wall_crossings(3.0, 3.0, 30.0, 30.0, w)
    wideband_cfr((5.0, 5.0), (30.0, 30.0), w, 0.3, 0.1)
