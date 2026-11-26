"""Dual-agent Explorer / Coordinator tests."""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from adwa_maps import DEFAULT_DATA_DIR, list_buildings
from adwa_env import EnvConfig
from coopseek.coordinator import catchup_needed, separation_m
from coopseek.env import CoopSeekEnv
from coopseek.links import CECalib, fuse_source, polar_fix
from coopseek.spec import COORD_MSG_DIM, D_MAX_M, OBS_DIM


class FusionTests(unittest.TestCase):
    def test_polar_fix_along_x(self):
        rx = np.array((0.0, 0.0))
        p = polar_fix(rx, delay_m=1.0, aoa=0.0, resolution_m=0.1)
        np.testing.assert_allclose(p, (10.0, 0.0), atol=1e-6)

    def test_fuse_prefers_los(self):
        from coopseek.links import LinkView
        p_e = np.array((0.0, 0.0))
        p_c = np.array((0.0, 5.0))
        se = LinkView(1.0, 0.0, 0.9, True, 0.0, np.zeros((4, 4), np.complex128), np.zeros(13))
        sc = LinkView(10.0, 0.0, 0.05, False, 0.0, np.zeros((4, 4), np.complex128), np.zeros(13))
        hat, conf = fuse_source(p_e, p_c, se, sc, 1.0)
        self.assertIsNotNone(hat)
        self.assertGreater(conf, 0.0)
        self.assertLess(abs(hat[0] - 1.0), abs(hat[0] - 10.0))

    def test_calib_residual_zero_on_template(self):
        h = np.ones((4, 4), dtype=np.complex128)
        cal = CECalib(h, 1.0, 0.0)
        self.assertLess(cal.residual(h), 1e-6)
        h2 = np.eye(4, dtype=np.complex128)
        self.assertGreater(cal.residual(h2), 0.05)

    def test_catchup_trigger(self):
        self.assertTrue(catchup_needed(D_MAX_M + 0.1, True, 0.0, 0))
        self.assertFalse(catchup_needed(0.4, True, 0.0, 1))


@unittest.skipUnless(os.path.isdir(DEFAULT_DATA_DIR) and list_buildings(), "ADWA maps missing")
class EnvTests(unittest.TestCase):
    def setUp(self):
        self.env = CoopSeekEnv(EnvConfig(max_steps=40, difficulty="easy"), seed=7)

    def test_adjacent_los_spawn(self):
        obs = self.env.reset(split="train")
        self.assertEqual(obs.shape[0], OBS_DIM)
        d = separation_m(self.env.position, self.env.coord.position, self.env.resolution_m)
        self.assertGreater(d, 0.05)
        self.assertLess(d, 1.5)
        self.assertFalse(self.env._line_has_wall(
            self.env._cell(self.env.position), self.env._cell(self.env.coord.position)))
        self.assertGreaterEqual(float(obs[-COORD_MSG_DIM + 3]), 0.0)  # ce_los flag present
        self.assertTrue(self.env.last_discovery)
        self.assertGreater(float(obs[-1]), 0.5)  # discovery bit in coord token

    def test_coordinator_copies_history(self):
        self.env.reset(split="train")
        start_c = self.env.coord.position.copy()
        moved_e = False
        for _ in range(12):
            act = self.env.expert_action()
            obs, _, done, info = self.env.step(act)
            if info.get("go"):
                moved_e = True
            if done:
                break
        d = info["d_ce_m"]
        self.assertLess(d, D_MAX_M + 0.6)
        self.assertEqual(obs.shape[0], OBS_DIM)
        if moved_e:
            self.assertGreater(
                float(np.linalg.norm(self.env.coord.position - start_c)), 0.0)

    def test_policy_forward(self):
        import torch
        from coopseek.policy import CoopExplorerPolicy
        obs = self.env.reset(split="train")
        net = CoopExplorerPolicy(use_memory=True)
        hidden = net.blank_memory("cpu")
        direction, _hidden = net.greedy_direction(
            torch.as_tensor(obs), hidden, True)
        self.assertEqual(np.asarray(direction).reshape(-1).shape[0], 4)


if __name__ == "__main__":
    unittest.main()
