"""PDDL contract tests for protocol v5. Run from MIMOPathFinder:

  python -m unittest tests.test_protocol_v5
"""
from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from adwa_env import (
    ACTION_DIM, DISTANCE_REWARD_SCALE, FEATURE_DIM, PREV_ACTION_DIM,
    SLACK_REWARD, SUCCESS_REWARD, ADWANavigationEnv, EnvConfig,
    pack_action, unpack_action,
)
from rfseek.losses.imitation import ILLossWeights, imitation_loss
from rfseek.models.policy import RecurrentActorCritic
from rfseek.spec import (
    GOAL_RADIUS_M, OBS_DIM_V4, PPO_TRAINABLE_PREFIXES, REPORT_SEEDS,
    STEP_M, SUCCESS,
)
from rfseek.train.config import STAGES_V5, stage_config
from rfseek.train.evaluate import spl_score
from rfseek.train.freeze import set_ppo_trainable


def _place_in_goal(env) -> bool:
    """Move the agent onto a free cell with geodesic ≤ 1 m. Teacher-only helper."""
    radius_m = float(env.config.source_radius_m)
    sx, sy = int(env.source[0]), int(env.source[1])
    height, width = env.world.shape
    span = int(np.ceil(radius_m / env.resolution_m)) + 2
    best = None
    best_d = 10**9
    for y in range(max(0, sy - span), min(height, sy + span + 1)):
        for x in range(max(0, sx - span), min(width, sx + span + 1)):
            dist = int(env.distance_field[y, x])
            if dist < 0:
                continue
            if dist * env.resolution_m <= radius_m and dist < best_d:
                best = (x, y)
                best_d = dist
    if best is None:
        return False
    env.position = np.array(best, dtype=float)
    env._remaining_distance = env._oracle_path_distance(env.position)
    env._path_length_m = 0.0
    return bool(env._in_goal())


class ActionPreemptTests(unittest.TestCase):
    def test_stop_clears_go(self):
        packed = pack_action(0.3, go=1.0, stop=1.0)
        _, go, stop = unpack_action(packed)
        self.assertTrue(stop)
        self.assertFalse(go)
        self.assertEqual(packed.shape[0], ACTION_DIM)

    def test_turn_is_go0_stop0(self):
        packed = pack_action(1.2, go=0.0, stop=0.0)
        _, go, stop = unpack_action(packed)
        self.assertFalse(go)
        self.assertFalse(stop)


class FreezeTests(unittest.TestCase):
    def test_ppo_does_not_train_go_or_stop_or_encoder(self):
        policy = RecurrentActorCritic(OBS_DIM_V4, use_memory=False)
        set_ppo_trainable(policy, True)
        trainable = {n for n, p in policy.named_parameters() if p.requires_grad}
        frozen = {n for n, p in policy.named_parameters() if not p.requires_grad}
        self.assertTrue(any(n.startswith("actor_mu") for n in trainable))
        self.assertTrue(any(n.startswith("critic") for n in trainable))
        self.assertTrue(any(n.startswith("log_concentration") for n in trainable))
        self.assertTrue(any(n.startswith("actor_go") for n in frozen))
        self.assertTrue(any(n.startswith("actor_stop") for n in frozen))
        self.assertTrue(any(n.startswith("mimo_encoder") for n in frozen))
        self.assertTrue(any(n.startswith("ff_state") for n in frozen))
        for name in trainable:
            self.assertTrue(name.startswith(PPO_TRAINABLE_PREFIXES), name)


class ImitationMaskTests(unittest.TestCase):
    def test_heading_loss_ignores_stop_frames(self):
        torch.manual_seed(0)
        policy = RecurrentActorCritic(OBS_DIM_V4, use_memory=False)
        policy.eval()
        t = 4
        obs = torch.randn(t, OBS_DIM_V4)
        starts = torch.tensor([1.0, 0, 0, 0])
        theta = torch.zeros(t)
        go = torch.zeros(t)
        stop = torch.tensor([0.0, 0.0, 1.0, 1.0])
        weights = ILLossWeights(theta_on_stop=0.0, go=0.0, stop=0.0, theta=1.0)
        with torch.no_grad():
            _, h_a, _, _ = imitation_loss(policy, obs, theta, go, stop, starts, weights)
            theta_b = theta.clone()
            theta_b[2:] = 2.5
            _, h_b, _, _ = imitation_loss(policy, obs, theta_b, go, stop, starts, weights)
        self.assertAlmostEqual(float(h_a), float(h_b), places=5)


class EnvContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cfg = stage_config(EnvConfig(rf_only_reward=True, max_steps=40), STAGES_V5[0])
        cls.env = ADWANavigationEnv(cfg, seed=7)

    def test_obs_dim_and_no_legacy_lidar(self):
        obs = self.env.reset(split="train", seed=7)
        self.assertEqual(int(obs.shape[0]), FEATURE_DIM)
        self.assertEqual(FEATURE_DIM, OBS_DIM_V4)
        self.assertEqual(PREV_ACTION_DIM, 3)

    def test_expert_stop_iff_in_goal(self):
        self.env.reset(split="train", seed=11)
        packed = self.env.expert_action()
        _, go, stop = unpack_action(packed)
        self.assertEqual(bool(stop), bool(self.env._in_goal()))
        if stop:
            self.assertFalse(go)

    def test_rf_only_reward_has_no_geodesic_progress(self):
        self.env.reset(split="train", seed=13)
        old_geo = float(self.env._remaining_distance)
        heading = self.env._geodesic_heading_vec()
        theta = float(math.atan2(heading[1], heading[0]))
        _, r, _, info = self.env.step(pack_action(theta, go=1.0, stop=0.0))
        progress_m = (old_geo - float(self.env._remaining_distance)) * self.env.resolution_m
        # Geodesic term would be DISTANCE_REWARD_SCALE * progress_m.
        # RF-only R must not contain it. Slack is always present.
        self.assertLess(abs(DISTANCE_REWARD_SCALE * progress_m), 50.0)
        if abs(progress_m) > 0.05:
            # If geo progress is non-trivial, reward must not equal slack + geo.
            self.assertGreater(abs(float(r) - (SLACK_REWARD + progress_m)), 1e-6)
        self.assertIn("reached", info)

    def test_contract_matches_magnet_anderson(self):
        self.assertEqual(SUCCESS_REWARD, 10.0)
        self.assertEqual(SUCCESS, SUCCESS_REWARD)
        self.assertEqual(self.env.config.source_radius_m, GOAL_RADIUS_M)
        self.assertEqual(self.env.config.step_size_m, STEP_M)
        self.assertEqual(REPORT_SEEDS, (7, 11, 23, 29, 31))
        for stage in STAGES_V5:
            self.assertAlmostEqual(stage.bc_coef, 0.1)

    def test_walking_through_disc_is_not_success(self):
        self.env.reset(split="train", seed=17)
        self.assertTrue(_place_in_goal(self.env))
        _, _, done, info = self.env.step(
            pack_action(float(self.env.heading), go=0.0, stop=0.0))
        self.assertTrue(self.env._in_goal())
        self.assertFalse(info["reached"])
        self.assertFalse(done)

    def test_stop_in_goal_is_success(self):
        self.env.reset(split="train", seed=17)
        self.assertTrue(_place_in_goal(self.env))
        _, reward, done, info = self.env.step(
            pack_action(float(self.env.heading), go=0.0, stop=1.0))
        self.assertTrue(info["reached"])
        self.assertTrue(done)
        self.assertAlmostEqual(float(reward), SLACK_REWARD + SUCCESS_REWARD, places=5)

    def test_wrong_stop_is_fixed_miss(self):
        self.env.reset(split="train", seed=17)
        self.assertFalse(self.env._in_goal())
        _, reward, done, info = self.env.step(
            pack_action(float(self.env.heading), go=0.0, stop=1.0))
        self.assertFalse(info["reached"])
        self.assertTrue(done)
        self.assertAlmostEqual(float(reward), SLACK_REWARD - 0.5, places=5)

    def test_turn_does_not_add_path_length(self):
        self.env.reset(split="train", seed=19)
        heading = float(self.env.heading)
        _, _, _, info = self.env.step(pack_action(heading + 0.4, go=0.0, stop=0.0))
        self.assertAlmostEqual(float(info["path_m"]), 0.0, places=5)

    def test_forward_adds_realised_travel(self):
        self.env.reset(split="train", seed=19)
        vec = self.env._geodesic_heading_vec()
        theta = float(math.atan2(vec[1], vec[0]))
        _, _, _, info = self.env.step(pack_action(theta, go=1.0, stop=0.0))
        self.assertGreater(float(info["path_m"]), 0.05)
        self.assertLess(float(info["path_m"]), STEP_M + 1e-6)


class AndersonSplTests(unittest.TestCase):
    def test_optimal_is_one(self):
        self.assertAlmostEqual(spl_score(1, 5.0, 5.0), 1.0)

    def test_double_path_is_half(self):
        self.assertAlmostEqual(spl_score(1, 5.0, 10.0), 0.5)

    def test_shorter_than_geo_clips_at_one(self):
        self.assertAlmostEqual(spl_score(1, 5.0, 4.0), 1.0)

    def test_fail_is_zero(self):
        self.assertEqual(spl_score(0, 5.0, 5.0), 0.0)

    def test_legacy_radius_arg_is_ignored(self):
        self.assertAlmostEqual(spl_score(1, 5.0, 10.0, 1.0), 0.5)


if __name__ == "__main__":
    unittest.main()
