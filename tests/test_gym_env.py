"""Interface checks for the optional Gymnasium adapter."""

from importlib.util import find_spec
import unittest

import numpy as np

from palletizer.planning import PalletSpec
from palletizer.scenario import Box, Environment, Scenario, Truck

if find_spec("gymnasium") is not None:
    from gymnasium.error import ResetNeeded
    from gymnasium.utils.env_checker import check_env

    from palletizer.gym_env import PalletizingEnv


def scenario(future_boxes=()):
    env = Environment(
        duration_s=20, belt_speed_mm_s=100, belt_width_mm=500,
        visible_start_mm=0, pick_start_mm=0, pick_end_mm=500,
        pick_time_s=1, place_time_s=1, replacement_time_s=2,
        buffer_capacity=1, pallet=PalletSpec(300, 300, 60),
    )
    return Scenario(
        boxes=(Box("B1", 0, 100, 80, 60, 100, 0), *future_boxes),
        trucks=(Truck("T1", 0, 10, 1), Truck("T2", 12, 21, 2)),
        environment=env,
    )


@unittest.skipUnless(find_spec("gymnasium") is not None, "optional gymnasium dependency")
class GymEnvironmentTests(unittest.TestCase):
    def test_gym_contract(self):
        check_env(PalletizingEnv(scenario()), skip_render_check=True)

    def test_public_schedule_and_no_future_boxes(self):
        initial, _ = PalletizingEnv(scenario()).reset()
        future = (Box("B2", 10, 150, 90, 60, 200, 15),)
        obs, _ = PalletizingEnv(scenario(future)).reset()
        for name in initial:
            np.testing.assert_array_equal(initial[name], obs[name])
        self.assertEqual(obs["belt"][:, 0].sum(), 1)
        self.assertEqual(obs["trucks"][:, 0].sum(), 2)
        np.testing.assert_allclose(obs["trucks"][1], [1, 0.6, 1.05, 2, 2])

    def test_action_mask_and_rewards_for_buffer_place_and_release(self):
        env = PalletizingEnv(scenario())
        obs, _ = env.reset()
        np.testing.assert_array_equal(obs["actions"][:, 0].astype(bool), env.action_masks())
        self.assertTrue(obs["actions"][0, 1])

        buffer_action, = np.flatnonzero(obs["actions"][:, 4])
        obs, reward, terminated, truncated, info = env.step(int(buffer_action))
        self.assertEqual(reward, 0)
        self.assertEqual(obs["buffer"][:, 0].sum(), 1)
        self.assertEqual(info["completed_boxes"], 0)

        placement_action = np.flatnonzero(obs["actions"][:, 3])[0]
        obs, reward, terminated, truncated, info = env.step(int(placement_action))
        self.assertEqual(reward, 1)
        self.assertEqual(obs["buffer"][:, 0].sum(), 0)
        self.assertEqual(info["completed_boxes"], 1)
        self.assertFalse(terminated or truncated)

        release_action, = np.flatnonzero(obs["actions"][:, 2])
        obs, reward, _, _, info = env.step(int(release_action))
        self.assertEqual(reward, 0)
        self.assertEqual(info["completed_boxes"], 1)
        self.assertEqual(obs["trucks"][0, 4], 0)

    def test_invalid_padded_action_waits_and_reset_restores_initial_state(self):
        env = PalletizingEnv(scenario())
        initial, _ = env.reset()
        invalid = int(np.flatnonzero(~env.action_masks())[0])
        _, reward, terminated, truncated, info = env.step(invalid)
        self.assertEqual(reward, 0)
        self.assertTrue(info["invalid_action"])
        for _ in range(20):
            if terminated:
                break
            _, _, terminated, truncated, info = env.step(0)
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertEqual(info["completed_boxes"], 0)
        self.assertFalse(env.action_masks().any())
        with self.assertRaises(ResetNeeded):
            env.step(0)
        reset, _ = env.reset()
        for name in initial:
            np.testing.assert_array_equal(initial[name], reset[name])

    def test_action_and_schedule_limits_fail_instead_of_hiding_entries(self):
        with self.assertRaisesRegex(ValueError, "max_actions"):
            PalletizingEnv(scenario(), max_actions=1).reset()
        with self.assertRaisesRegex(ValueError, "max_trucks"):
            PalletizingEnv(scenario(), max_trucks=1)
