import numpy as np
import unittest
from pathlib import Path
import xml.etree.ElementTree as ET

from gym_pybullet_drones.envs.ProjectAirSimMotorHoverAviary import (
    ProjectAirSimMotorHoverAviary,
)
from gym_pybullet_drones.motor_transfer import MotorCurriculum


class ProjectAirSimMotorEnvTests(unittest.TestCase):
    def setUp(self):
        self.env = ProjectAirSimMotorHoverAviary()

    def tearDown(self):
        self.env.close()

    def test_reset_and_step_follow_motor_contract(self):
        observation, info = self.env.reset(seed=3)
        self.assertEqual(observation.shape, (13,))
        self.assertEqual(self.env.action_space.shape, (4,))
        self.assertTrue(self.env.observation_space.contains(observation))
        np.testing.assert_allclose(observation[:3], [0.0, 0.0, -2.0], atol=1e-6)
        self.assertEqual(self.env.PYB_FREQ, 240)
        self.assertEqual(self.env.CTRL_FREQ, 50)
        self.assertAlmostEqual(info["control_dt_seconds"], 0.02)

        next_observation, reward, terminated, truncated, info = self.env.step(
            np.zeros(4, dtype=np.float32)
        )

        self.assertEqual(next_observation.shape, (13,))
        self.assertTrue(np.isfinite(reward))
        self.assertFalse(terminated)
        self.assertFalse(truncated)
        self.assertEqual(self.env.step_counter, 4)
        self.assertEqual(info["motor_rpm"].shape, (4,))
        self.assertTrue(np.all(info["motor_rpm"] > 0.0))

    def test_visual_uses_scaled_cf2_quadcopter_mesh(self):
        urdf_path = (
            Path(__file__).resolve().parents[1]
            / "gym_pybullet_drones" / "assets" / "projectairsim_motor.urdf"
        )
        root = ET.parse(urdf_path).getroot()
        mesh = root.find("./link[@name='base_link']/visual/geometry/mesh")
        self.assertIsNotNone(mesh)
        self.assertEqual(mesh.attrib["filename"], "./cf2.dae")
        np.testing.assert_allclose(
            np.fromstring(mesh.attrib["scale"], sep=" "),
            [0.253 / 0.028] * 3,
            rtol=1e-6,
        )
        self.assertEqual(
            root.find("./link[@name='base_link']/inertial/mass").attrib["value"],
            "1.22",
        )

    def test_takeoff_stage_uses_exact_reach_and_hold_endpoints(self):
        env = ProjectAirSimMotorHoverAviary(
            curriculum=MotorCurriculum(initial_stage=0, seed=7)
        )
        try:
            observation, info = env.reset(seed=7)
            np.testing.assert_allclose(observation[:3], [0.0, 0.0, -0.5])
            np.testing.assert_allclose(
                info["curriculum"]["goal_position_m"], [0.0, 0.0, -2.0]
            )
        finally:
            env.close()

    def test_invalid_action_is_rejected(self):
        self.env.reset(seed=4)
        with self.assertRaisesRegex(ValueError, r"\[-1, 1\]"):
            self.env.step(np.array([1.1, 0.0, 0.0, 0.0], dtype=np.float32))

    def test_clipped_gaussian_sample_reaches_motor_boundary(self):
        self.env.reset(seed=4)
        raw = np.array([-1.5, 0.0, 1.7, 0.25], dtype=np.float32)
        action = np.clip(raw, -1.0, 1.0)
        _, _, _, _, info = self.env.step(action)
        np.testing.assert_array_equal(info["requested_action"], action)
        np.testing.assert_allclose(
            info["motor_signal"],
            self.env.hover_control_signal + 0.05 * action,
            rtol=1e-7,
        )

    def test_fractional_substeps_keep_one_second_at_240_ticks(self):
        self.env.reset(seed=5)
        ticks = []
        for _ in range(50):
            before = self.env.step_counter
            self.env.step(np.zeros(4, dtype=np.float32))
            ticks.append(self.env.step_counter - before)
        self.assertEqual(ticks, [4, 5, 5, 5, 5] * 10)
        self.assertEqual(self.env.step_counter, 240)
        self.env.reset(seed=5)
        self.assertEqual(self.env._physics_steps_for_control(), 4)

    def test_timeout_is_reported_separately_from_failure(self):
        self.env.reset(seed=5)
        last_control_boundary = round(
            self.env.task_contract.motor_episode_seconds * self.env.CTRL_FREQ
        ) - 1
        self.env.step_counter = last_control_boundary * self.env.PYB_FREQ // self.env.CTRL_FREQ
        self.assertTrue(self.env._computeTruncated())
        self.assertEqual(self.env._computeInfo()["termination_reason"], "timeout")

    def test_rotor_order_matches_fl_fr_rl_rr_moments(self):
        expected_signs = np.array([
            [1, 1, 1],
            [-1, 1, -1],
            [1, -1, -1],
            [-1, -1, 1],
        ])
        measured_signs = []
        for rotor in range(4):
            self.env.reset(seed=10 + rotor)
            action = np.zeros(4, dtype=np.float32)
            action[rotor] = 0.2
            observation, *_ = self.env.step(action)
            measured_signs.append(np.sign(observation[9:12]).astype(int))
        np.testing.assert_array_equal(measured_signs, expected_signs)

    def test_open_loop_hover_reaches_shared_success_contract(self):
        start, _ = self.env.reset(seed=20)
        observation = start
        terminated = truncated = False
        info = {}
        for _ in range(100):
            observation, _, terminated, truncated, info = self.env.step(
                np.zeros(4, dtype=np.float32)
            )
            if terminated or truncated:
                break
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertEqual(info["termination_reason"], "success")
        self.assertLess(abs(float(observation[2] - start[2])), 0.1)
        self.assertLess(float(np.linalg.norm(observation[6:9])), 0.08)


if __name__ == "__main__":
    unittest.main()

