import json
import math
import runpy
from types import SimpleNamespace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from gym_pybullet_drones.envs.BaseAviary import BaseAviary
from gym_pybullet_drones.envs.ProjectAirSimMotorHoverAviary import (
    ProjectAirSimMotorHover3RAviary,
    ProjectAirSimMotorHoverAviary,
)
from gym_pybullet_drones.learning import motor_evaluate, motor_train
from gym_pybullet_drones.learning.motor_train import (
    ACTION_STD_DECAY_FREQ_TIMESTEPS,
    ACTION_STD_DECAY_RATE,
    ACTION_STD_INIT,
    ACTION_CORRELATION,
    CHECKPOINT_SCHEMA_VERSION,
    EPS_CLIP,
    K_EPOCHS,
    LR_ACTOR,
    MONITOR_EVERY_EPISODES,
    MONITOR_ROLLING_WINDOW,
    RECORD_EVERY_EPISODES,
    MIN_ACTION_STD,
    MOTOR_LOG_FIELDS,
    STEPS_PER_EPISODE,
    UPDATE_TIMESTEP,
    build_checkpoint_metadata,
    make_agent,
    metadata_path_for,
    parse_args,
    save_checkpoint_with_metadata,
    should_record_episode,
    summarize_motor_logs,
    validate_resume_checkpoint,
    verify_checkpoint,
)
from gym_pybullet_drones.motor_transfer import (
    DEFAULT_TASK_CONTRACT,
    MotorCurriculum,
    RewardConfig,
    SuccessTracker,
    action_to_signal,
    load_motor_calibration,
    ned_to_pybullet,
    pybullet_to_ned,
)


class MotorTransferTests(unittest.TestCase):
    def test_gui_recording_restarts_after_reset_in_the_same_directory(self):
        env = object.__new__(BaseAviary)
        env.RECORD = True
        env.GUI = True
        env.CLIENT = 7
        with TemporaryDirectory() as temp_dir:
            env.OUTPUT_FOLDER = temp_dir
            with patch(
                "gym_pybullet_drones.envs.BaseAviary.p.startStateLogging",
                side_effect=[123, 124],
            ) as start_logging, patch(
                "gym_pybullet_drones.envs.BaseAviary.p.stopStateLogging"
            ) as stop_logging:
                env._startVideoRecording()
                env._stopVideoRecording()
                env._startVideoRecording()

            first_path = Path(start_logging.call_args_list[0].kwargs["fileName"])
            second_path = Path(start_logging.call_args_list[1].kwargs["fileName"])
            self.assertEqual(start_logging.call_count, 2)
            self.assertEqual(first_path.parent, second_path.parent)
            self.assertEqual(first_path.name, "segment_000000.mp4")
            self.assertEqual(second_path.name, "segment_000001.mp4")
            self.assertEqual(env.VIDEO_ID, 124)
            stop_logging.assert_called_once_with(123, physicsClientId=7)
            with patch.object(env, "_mergeVideoRecording") as merge, patch(
                "gym_pybullet_drones.envs.BaseAviary.p.stopStateLogging"
            ) as final_stop, patch(
                "gym_pybullet_drones.envs.BaseAviary.p.disconnect"
            ):
                env.close()
            final_stop.assert_called_once_with(124, physicsClientId=7)
            merge.assert_called_once_with()

    def test_gui_recording_merges_segments_into_one_output(self):
        env = object.__new__(BaseAviary)
        env.RECORD = False
        env.GUI = True
        with TemporaryDirectory() as temp_dir:
            env.VIDEO_FOLDER = temp_dir
            env.VIDEO_PATHS = [
                str(Path(temp_dir) / "segment_000000.mp4"),
                str(Path(temp_dir) / "segment_000001.mp4"),
            ]
            for path in env.VIDEO_PATHS:
                Path(path).write_bytes(b"video")

            def create_output(command, **kwargs):
                Path(kwargs["cwd"], command[-1]).write_bytes(b"merged")

            with patch(
                "gym_pybullet_drones.envs.BaseAviary.subprocess.run",
                side_effect=create_output,
            ) as run:
                env._mergeVideoRecording()

            run.assert_called_once()
            self.assertTrue((Path(temp_dir) / "output.mp4").is_file())
            self.assertFalse((Path(temp_dir) / "segments.txt").exists())
            self.assertFalse(any(Path(path).exists() for path in env.VIDEO_PATHS))

    def test_cli_enables_native_pybullet_recording(self):
        with patch(
            "sys.argv",
            ["motor_train", "--gui", "--record", "--record-every", "25"],
        ):
            args = parse_args()

        self.assertTrue(args.gui)
        self.assertTrue(args.record)
        self.assertEqual(args.record_every, 25)

    def test_motor_training_records_only_each_configured_episode(self):
        self.assertEqual(RECORD_EVERY_EPISODES, 50)
        self.assertFalse(should_record_episode(49, 50))
        self.assertTrue(should_record_episode(50, 50))
        self.assertFalse(should_record_episode(51, 50))
        self.assertTrue(should_record_episode(100, 50))

    def test_pybullet_motor_profile_matches_projectairsim_training(self):
        self.assertEqual(ACTION_STD_INIT, 0.6)
        self.assertEqual(ACTION_CORRELATION, 0.20)
        agent = make_agent()
        self.assertEqual(agent.policy.action_correlation, 0.20)
        self.assertEqual(agent.policy_old.action_correlation, 0.20)
        self.assertEqual(ACTION_STD_DECAY_RATE, 0.10)
        self.assertEqual(ACTION_STD_DECAY_FREQ_TIMESTEPS, 250_000)
        self.assertEqual(MIN_ACTION_STD, 0.1)
        self.assertEqual(UPDATE_TIMESTEP, 2_000)
        self.assertEqual(STEPS_PER_EPISODE, 750)
        self.assertEqual(K_EPOCHS, 80)
        self.assertEqual(EPS_CLIP, 0.2)
        self.assertEqual(LR_ACTOR, 3e-4)
        self.assertEqual(agent.optimizer.param_groups[0]["lr"], 3e-4)
        self.assertEqual(agent.optimizer.param_groups[1]["lr"], 3e-4)
        self.assertIsNone(agent.target_kl)
        self.assertEqual(MONITOR_EVERY_EPISODES, 10)
        self.assertEqual(MONITOR_ROLLING_WINDOW, 20)

    def test_pybullet_curriculum_accepts_the_relaxed_takeoff_thresholds(self):
        curriculum = motor_train.make_training_curriculum(seed=7)
        shared = MotorCurriculum(seed=7)
        for stage in curriculum.stages:
            with self.subTest(stage=stage.name):
                self.assertEqual(stage.min_evaluation_episodes, 10)
                self.assertEqual(stage.min_survival_rate, 0.80)
                self.assertEqual(stage.min_success_rate, 0.70)
                self.assertEqual(stage.max_attitude_rmse_rad, math.radians(15.0))
                expected_rmse = 1.10 if stage.name == "takeoff" else 0.35
                self.assertEqual(stage.max_position_rmse_m, expected_rmse)
        for episode in range(10):
            metrics = {
                "survived": episode < 8,
                "success": episode < 7,
                "position_errors_m": np.array([1.10]),
                "attitude_errors_rad": np.array([math.radians(15.0)]),
            }
            curriculum.record_episode(**metrics)
            shared.record_episode(**metrics)
            self.assertEqual(curriculum.can_advance(), episode == 9)
        self.assertFalse(shared.can_advance())
        self.assertTrue(curriculum.advance_if_ready())
        self.assertEqual(curriculum.current_stage.max_position_rmse_m, 0.35)

    def test_frame_transform_is_involutive(self):
        vector = np.array([1.0, -2.0, 3.0])
        np.testing.assert_array_equal(
            pybullet_to_ned(ned_to_pybullet(vector)), vector
        )

    def test_action_mapping_matches_projectairsim_calibration(self):
        calibration = load_motor_calibration()
        hover = calibration["hover_control_signal"]
        scale = 0.05
        signal = action_to_signal(np.array([-1.0, 0.0, 1.0, 0.5]), hover)
        np.testing.assert_allclose(
            signal,
            [hover - scale, hover, hover + scale, hover + 0.5 * scale],
        )

    def test_fixed_scale_requires_hover_signal_headroom(self):
        for hover in (0.049, 0.951):
            with self.subTest(hover=hover):
                with self.assertRaisesRegex(ValueError, "Effective hover signal"):
                    action_to_signal(np.zeros(4), hover)

    def test_motor_log_summary_keeps_fl_fr_rl_rr_columns(self):
        actions = [np.zeros(4), np.array([0.2, 0.4, 0.6, 0.8])]
        signals = [np.full(4, 0.5), np.array([0.6, 0.7, 0.8, 0.9])]
        summary = summarize_motor_logs(actions, signals)

        self.assertEqual(tuple(summary), MOTOR_LOG_FIELDS)
        self.assertAlmostEqual(summary["applied_action_mean_fl"], 0.1)
        self.assertAlmostEqual(summary["applied_action_std_rr"], 0.4)
        self.assertAlmostEqual(summary["motor_signal_mean_rl"], 0.65)

    def test_checkpoint_sidecar_is_projectairsim_compatible(self):
        calibration = load_motor_calibration()
        env = SimpleNamespace(
            max_rpm=calibration["max_rpm"],
            hover_rpm=calibration["hover_rpm"],
            hover_control_signal=calibration["hover_control_signal"],
            task_contract=DEFAULT_TASK_CONTRACT,
            reward_config=RewardConfig(),
            REWARD_VERSION=ProjectAirSimMotorHoverAviary.REWARD_VERSION,
            dt=0.02,
            PYB_FREQ=240,
            CTRL_FREQ=50,
            MOTOR_TIME_CONSTANT_SECONDS=0.005,
        )
        curriculum = MotorCurriculum(initial_stage=1, seed=7)
        with TemporaryDirectory() as temp_dir:
            checkpoint = Path(temp_dir) / "policy.pth"
            agent = make_agent()
            metadata = build_checkpoint_metadata(
                env, curriculum, run_id="test", episode=0, timestep=0
            )
            save_checkpoint_with_metadata(agent, checkpoint, metadata)

            validated = validate_resume_checkpoint(checkpoint)
            verified = verify_checkpoint(checkpoint)
            sidecar = metadata_path_for(checkpoint)
            version_3r = ProjectAirSimMotorHover3RAviary.REWARD_VERSION
            with self.assertRaisesRegex(ValueError, "reward_version"):
                verify_checkpoint(checkpoint, reward_version=version_3r)
            env.REWARD_VERSION = version_3r
            metadata_3r = build_checkpoint_metadata(
                env, curriculum, run_id="test_3r", episode=0, timestep=0
            )
            self.assertNotIn("approach_weight", metadata_3r["reward_weights"])
            sidecar.write_text(json.dumps(metadata_3r), encoding="utf-8")
            verified_3r = verify_checkpoint(checkpoint, reward_version=version_3r)
            self.assertEqual(verified_3r["reward_version"], version_3r)
            with self.assertRaisesRegex(ValueError, "reward_version"):
                validate_resume_checkpoint(checkpoint)
            sidecar.write_text(
                json.dumps({**metadata, "policy_distribution": "tanh_squashed_gaussian"}),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "policy_distribution"):
                verify_checkpoint(checkpoint)
            with self.assertRaisesRegex(ValueError, "policy_distribution"):
                validate_resume_checkpoint(checkpoint)
            metadata["reward_version"] = 7
            metadata["reward_weights"]["attitude_weight"] = 0.10
            metadata_path_for(checkpoint).write_text(
                json.dumps(metadata), encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "reward_version"):
                validate_resume_checkpoint(checkpoint)
            report = self.run_mocked_pybullet_evaluation(checkpoint, Path(temp_dir))

        self.assertEqual(CHECKPOINT_SCHEMA_VERSION, 9)
        self.assertEqual(validated["schema_version"], 9)
        self.assertEqual(validated["action_mapping_version"], 5)
        self.assertEqual(validated["reward_version"], 10)
        self.assertEqual(validated["reward_weights"]["attitude_weight"], 0.15)
        self.assertEqual(validated["ppo_config"]["action_correlation"], 0.20)
        self.assertEqual(verified["training_simulator"], "gym-pybullet-drones")
        self.assertEqual(validated["policy_distribution"], "mean_tanh_gaussian")
        self.assertEqual(report["policy_distribution"], "mean_tanh_gaussian")
        self.assertEqual(report["training_reward_version"], 7)
        self.assertEqual(report["evaluation_reward_version"], 10)
        self.assertEqual(report["stage"], "short_reaching")
        self.assertEqual(report["summary"]["success_rate"], 0.5)
        self.assertEqual(report["summary"]["survival_rate"], 1.0)
        self.assertEqual(report["summary"]["position_rmse_m"], 0.25)
        self.assertEqual(report["summary"]["termination_counts"], {"success": 1, "timeout": 1})
        self.assertEqual([row["seed"] for row in report["episodes"]], [42, 43])

    def test_training_clips_only_the_action_passed_to_environment(self):
        agent = make_agent()
        raw = torch.tensor([-1.5, 0.4, 2.0, 0.0], device=next(agent.policy.parameters()).device)
        observation = np.zeros(13, dtype=np.float32)
        clipped = np.array([-1.0, 0.4, 1.0, 0.0], dtype=np.float32)
        with (
            TemporaryDirectory() as temp_dir,
            patch.object(motor_train, "ProjectAirSimMotorHoverAviary") as make_env,
            patch.object(motor_train, "make_agent", return_value=agent),
            patch.object(motor_train, "build_checkpoint_metadata", return_value={}),
            patch.object(torch.distributions.MultivariateNormal, "sample", return_value=raw),
            patch.object(agent, "update") as update,
        ):
            env = make_env.return_value
            env.task_contract = DEFAULT_TASK_CONTRACT
            env.reset.return_value = observation, {}
            env.step.return_value = observation, 0.1, False, False, {
                "applied_action": clipped, "motor_signal": np.full(4, 0.64),
            }
            with (
                patch.object(motor_train, "LOG_ROOT", Path(temp_dir) / "logs"),
                patch.object(motor_train, "CHECKPOINT_ROOT", Path(temp_dir) / "checkpoints"),
            ):
                motor_train.train(max_timesteps=1, monitor_enabled=False)
        update.assert_called_once()
        np.testing.assert_array_equal(env.step.call_args.args[0], clipped)
        torch.testing.assert_close(agent.buffer.actions[0], raw)

    def test_deterministic_action_returns_nonzero_mean_directly(self):
        agent = make_agent()
        with torch.no_grad():
            agent.policy_old.actor[-2].bias.fill_(1.0)
        action = motor_train.deterministic_action(agent, np.zeros(13, dtype=np.float32))
        np.testing.assert_allclose(action, np.full(4, np.tanh(1.0)), rtol=1e-6)

    def run_mocked_pybullet_evaluation(self, checkpoint: Path, directory: Path) -> dict:
        output = directory / "evaluation.json"
        observation = np.zeros(13, dtype=np.float32)
        argv = [
            "test_motor.py", "--checkpoint", str(checkpoint),
            "--episodes", "2", "--speed", "0.25", "--output", str(output),
        ]
        with (
            patch.object(motor_evaluate, "ProjectAirSimMotorHoverAviary") as make_env,
            patch.object(motor_evaluate, "perf_counter", return_value=0.0),
            patch.object(motor_evaluate, "sleep") as sleep,
            patch("sys.argv", argv),
            patch("builtins.print"),
        ):
            make_env.REWARD_VERSION = ProjectAirSimMotorHoverAviary.REWARD_VERSION
            env = make_env.return_value
            env.dt = 0.02
            env.reset.return_value = observation, {}

            def step(action):
                np.testing.assert_array_equal(action, np.zeros(4))
                success = env.step.call_count == 1
                curriculum = make_env.call_args.kwargs["curriculum"]
                curriculum.record_episode(
                    survived=True, success=success,
                    position_errors_m=np.array([0.25]),
                    attitude_errors_rad=np.array([0.0]),
                )
                return observation, 0.6, success, not success, {
                    "is_success": success,
                    "curriculum_result": {"survived": True},
                    "termination_reason": "success" if success else "timeout",
                    "reward_terms": {"position_error_m": 0.25, "attitude_error_rad": 0.0},
                }

            env.step.side_effect = step
            script = Path(__file__).resolve().parents[1] / "test_motor.py"
            runpy.run_path(str(script), run_name="__main__")
            self.assertTrue(make_env.call_args.kwargs["gui"])
            self.assertEqual(len(make_env.call_args.kwargs["curriculum"].stages), 1)
            self.assertEqual(sleep.call_count, 2)
            sleep.assert_called_with(0.08)
            self.assertEqual(env.render.call_count, 2)
            env.close.assert_called_once_with()
        return json.loads(output.read_text(encoding="utf-8"))

    def test_pybullet_high_velocity_continues_episode_without_marking_success(self):
        env = object.__new__(ProjectAirSimMotorHoverAviary)
        env.goal_position_ned = np.array([0.0, 0.0, -2.0])
        env.task_contract = DEFAULT_TASK_CONTRACT
        env.success_tracker = SuccessTracker(env.task_contract, dt=0.01)
        env.takeoff_hold_tracker = None
        env._observation = np.zeros(13, dtype=np.float32)
        env._observation[:3] = env.goal_position_ned
        env._observation[6] = 6.0
        env._termination_reason = None
        env.DRONE_IDS, env.PLANE_ID, env.CLIENT = [1], 0, 1
        with patch(
            "gym_pybullet_drones.envs.ProjectAirSimMotorHoverAviary.p.getContactPoints",
            return_value=[],
        ):
            env._check_failure()
            env._update_success()

        self.assertFalse(env._computeTerminated())
        self.assertFalse(env._last_status.sustaining)

    def test_pybullet_reward_uses_physical_state_and_previous_distance(self):
        env = object.__new__(ProjectAirSimMotorHoverAviary)
        env.reward_config = RewardConfig()
        env.task_contract = DEFAULT_TASK_CONTRACT
        env.goal_position_ned = np.array([0.0, 0.0, -2.0])
        env._previous_position_error_m = 1.0
        env._observation = np.zeros(13)
        env._observation[12] = 2.0
        env._crashed = False
        env._episode_position_errors = []
        env._episode_attitude_errors = []
        env.current_motor_signal = np.full(4, 0.5)
        state = np.zeros(20)
        state[:3] = [0.25, 0.0, 2.0]
        state[7:10] = [0.2, -0.1, 0.4]

        with (
            patch.object(env, "_getDroneStateVector", return_value=state),
            patch.object(env, "_check_failure"),
            patch.object(env, "_update_success"),
        ):
            total = env._computeReward()
            self.assertAlmostEqual(total, 0.5 + 1.5 + 0.1 - 0.105)
            self.assertAlmostEqual(env.last_reward_terms["attitude"], -0.105)
            self.assertEqual(env.last_reward_terms["position"], 0.5)
            self.assertEqual(env.last_reward_terms["approach"], 1.5)
            self.assertEqual(env._previous_position_error_m, 0.25)
            env._computeReward()
            self.assertEqual(env.last_reward_terms["approach"], 0.0)

        env_3r = object.__new__(ProjectAirSimMotorHover3RAviary)
        env_3r.__dict__.update(env.__dict__)
        env_3r._previous_position_error_m = 1.0
        with (
            patch.object(env_3r, "_getDroneStateVector", return_value=state),
            patch.object(env_3r, "_check_failure"),
            patch.object(env_3r, "_update_success"),
        ):
            total_3r = env_3r._computeReward()

        self.assertAlmostEqual(total_3r, total - 1.5)
        self.assertNotIn("approach", env_3r.last_reward_terms)
        for term in ("position", "attitude", "survival"):
            self.assertEqual(env_3r.last_reward_terms[term], env.last_reward_terms[term])


if __name__ == "__main__":
    unittest.main()

