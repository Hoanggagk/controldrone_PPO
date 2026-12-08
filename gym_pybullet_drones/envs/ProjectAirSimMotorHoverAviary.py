"""PyBullet hover environment with the ProjectAirSim motor-policy contract."""

from __future__ import annotations

from collections import deque
from dataclasses import replace
import math
from typing import Any

import numpy as np
import pybullet as p
from gymnasium import spaces

from gym_pybullet_drones.envs.BaseRLAviary import BaseRLAviary
from gym_pybullet_drones.motor_transfer import (
    DEFAULT_TASK_CONTRACT,
    MotorCurriculum,
    OBSERVATION_LAYOUT,
    REWARD_VERSION as MOTOR_REWARD_VERSION,
    RewardConfig,
    SuccessTracker,
    TaskContract,
    action_to_signal,
    load_motor_calibration,
    ned_to_pybullet,
    ppo_4r_terms,
    pybullet_to_ned,
)
from gym_pybullet_drones.utils.enums import (
    ActionType,
    DroneModel,
    ObservationType,
    Physics,
)


class ProjectAirSimMotorHoverAviary(BaseRLAviary):
    """Train the 13D, four-motor policy used by ProjectAirSim."""

    REWARD_VERSION = MOTOR_REWARD_VERSION
    INCLUDE_APPROACH_REWARD = True
    _ALLOW_FRACTIONAL_CONTROL_STEPS = True
    DEFAULT_CONTROL_FREQUENCY_HZ = 50
    DEFAULT_PHYSICS_FREQUENCY_HZ = 240
    TAKEOFF_CURRICULUM_HOLD_SECONDS = 2.0
    MOTOR_TIME_CONSTANT_SECONDS = 0.005
    ROTOR_YAW_SIGNS = np.array([-1.0, 1.0, 1.0, -1.0])

    def __init__(
        self,
        *,
        pyb_freq: int = DEFAULT_PHYSICS_FREQUENCY_HZ,
        ctrl_freq: int = DEFAULT_CONTROL_FREQUENCY_HZ,
        gui: bool = False,
        record: bool = False,
        curriculum: MotorCurriculum | None = None,
        task_contract: TaskContract = DEFAULT_TASK_CONTRACT,
        reward_config: RewardConfig | None = None,
        use_takeoff_curriculum_hold: bool = False,
    ) -> None:
        task_contract.validate()
        self.task_contract = task_contract
        self.reward_config = reward_config or RewardConfig()
        self.reward_config.validate()
        self.curriculum = curriculum
        self.dt = 1.0 / ctrl_freq
        self.goal_position_ned = np.asarray(task_contract.goal_position_m, dtype=np.float64)

        calibration = load_motor_calibration()
        self.max_rpm = float(calibration["max_rpm"])
        self.hover_rpm = float(calibration["hover_rpm"])
        self.hover_control_signal = float(calibration["hover_control_signal"])
        self.current_rpm = np.zeros(4, dtype=np.float64)
        self.current_motor_signal = np.zeros(4, dtype=np.float64)
        self.previous_motor_signal = np.zeros(4, dtype=np.float64)
        self.requested_action = np.zeros(4, dtype=np.float64)
        self.applied_action = np.zeros(4, dtype=np.float64)
        self._action_delay_queue: deque[np.ndarray] = deque()

        self.episode_conditions = None
        self.sensor_noise_std = 0.0
        self.hover_signal_bias = 0.0
        self.action_delay_steps = 0
        self.mass_scale = 1.0
        self.thrust_scale = 1.0
        self.motor_time_constant_scale = 1.0
        self.disturbance_force_ned = np.zeros(3, dtype=np.float64)

        self._observation: np.ndarray | None = None
        self._previous_position_error_m: float | None = None
        self._last_status = None
        self._takeoff_hold_status = None
        self._termination_reason: str | None = None
        self._crashed = False
        self._episode_position_errors: list[float] = []
        self._episode_attitude_errors: list[float] = []
        self._episode_recorded = False
        self.last_reward_terms: dict[str, float] = {}

        initial_ned = self.goal_position_ned.copy()
        super().__init__(
            drone_model=DroneModel.PROJECTAIRSIM,
            num_drones=1,
            initial_xyzs=ned_to_pybullet(initial_ned).reshape(1, 3),
            initial_rpys=np.zeros((1, 3), dtype=np.float64),
            physics=Physics.PYB,
            pyb_freq=pyb_freq,
            ctrl_freq=ctrl_freq,
            gui=gui,
            record=record,
            obs=ObservationType.KIN,
            act=ActionType.RPM,
        )
        if not math.isclose(self.MAX_RPM, self.max_rpm, rel_tol=1e-6):
            raise ValueError("URDF MAX_RPM does not match motor calibration")
        if not math.isclose(self.HOVER_RPM, self.hover_rpm, rel_tol=1e-6):
            raise ValueError("URDF HOVER_RPM does not match motor calibration")
        self.success_tracker = SuccessTracker(task_contract, dt=self.dt)
        self.takeoff_hold_tracker = (
            SuccessTracker(
                replace(task_contract, hover_yaw_tolerance_rad=math.radians(30.0)),
                dt=self.dt,
                required_sustained_seconds=self.TAKEOFF_CURRICULUM_HOLD_SECONDS,
                require_motion_stability=False,
            )
            if use_takeoff_curriculum_hold else None
        )

    def _actionSpace(self) -> spaces.Box:
        return spaces.Box(-1.0, 1.0, shape=(4,), dtype=np.float32)

    def _observationSpace(self) -> spaces.Box:
        return spaces.Box(-np.inf, np.inf, shape=(len(OBSERVATION_LAYOUT),), dtype=np.float32)

    def _build_observation(self) -> np.ndarray:
        state = self._getDroneStateVector(0)
        position = pybullet_to_ned(state[0:3])
        rpy = pybullet_to_ned(state[7:10])
        velocity = pybullet_to_ned(state[10:13])
        angular_velocity = pybullet_to_ned(state[13:16])
        distance = np.linalg.norm(position - self.goal_position_ned)
        observation = np.concatenate(
            (position, rpy, velocity, angular_velocity, [distance])
        ).astype(np.float32)
        if self.sensor_noise_std > 0.0:
            observation += self.np_random.normal(
                0.0, self.sensor_noise_std, size=observation.shape
            ).astype(np.float32)
        return observation

    def _computeObs(self) -> np.ndarray:
        self._observation = self._build_observation()
        return self._observation.copy()

    def _physics_steps_for_control(self) -> int:
        # Physics ticks at control boundary k are floor(k * PYB_FREQ / CTRL_FREQ).
        control_step = (self.step_counter * self.CTRL_FREQ + self.PYB_FREQ - 1) // self.PYB_FREQ
        next_tick = (control_step + 1) * self.PYB_FREQ // self.CTRL_FREQ
        return next_tick - self.step_counter

    def _preprocessAction(self, action: np.ndarray) -> np.ndarray:
        action_array = np.asarray(action, dtype=np.float64)
        if action_array.shape == (1, 4):
            action_array = action_array[0]
        self.requested_action = action_array.copy()
        action_to_signal(action_array, self.hover_control_signal)

        if self.action_delay_steps:
            self._action_delay_queue.append(action_array.copy())
            applied_action = self._action_delay_queue.popleft()
        else:
            applied_action = action_array
        self.applied_action = applied_action.copy()

        effective_hover = self.hover_control_signal + self.hover_signal_bias
        target_signal = action_to_signal(applied_action, effective_hover)
        target_rpm = self.max_rpm * np.sqrt(target_signal)
        tau = self.MOTOR_TIME_CONSTANT_SECONDS * self.motor_time_constant_scale
        interval = self._physics_steps_for_control() * self.PYB_TIMESTEP
        alpha = 1.0 - math.exp(-interval / tau)
        # shortcut: update lag once per control step; move it into each physics
        # substep if open-loop identification shows a material mismatch.
        self.current_rpm += alpha * (target_rpm - self.current_rpm)
        self.previous_motor_signal = self.current_motor_signal.copy()
        self.current_motor_signal = target_signal
        return self.current_rpm.reshape(1, 4)

    def _physics(self, rpm: np.ndarray, nth_drone: int) -> None:
        forces = np.square(np.asarray(rpm, dtype=np.float64)) * self.KF * self.thrust_scale
        yaw_torque = float(
            np.sum(np.square(rpm) * self.KM * self.thrust_scale * self.ROTOR_YAW_SIGNS)
        )
        for rotor_index, force in enumerate(forces):
            p.applyExternalForce(
                self.DRONE_IDS[nth_drone], rotor_index, [0.0, 0.0, float(force)],
                [0.0, 0.0, 0.0], p.LINK_FRAME, physicsClientId=self.CLIENT,
            )
        p.applyExternalTorque(
            self.DRONE_IDS[nth_drone], 4, [0.0, 0.0, yaw_torque],
            p.LINK_FRAME, physicsClientId=self.CLIENT,
        )
        disturbance = ned_to_pybullet(self.disturbance_force_ned)
        if np.any(disturbance):
            p.applyExternalForce(
                self.DRONE_IDS[nth_drone], -1, disturbance.tolist(),
                [0.0, 0.0, 0.0], p.WORLD_FRAME, physicsClientId=self.CLIENT,
            )

    def _check_failure(self) -> None:
        assert self._observation is not None
        position = self._observation[:3]
        roll, pitch = self._observation[3:5]
        position_error = float(np.linalg.norm(position - self.goal_position_ned))
        contacts = p.getContactPoints(
            bodyA=int(self.DRONE_IDS[0]), bodyB=int(self.PLANE_ID),
            physicsClientId=self.CLIENT,
        )
        if contacts:
            self._termination_reason = "collision"
        elif abs(roll) > math.radians(45.0) or abs(pitch) > math.radians(45.0):
            self._termination_reason = "attitude_limit"
        elif position[2] > -0.2:
            self._termination_reason = "ground_touch"
        elif position_error > self.task_contract.max_position_error_m:
            self._termination_reason = "position_limit"
        self._crashed = self._termination_reason is not None

    def _update_success(self) -> None:
        assert self._observation is not None
        yaw_error = abs(
            math.atan2(
                math.sin(float(self._observation[5]) - self.task_contract.yaw_target_rad),
                math.cos(float(self._observation[5]) - self.task_contract.yaw_target_rad),
            )
        )
        metrics = dict(
            position_error_m=float(self._observation[12]),
            velocity_norm_mps=float(np.linalg.norm(self._observation[6:9])),
            attitude_norm_rad=float(np.linalg.norm(self._observation[3:5])),
            angular_velocity_norm_radps=float(np.linalg.norm(self._observation[9:12])),
            yaw_error_rad=yaw_error,
        )
        self._last_status = self.success_tracker.update(**metrics)
        if (
            self.takeoff_hold_tracker is not None
            and self.episode_conditions is not None
            and self.episode_conditions.stage_name == "takeoff"
        ):
            self._takeoff_hold_status = self.takeoff_hold_tracker.update(**metrics)
        if self._last_status.success_event and not self._crashed:
            self._termination_reason = "success"

    def _computeReward(self) -> float:
        assert self._observation is not None
        self._check_failure()
        self._update_success()
        config = self.reward_config
        state = self._getDroneStateVector(0)
        position = pybullet_to_ned(state[:3])
        position_error = float(np.linalg.norm(position - self.goal_position_ned))
        roll, pitch, yaw = pybullet_to_ned(state[7:10])
        terms = ppo_4r_terms(
            config,
            position_error_m=position_error,
            previous_position_error_m=self._previous_position_error_m,
            roll_rad=float(roll),
            pitch_rad=float(pitch),
            yaw_error_rad=float(yaw) - self.task_contract.yaw_target_rad,
            crashed=self._crashed,
        )
        if not self.INCLUDE_APPROACH_REWARD:
            del terms["approach"]
        total = float(sum(terms.values()))
        terms.update(
            total=total,
            position_error_m=position_error,
            velocity_norm_mps=float(np.linalg.norm(state[10:13])),
            angular_rate_norm_radps=float(np.linalg.norm(state[13:16])),
            attitude_error_rad=math.hypot(roll, pitch),
            saturation_fraction=float(
                np.mean(
                    (self.current_motor_signal <= config.saturation_margin)
                    | (self.current_motor_signal >= 1.0 - config.saturation_margin)
                )
            ),
        )
        self.last_reward_terms = {name: float(value) for name, value in terms.items()}
        self._episode_position_errors.append(float(self._observation[12]))
        self._episode_attitude_errors.append(float(np.linalg.norm(self._observation[3:5])))
        self._previous_position_error_m = position_error
        return total

    def _computeTerminated(self) -> bool:
        return self._termination_reason is not None

    def _computeTruncated(self) -> bool:
        next_steps = self.step_counter + self._physics_steps_for_control()
        return (
            self._termination_reason is None
            and next_steps >= round(self.task_contract.motor_episode_seconds * self.PYB_FREQ)
        )

    def _curriculum_info(self) -> dict[str, Any]:
        conditions = self.episode_conditions
        if conditions is None:
            return {}
        return {
            "stage_index": conditions.stage_index,
            "stage_name": conditions.stage_name,
            "goal_position_m": conditions.goal_position_m.copy(),
            "mass_scale": conditions.mass_scale,
            "thrust_scale": conditions.thrust_scale,
            "motor_time_constant_scale": conditions.motor_time_constant_scale,
            "sensor_noise_std": conditions.sensor_noise_std,
            "action_delay_steps": conditions.action_delay_steps,
            "hover_signal_bias": conditions.hover_signal_bias,
        }

    def _computeInfo(self) -> dict[str, Any]:
        timed_out = self._computeTruncated() and self._termination_reason is None
        info: dict[str, Any] = {
            "motor_rpm": self.current_rpm.copy(),
            "motor_signal": self.current_motor_signal.copy(),
            "requested_action": self.requested_action.copy(),
            "applied_action": self.applied_action.copy(),
            "reward_terms": self.last_reward_terms.copy(),
            "termination_reason": "timeout" if timed_out else self._termination_reason,
            "is_success": bool(self._last_status and self._last_status.success),
            "task": self._last_status.to_info() if self._last_status else None,
            "control_dt_seconds": self.dt,
        }
        if self.episode_conditions is not None:
            info["curriculum"] = self._curriculum_info()
        if self._takeoff_hold_status is not None:
            info["curriculum_task"] = self._takeoff_hold_status.to_info()
        done = self._computeTerminated() or self._computeTruncated()
        if self.curriculum is not None and done and not self._episode_recorded:
            success = info["is_success"]
            if self._takeoff_hold_status is not None:
                success = self._takeoff_hold_status.success and not self._crashed
            metrics = self.curriculum.record_episode(
                survived=not self._crashed,
                success=success,
                position_errors_m=np.asarray(self._episode_position_errors),
                attitude_errors_rad=np.asarray(self._episode_attitude_errors),
            )
            advanced = self.curriculum.advance_if_ready()
            info["curriculum_result"] = {
                "survived": not self._crashed,
                "success": success,
                "survival_rate": metrics.survival_rate,
                "success_rate": metrics.success_rate,
                "position_rmse_m": metrics.position_rmse_m,
                "attitude_rmse_rad": metrics.attitude_rmse_rad,
                "advanced": advanced,
            }
            self._episode_recorded = True
        return info

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        if seed is not None:
            self.np_random = np.random.default_rng(seed)
            if self.curriculum is not None:
                self.curriculum.rng = np.random.default_rng(seed)
        self.episode_conditions = (
            self.curriculum.sample_episode() if self.curriculum is not None else None
        )
        if self.episode_conditions is not None:
            conditions = self.episode_conditions
            self.goal_position_ned = conditions.goal_position_m.copy()
            initial_position = conditions.initial_position_m
            initial_rpy = conditions.initial_rpy_rad
            initial_velocity = conditions.initial_velocity_mps
            self.sensor_noise_std = conditions.sensor_noise_std
            self.hover_signal_bias = conditions.hover_signal_bias
            self.action_delay_steps = conditions.action_delay_steps
            self.mass_scale = conditions.mass_scale
            self.thrust_scale = conditions.thrust_scale
            self.motor_time_constant_scale = conditions.motor_time_constant_scale
            self.disturbance_force_ned = conditions.disturbance_force_n.copy()
        else:
            initial_position = self.goal_position_ned
            initial_rpy = np.zeros(3)
            initial_velocity = np.zeros(3)
            self.sensor_noise_std = 0.0
            self.hover_signal_bias = 0.0
            self.action_delay_steps = 0
            self.mass_scale = self.thrust_scale = self.motor_time_constant_scale = 1.0
            self.disturbance_force_ned = np.zeros(3)

        self.INIT_XYZS = ned_to_pybullet(initial_position).reshape(1, 3)
        self.INIT_RPYS = ned_to_pybullet(initial_rpy).reshape(1, 3)
        self.current_rpm = np.zeros(4, dtype=np.float64)
        self.current_motor_signal = np.zeros(4, dtype=np.float64)
        self.previous_motor_signal = np.zeros(4, dtype=np.float64)
        self.requested_action = np.zeros(4, dtype=np.float64)
        self.applied_action = np.zeros(4, dtype=np.float64)
        self._action_delay_queue.clear()
        self._action_delay_queue.extend(
            np.zeros(4, dtype=np.float64) for _ in range(self.action_delay_steps)
        )
        self._observation = None
        self._previous_position_error_m = None
        self._last_status = None
        self._takeoff_hold_status = None
        self._termination_reason = None
        self._crashed = False
        self._episode_position_errors.clear()
        self._episode_attitude_errors.clear()
        self._episode_recorded = False
        self.last_reward_terms = {}
        self.success_tracker.reset()
        if self.takeoff_hold_tracker is not None:
            self.takeoff_hold_tracker.reset()

        super().reset(seed=seed, options=options)
        p.changeDynamics(
            int(self.DRONE_IDS[0]), -1,
            mass=self.M * self.mass_scale,
            localInertiaDiagonal=(np.diag(self.J) * self.mass_scale).tolist(),
            physicsClientId=self.CLIENT,
        )
        p.resetBaseVelocity(
            int(self.DRONE_IDS[0]),
            linearVelocity=ned_to_pybullet(initial_velocity).tolist(),
            angularVelocity=[0.0, 0.0, 0.0],
            physicsClientId=self.CLIENT,
        )
        self._updateAndStoreKinematicInformation()
        self._observation = self._build_observation()
        initial_position_ned = pybullet_to_ned(self._getDroneStateVector(0)[:3])
        self._previous_position_error_m = float(
            np.linalg.norm(initial_position_ned - self.goal_position_ned)
        )
        info = self._computeInfo()
        return self._observation.copy(), info


class ProjectAirSimMotorHover3RAviary(ProjectAirSimMotorHoverAviary):
    """Use the position, attitude, and survival terms of the motor reward."""

    REWARD_VERSION = 9
    INCLUDE_APPROACH_REWARD = False

