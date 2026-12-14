"""Shared motor-transfer contract for PyBullet and ProjectAirSim."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import numpy as np


WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from drone_control.action_spaces.motor_residual.action_mapping import (  # noqa: E402
    ACTION_MAPPING,
    ACTION_MAPPING_VERSION,
    motor_signal_from_action,
)
from drone_control.action_spaces.motor_residual.curriculum import (  # noqa: E402
    EpisodeConditions,
    MotorCurriculum,
)
from drone_control.action_spaces.motor_residual.reward import (  # noqa: E402
    REWARD_VERSION as REWARD_VERSION,
    REWARD_VERSION_3R as REWARD_VERSION_3R,
    RewardConfig as RewardConfig,
    ppo_4r_terms as ppo_4r_terms,
)
from drone_control.task_contract import (  # noqa: E402
    DEFAULT_TASK_CONTRACT,
    SuccessTracker,
    TaskContract,
)


MOTOR_CONFIG_PATH = WORKSPACE_ROOT / "config" / "motor_control.json"
ACTUATOR_ORDER = (
    "Prop_FL_actuator",
    "Prop_FR_actuator",
    "Prop_RL_actuator",
    "Prop_RR_actuator",
)
OBSERVATION_SCHEMA_VERSION = 3
POLICY_DISTRIBUTION = "mean_tanh_gaussian"
OBSERVATION_LAYOUT = (
    "x_m", "y_m", "z_m", "roll_rad", "pitch_rad", "yaw_rad",
    "vx_mps", "vy_mps", "vz_mps", "roll_rate_radps",
    "pitch_rate_radps", "yaw_rate_radps", "distance_to_goal_m",
)


def load_motor_calibration(path: Path = MOTOR_CONFIG_PATH) -> dict[str, Any]:
    calibration = json.loads(Path(path).read_text(encoding="utf-8"))
    required = {"max_rpm", "hover_rpm", "hover_control_signal", "actuator_order"}
    missing = required.difference(calibration)
    if missing:
        raise ValueError(f"Motor calibration is missing: {sorted(missing)}")
    if tuple(calibration["actuator_order"]) != ACTUATOR_ORDER:
        raise ValueError("Motor calibration actuator order does not match the contract")
    if not calibration.get("verification", {}).get("passed", False):
        raise ValueError("Motor calibration has not passed verification")
    return calibration


def action_to_signal(action: np.ndarray, hover_signal: float) -> np.ndarray:
    action = np.asarray(action, dtype=np.float64)
    if action.shape != (4,):
        raise ValueError(f"Action must have shape (4,), got {action.shape}")
    if not np.all(np.isfinite(action)):
        raise ValueError("Action contains NaN or infinity")
    if np.any(action < -1.0) or np.any(action > 1.0):
        raise ValueError("Action must be in [-1, 1]")
    return motor_signal_from_action(action, hover_signal)


def pybullet_to_ned(vector: np.ndarray) -> np.ndarray:
    """Transform PyBullet NWU/FLU components into ProjectAirSim NED/FRD."""
    vector = np.asarray(vector, dtype=np.float64)
    if vector.shape != (3,):
        raise ValueError(f"Vector must have shape (3,), got {vector.shape}")
    return vector * np.array([1.0, -1.0, -1.0])


def ned_to_pybullet(vector: np.ndarray) -> np.ndarray:
    return pybullet_to_ned(vector)


__all__ = [
    "ACTION_MAPPING", "ACTION_MAPPING_VERSION", "ACTUATOR_ORDER",
    "DEFAULT_TASK_CONTRACT", "EpisodeConditions", "MotorCurriculum",
    "OBSERVATION_LAYOUT", "OBSERVATION_SCHEMA_VERSION", "RewardConfig",
    "POLICY_DISTRIBUTION", "SuccessTracker", "TaskContract", "WORKSPACE_ROOT", "action_to_signal",
    "load_motor_calibration", "ned_to_pybullet", "pybullet_to_ned",
]
