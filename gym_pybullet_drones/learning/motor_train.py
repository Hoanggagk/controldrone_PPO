"""Train a PyBullet policy loadable by ProjectAirSim motor_residual."""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, replace
from datetime import datetime
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import math
from pathlib import Path
import platform
from typing import Any

import numpy as np
import torch

from gym_pybullet_drones.envs.ProjectAirSimMotorHoverAviary import (
    ProjectAirSimMotorHover3RAviary,
    ProjectAirSimMotorHoverAviary,
)
from gym_pybullet_drones.motor_transfer import (
    ACTION_MAPPING,
    ACTION_MAPPING_VERSION,
    ACTUATOR_ORDER,
    DEFAULT_TASK_CONTRACT,
    MotorCurriculum,
    OBSERVATION_LAYOUT,
    OBSERVATION_SCHEMA_VERSION,
    POLICY_DISTRIBUTION,
    WORKSPACE_ROOT,
)

from drone_control.algorithms.ppo import PPO
from drone_control.action_spaces.motor_residual.curriculum import default_motor_curriculum
from drone_control.action_spaces.motor_residual.monitoring import TrainingMonitor


STATE_DIM = len(OBSERVATION_LAYOUT)
ACTION_DIM = 4
PROJECT_ROOT = Path(__file__).resolve().parents[2]
LOG_ROOT = PROJECT_ROOT / "log_dir" / "hover_motor_transfer"
CHECKPOINT_ROOT = PROJECT_ROOT / "checkpoints_motor_transfer"

CHECKPOINT_SCHEMA_VERSION = 9
ACTION_CORRELATION = 0.20
ACTION_STD_INIT = 0.6
ACTION_STD_DECAY_RATE = 0.10
ACTION_STD_DECAY_FREQ_TIMESTEPS = 250_000
MIN_ACTION_STD = 0.1
MAX_TRAINING_TIMESTEPS = 1_000_000
UPDATE_TIMESTEP = 2_000
SAVE_MODEL_FREQ = 100_000
TRAINING_TASK_CONTRACT = replace(DEFAULT_TASK_CONTRACT, motor_episode_seconds=15.0)
STEPS_PER_EPISODE = round(
    TRAINING_TASK_CONTRACT.motor_episode_seconds
    * ProjectAirSimMotorHoverAviary.DEFAULT_CONTROL_FREQUENCY_HZ
)
K_EPOCHS = 80
EPS_CLIP = 0.2
GAMMA = 0.995
LR_ACTOR = 3e-4
LR_CRITIC = 3e-4
GAE_LAMBDA = 0.975
TARGET_KL = None
MONITOR_EVERY_EPISODES = 10
MONITOR_ROLLING_WINDOW = 20
RECORD_EVERY_EPISODES = 50
ROTOR_LABELS = ("fl", "fr", "rl", "rr")
MOTOR_LOG_FIELDS = tuple(
    f"{metric}_{rotor}"
    for rotor in ROTOR_LABELS
    for metric in ("applied_action_mean", "applied_action_std", "motor_signal_mean")
)


def make_run_id(now: datetime | None = None, *, prefix: str = "pybullet_motor") -> str:
    return (now or datetime.now()).strftime(f"{prefix}_%Y%m%d_%H%M%S_%f")


def should_record_episode(episode_number: int, record_every_episodes: int) -> bool:
    return episode_number % record_every_episodes == 0


def summarize_motor_logs(
    applied_actions: list[np.ndarray], motor_signals: list[np.ndarray]
) -> dict[str, float]:
    applied = np.asarray(applied_actions, dtype=np.float64)
    signals = np.asarray(motor_signals, dtype=np.float64)
    if applied.ndim != 2 or signals.ndim != 2 or applied.shape != signals.shape:
        raise ValueError("Motor log arrays must have matching shape (steps, 4)")
    summary: dict[str, float] = {}
    for index, rotor in enumerate(ROTOR_LABELS):
        summary[f"applied_action_mean_{rotor}"] = float(np.mean(applied[:, index]))
        summary[f"applied_action_std_{rotor}"] = float(np.std(applied[:, index]))
        summary[f"motor_signal_mean_{rotor}"] = float(np.mean(signals[:, index]))
    return summary


def make_training_curriculum(*, initial_stage: int = 0, seed: int | None = None) -> MotorCurriculum:
    stages = tuple(
        replace(
            stage,
            min_evaluation_episodes=10,
            min_survival_rate=0.80,
            min_success_rate=0.70,
            max_position_rmse_m=1.10 if stage.name == "takeoff" else 0.35,
            max_attitude_rmse_rad=math.radians(15.0),
        )
        for stage in default_motor_curriculum()
    )
    return MotorCurriculum(stages=stages, initial_stage=initial_stage, seed=seed)


def make_agent() -> PPO:
    return PPO(
        STATE_DIM,
        ACTION_DIM,
        LR_ACTOR,
        LR_CRITIC,
        GAMMA,
        K_EPOCHS,
        EPS_CLIP,
        ACTION_STD_INIT,
        action_low=-1.0,
        action_high=1.0,
        action_distribution=POLICY_DISTRIBUTION,
        gae_lambda=GAE_LAMBDA,
        target_kl=TARGET_KL,
        action_correlation=ACTION_CORRELATION,
    )


def source_fingerprint() -> str:
    digest = hashlib.sha256()
    paths = (
        Path(__file__).resolve(),
        PROJECT_ROOT / "gym_pybullet_drones" / "motor_transfer.py",
        PROJECT_ROOT / "gym_pybullet_drones" / "envs" / "ProjectAirSimMotorHoverAviary.py",
        PROJECT_ROOT / "gym_pybullet_drones" / "assets" / "projectairsim_motor.urdf",
        WORKSPACE_ROOT / "sim_config" / "scene_basic_drone_motor.jsonc",
        WORKSPACE_ROOT / "sim_config" / "robot_quadrotor_motor.jsonc",
        WORKSPACE_ROOT / "drone_control" / "algorithms" / "ppo.py",
        WORKSPACE_ROOT / "drone_control" / "action_spaces" / "motor_residual" / "action_mapping.py",
        WORKSPACE_ROOT / "drone_control" / "action_spaces" / "motor_residual" / "reward.py",
    )
    for path in paths:
        digest.update(path.name.encode("utf-8"))
        digest.update(path.read_bytes())
    return f"sha256:{digest.hexdigest()}"


def build_checkpoint_metadata(
    env: ProjectAirSimMotorHoverAviary,
    curriculum: MotorCurriculum,
    *,
    run_id: str,
    episode: int,
    timestep: int,
    seed: int | None = None,
) -> dict[str, Any]:
    def package_version(name: str) -> str | None:
        try:
            return version(name)
        except PackageNotFoundError:
            return None

    reward_weights = asdict(env.reward_config)
    if env.REWARD_VERSION == ProjectAirSimMotorHover3RAviary.REWARD_VERSION:
        del reward_weights["approach_weight"]

    return {
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "policy_type": "motor_level_ppo",
        "run_id": run_id,
        "episode": episode,
        "timestep": timestep,
        "state_dim": STATE_DIM,
        "action_dim": ACTION_DIM,
        "action_bounds": {"low": -1.0, "high": 1.0},
        "action_mapping": ACTION_MAPPING,
        "action_mapping_version": ACTION_MAPPING_VERSION,
        "policy_distribution": POLICY_DISTRIBUTION,
        "projectairsim_signal_bounds": {"low": 0.0, "high": 1.0},
        "actuator_order": list(ACTUATOR_ORDER),
        "max_rpm": env.max_rpm,
        "hover_rpm": env.hover_rpm,
        "hover_control_signal": env.hover_control_signal,
        "observation_layout": list(OBSERVATION_LAYOUT),
        "observation_schema_version": OBSERVATION_SCHEMA_VERSION,
        "task_contract": env.task_contract.to_metadata(),
        "reward_version": env.REWARD_VERSION,
        "reward_weights": reward_weights,
        "control_frequency_hz": 1.0 / env.dt,
        "control_dt_seconds": env.dt,
        "ppo_config": {
            "gamma": GAMMA,
            "gae_lambda": GAE_LAMBDA,
            "target_kl": TARGET_KL,
            "k_epochs": K_EPOCHS,
            "eps_clip": EPS_CLIP,
            "lr_actor": LR_ACTOR,
            "lr_critic": LR_CRITIC,
            "action_std_init": ACTION_STD_INIT,
            "action_correlation": ACTION_CORRELATION,
            "action_std_decay_rate": ACTION_STD_DECAY_RATE,
            "action_std_decay_freq_timesteps": ACTION_STD_DECAY_FREQ_TIMESTEPS,
            "min_action_std": MIN_ACTION_STD,
        },
        "curriculum": {
            "stage_index": curriculum.stage_index,
            "stage_name": curriculum.current_stage.name,
            "stages": [asdict(stage) for stage in curriculum.stages],
        },
        "training_simulator": "gym-pybullet-drones",
        "training_seed": seed,
        "runtime_versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "torch": torch.__version__,
            "gymnasium": package_version("gymnasium"),
            "pybullet": package_version("pybullet"),
        },
        "pybullet_config": {
            "drone_model": "projectairsim_motor",
            "physics_frequency_hz": env.PYB_FREQ,
            "control_frequency_hz": env.CTRL_FREQ,
            "motor_time_constant_seconds": env.MOTOR_TIME_CONSTANT_SECONDS,
            "coordinate_transform": "NWU_FLU_to_NED_FRD_diag_1_-1_-1",
            "kf_source": "inferred_from_verified_projectairsim_hover_rpm",
        },
        "source_id": source_fingerprint(),
        "created_at": datetime.now().astimezone().isoformat(),
    }


def metadata_path_for(checkpoint_path: Path) -> Path:
    return checkpoint_path.with_suffix(checkpoint_path.suffix + ".json")


def save_checkpoint_with_metadata(
    agent: PPO,
    checkpoint_path: Path,
    metadata: dict[str, Any],
) -> None:
    sidecar = metadata_path_for(checkpoint_path)
    if checkpoint_path.exists() or sidecar.exists():
        raise FileExistsError(f"Refusing to overwrite checkpoint: {checkpoint_path}")
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    agent.save(str(checkpoint_path))
    try:
        sidecar.write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    except Exception:
        checkpoint_path.unlink(missing_ok=True)
        raise


def validate_checkpoint(
    checkpoint_path: Path,
    *,
    require_matching_reward: bool = True,
    reward_version: int | None = None,
) -> dict[str, Any]:
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    sidecar = metadata_path_for(checkpoint_path)
    if not sidecar.is_file():
        raise ValueError("Motor checkpoint is missing its metadata sidecar")
    metadata = json.loads(sidecar.read_text(encoding="utf-8"))
    expected = {
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "policy_type": "motor_level_ppo",
        "state_dim": STATE_DIM,
        "action_dim": ACTION_DIM,
        "actuator_order": list(ACTUATOR_ORDER),
        "action_mapping": ACTION_MAPPING,
        "action_mapping_version": ACTION_MAPPING_VERSION,
        "policy_distribution": POLICY_DISTRIBUTION,
        "observation_schema_version": OBSERVATION_SCHEMA_VERSION,
        "observation_layout": list(OBSERVATION_LAYOUT),
        "projectairsim_signal_bounds": {"low": 0.0, "high": 1.0},
    }
    if require_matching_reward:
        expected["reward_version"] = (
            ProjectAirSimMotorHoverAviary.REWARD_VERSION
            if reward_version is None else reward_version
        )
    for key, value in expected.items():
        if metadata.get(key) != value:
            raise ValueError(
                f"Incompatible checkpoint: {key}={metadata.get(key)!r}, expected {value!r}"
            )
    if metadata.get("task_contract", {}).get("version") != 2:
        raise ValueError("Incompatible checkpoint task contract")
    return metadata


def validate_resume_checkpoint(
    checkpoint_path: Path, *, reward_version: int | None = None
) -> dict[str, Any]:
    return validate_checkpoint(checkpoint_path, reward_version=reward_version)


@torch.no_grad()
def deterministic_action(agent: PPO, observation: np.ndarray) -> np.ndarray:
    policy = agent.policy_old
    device = next(policy.parameters()).device
    state = torch.as_tensor(observation, dtype=torch.float32, device=device)
    action = policy.act_deterministic(state).cpu().numpy()
    if action.shape != (ACTION_DIM,) or not np.all(np.isfinite(action)):
        raise ValueError("Checkpoint produced an invalid deterministic action")
    return action


def verify_checkpoint(
    checkpoint_path: Path, *, reward_version: int | None = None
) -> dict[str, Any]:
    metadata = validate_resume_checkpoint(checkpoint_path, reward_version=reward_version)
    agent = make_agent()
    agent.load(str(checkpoint_path))
    deterministic_action(agent, np.zeros(STATE_DIM, dtype=np.float32))
    return metadata


def train(
    *,
    environment_type: type[ProjectAirSimMotorHoverAviary] | None = None,
    resume_path: Path | None = None,
    max_timesteps: int = MAX_TRAINING_TIMESTEPS,
    seed: int | None = None,
    gui: bool = False,
    record: bool = False,
    record_every_episodes: int = RECORD_EVERY_EPISODES,
    monitor_every_episodes: int = MONITOR_EVERY_EPISODES,
    monitor_rolling_window: int = MONITOR_ROLLING_WINDOW,
    monitor_enabled: bool = True,
) -> Path:
    if max_timesteps <= 0:
        raise ValueError("max_timesteps must be positive")
    if record_every_episodes <= 0:
        raise ValueError("record_every_episodes must be positive")
    if monitor_every_episodes <= 0:
        raise ValueError("monitor_every_episodes must be positive")
    if monitor_rolling_window <= 0:
        raise ValueError("monitor_rolling_window must be positive")
    env_type = environment_type or ProjectAirSimMotorHoverAviary
    resume_metadata = (
        validate_resume_checkpoint(resume_path, reward_version=env_type.REWARD_VERSION)
        if resume_path is not None else None
    )
    if seed is not None:
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    run_prefix = (
        "pybullet_motor_3r"
        if env_type is ProjectAirSimMotorHover3RAviary
        else "pybullet_motor"
    )
    run_id = make_run_id(prefix=run_prefix)
    log_dir = LOG_ROOT / run_id
    checkpoint_dir = CHECKPOINT_ROOT / run_id
    log_dir.mkdir(parents=True, exist_ok=False)
    checkpoint_dir.mkdir(parents=True, exist_ok=False)

    curriculum = make_training_curriculum(
        initial_stage=int(resume_metadata["curriculum"]["stage_index"])
        if resume_metadata is not None else 0,
        seed=seed,
    )
    env = env_type(
        curriculum=curriculum,
        gui=gui,
        record=False,
        task_contract=TRAINING_TASK_CONTRACT,
        use_takeoff_curriculum_hold=True,
    )
    agent = make_agent()
    if resume_path is not None:
        agent.load(str(resume_path))

    log_path = log_dir / "training.csv"
    monitor = TrainingMonitor(
        run_id=run_id,
        max_timesteps=max_timesteps,
        status_path=log_dir / "training_status.json",
        report_every_episodes=monitor_every_episodes,
        rolling_window=monitor_rolling_window,
        enabled=monitor_enabled,
    )
    timestep = 0
    episode = 0
    last_update_metrics: dict[str, Any] = {}
    try:
        with log_path.open("x", newline="", encoding="utf-8") as log_file:
            fieldnames = (
                "episode", "timestep", "reward", "steps", "survived", "success",
                "stage_index", "stage_name", "survival_rate", "success_rate",
                "position_rmse_m", "attitude_rmse_rad", "action_std",
                "progress_percent", "elapsed_seconds", "timesteps_per_second",
                "eta_seconds", "reward_mean_window", "survival_fraction_window",
                "success_fraction_window", "position_rmse_mean_window_m",
                "attitude_rmse_mean_window_rad",
                "ppo_approx_kl", "ppo_clip_fraction", "ppo_epochs_completed",
                "action_near_bound_fraction", "termination_reason",
                "final_position_error_m", "final_velocity_norm_mps",
                "final_attitude_error_rad", "final_angular_velocity_norm_radps",
                "hold_progress_percent", "final_saturation_fraction",
            ) + MOTOR_LOG_FIELDS
            writer = csv.DictWriter(log_file, fieldnames=fieldnames)
            writer.writeheader()
            while timestep < max_timesteps:
                env.RECORD = record and should_record_episode(
                    episode + 1, record_every_episodes
                )
                if env.RECORD:
                    print(f"Recording episode {episode + 1}")
                observation, reset_info = env.reset(
                    seed=None if seed is None else seed + episode
                )
                episode_reward = 0.0
                final_info: dict[str, Any] = {}
                actions: list[np.ndarray] = []
                applied_actions: list[np.ndarray] = []
                motor_signals: list[np.ndarray] = []
                step_count = 0
                for step_count in range(1, STEPS_PER_EPISODE + 1):
                    raw_action = agent.select_action(observation)
                    action = np.clip(raw_action, -1.0, 1.0)
                    actions.append(np.asarray(action, dtype=np.float64))
                    next_observation, reward, terminated, truncated, final_info = env.step(action)
                    applied_actions.append(
                        np.asarray(final_info["applied_action"], dtype=np.float64)
                    )
                    motor_signals.append(
                        np.asarray(final_info["motor_signal"], dtype=np.float64)
                    )
                    timestep += 1
                    budget_truncated = timestep >= max_timesteps and not terminated
                    truncated = bool(truncated or budget_truncated)
                    agent.record_outcome(
                        reward, bool(terminated), truncated, next_observation
                    )
                    observation = next_observation
                    episode_reward += float(reward)

                    if timestep % UPDATE_TIMESTEP == 0:
                        agent.update()
                        last_update_metrics = dict(agent.last_update_metrics)
                    if timestep % ACTION_STD_DECAY_FREQ_TIMESTEPS == 0:
                        agent.decay_action_std(ACTION_STD_DECAY_RATE, MIN_ACTION_STD)
                    if timestep % SAVE_MODEL_FREQ == 0:
                        checkpoint_path = checkpoint_dir / (
                            f"episode_{episode:06d}_step_{timestep:09d}.pth"
                        )
                        save_checkpoint_with_metadata(
                            agent,
                            checkpoint_path,
                            build_checkpoint_metadata(
                                env, curriculum, run_id=run_id,
                                episode=episode, timestep=timestep, seed=seed,
                            ),
                        )
                        monitor.record_checkpoint(checkpoint_path)
                    if terminated or truncated:
                        break

                result = final_info.get("curriculum_result", {})
                curriculum_info = final_info.get(
                    "curriculum", reset_info.get("curriculum", {})
                )
                reward_terms = final_info.get("reward_terms", {})
                curriculum_task = final_info.get("curriculum_task")
                task_status = curriculum_task or final_info.get("task") or {}
                required_hold_seconds = (
                    env.TAKEOFF_CURRICULUM_HOLD_SECONDS if curriculum_task is not None
                    else env.task_contract.training_sustained_seconds
                )
                sustained_seconds = float(task_status.get("sustained_seconds", 0.0))
                hold_progress = min(
                    100.0,
                    sustained_seconds
                    / required_hold_seconds
                    * 100.0,
                )
                episode_data = {
                    "episode": episode,
                    "timestep": timestep,
                    "reward": f"{episode_reward:.9g}",
                    "steps": step_count,
                    "survived": result.get("survived"),
                    "success": result.get("success", final_info.get("is_success", False)),
                    "stage_index": curriculum_info.get("stage_index"),
                    "stage_name": curriculum_info.get("stage_name"),
                    "survival_rate": result.get("survival_rate"),
                    "success_rate": result.get("success_rate"),
                    "position_rmse_m": result.get("position_rmse_m"),
                    "attitude_rmse_rad": result.get("attitude_rmse_rad"),
                    "action_std": agent.action_std,
                    "ppo_approx_kl": last_update_metrics.get("approx_kl"),
                    "ppo_clip_fraction": last_update_metrics.get("clip_fraction"),
                    "ppo_epochs_completed": last_update_metrics.get("epochs_completed"),
                    "action_near_bound_fraction": float(
                        np.mean(np.abs(np.asarray(actions)) >= 0.95)
                    ) if actions else None,
                    "termination_reason": final_info.get("termination_reason"),
                    "final_position_error_m": reward_terms.get("position_error_m"),
                    "final_velocity_norm_mps": reward_terms.get("velocity_norm_mps"),
                    "final_attitude_error_rad": reward_terms.get("attitude_error_rad"),
                    "final_angular_velocity_norm_radps": reward_terms.get(
                        "angular_rate_norm_radps"
                    ),
                    "hold_progress_percent": hold_progress,
                    "final_saturation_fraction": reward_terms.get(
                        "saturation_fraction"
                    ),
                }
                episode_data.update(summarize_motor_logs(applied_actions, motor_signals))
                episode_data.update(monitor.record_episode(
                    episode=episode,
                    timestep=timestep,
                    reward=episode_reward,
                    steps=step_count,
                    survived=bool(episode_data["survived"]),
                    success=bool(episode_data["success"]),
                    stage_index=episode_data["stage_index"],
                    stage_name=episode_data["stage_name"],
                    survival_rate=episode_data["survival_rate"],
                    success_rate=episode_data["success_rate"],
                    position_rmse_m=episode_data["position_rmse_m"],
                    attitude_rmse_rad=episode_data["attitude_rmse_rad"],
                    action_std=agent.action_std,
                    ppo_metrics=last_update_metrics,
                    action_near_bound_fraction=episode_data[
                        "action_near_bound_fraction"
                    ],
                    position_error_m=episode_data["final_position_error_m"],
                    velocity_norm_mps=episode_data["final_velocity_norm_mps"],
                    attitude_error_rad=episode_data["final_attitude_error_rad"],
                    angular_velocity_norm_radps=episode_data[
                        "final_angular_velocity_norm_radps"
                    ],
                    hold_progress_percent=hold_progress,
                    termination_reason=episode_data["termination_reason"],
                ))
                writer.writerow(episode_data)
                log_file.flush()
                episode += 1

        if agent.buffer.rewards:
            agent.update()
        final_path = checkpoint_dir / (
            f"final_episode_{episode:06d}_step_{timestep:09d}.pth"
        )
        save_checkpoint_with_metadata(
            agent,
            final_path,
            build_checkpoint_metadata(
                env, curriculum, run_id=run_id, episode=episode,
                timestep=timestep, seed=seed,
            ),
        )
        monitor.record_checkpoint(final_path)
        monitor.finish("completed", final_checkpoint=final_path)
        return final_path
    except BaseException as error:
        monitor.finish(
            "interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
            error=f"{type(error).__name__}: {error}",
        )
        raise
    finally:
        env.close()


def parse_args(*, description: str | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=description or "Train or verify the PyBullet motor policy for ProjectAirSim"
    )
    parser.add_argument("--resume", type=Path, default=None, metavar="CHECKPOINT")
    parser.add_argument("--verify-checkpoint", type=Path, default=None, metavar="CHECKPOINT")
    parser.add_argument("--max-timesteps", type=int, default=MAX_TRAINING_TIMESTEPS)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--gui", action="store_true")
    parser.add_argument(
        "--record",
        action="store_true",
        help="Record MP4 with --gui, or PNG frames in headless mode",
    )
    parser.add_argument(
        "--record-every",
        type=int,
        default=RECORD_EVERY_EPISODES,
        metavar="EPISODES",
        help="Record one episode every N episodes (default: %(default)s)",
    )
    parser.add_argument(
        "--monitor-every",
        type=int,
        default=MONITOR_EVERY_EPISODES,
        metavar="EPISODES",
        help="Print progress every N episodes (default: %(default)s)",
    )
    parser.add_argument(
        "--monitor-window",
        type=int,
        default=MONITOR_ROLLING_WINDOW,
        metavar="EPISODES",
        help="Rolling metric window in episodes (default: %(default)s)",
    )
    parser.add_argument(
        "--quiet-monitor",
        action="store_true",
        help="Disable console progress; still write training_status.json",
    )
    return parser.parse_args()


def main(*, environment_type: type[ProjectAirSimMotorHoverAviary] | None = None) -> None:
    description = (
        "Train or verify the PPO-3R PyBullet motor policy"
        if environment_type is ProjectAirSimMotorHover3RAviary else None
    )
    args = parse_args(description=description)
    if args.verify_checkpoint is not None:
        reward_version = None if environment_type is None else environment_type.REWARD_VERSION
        metadata = verify_checkpoint(
            args.verify_checkpoint,
            reward_version=reward_version,
        )
        print(json.dumps({
            "status": "compatible",
            "checkpoint": str(args.verify_checkpoint),
            "schema_version": metadata["schema_version"],
            "source_id": metadata.get("source_id"),
        }, indent=2))
        return
    final_path = train(
        environment_type=environment_type,
        resume_path=args.resume,
        max_timesteps=args.max_timesteps,
        seed=args.seed,
        gui=args.gui,
        record=args.record,
        record_every_episodes=args.record_every,
        monitor_every_episodes=args.monitor_every,
        monitor_rolling_window=args.monitor_window,
        monitor_enabled=not args.quiet_monitor,
    )
    print(f"Final checkpoint: {final_path}")


if __name__ == "__main__":
    main()
