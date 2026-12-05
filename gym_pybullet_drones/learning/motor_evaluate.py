"""Evaluate a motor_train checkpoint in PyBullet."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import json
from math import isfinite
from pathlib import Path
from statistics import fmean
from time import perf_counter, sleep
from typing import Any

from gym_pybullet_drones.learning.motor_train import (
    PROJECT_ROOT,
    ProjectAirSimMotorHoverAviary,
    deterministic_action,
    make_agent,
    validate_checkpoint,
)
from gym_pybullet_drones.motor_transfer import MotorCurriculum

from drone_control.action_spaces.motor_residual.curriculum import default_motor_curriculum


def evaluate(
    checkpoint_path: Path,
    *,
    episodes: int = 1,
    seed: int = 42,
    stage: str | None = None,
    gui: bool = False,
    speed: float = 0.5,
    trace: bool = False,
) -> dict[str, Any]:
    if episodes <= 0 or seed < 0:
        raise ValueError("episodes must be positive and seed must be non-negative")
    if not isfinite(speed) or speed <= 0.0:
        raise ValueError("speed must be finite and positive")

    metadata = validate_checkpoint(checkpoint_path, require_matching_reward=False)
    checkpoint_stage = metadata.get("curriculum", {}).get("stage_name")
    stages = {item.name: item for item in default_motor_curriculum()}
    selected_stage = stage if stage is not None else checkpoint_stage
    if selected_stage not in stages:
        raise ValueError(
            f"Unknown curriculum stage {selected_stage!r}. Set --stage explicitly."
        )
    # A one-stage curriculum keeps every episode on the selected scenario.
    curriculum = MotorCurriculum(stages=(stages[selected_stage],), seed=seed)
    agent = make_agent()
    agent.load(str(checkpoint_path))

    results: list[dict[str, Any]] = []
    env = ProjectAirSimMotorHoverAviary(curriculum=curriculum, gui=gui)
    try:
        step_period = env.dt / speed if gui else 0.0
        if not isfinite(step_period):
            raise ValueError("speed is too small for GUI playback")
        for episode in range(1, episodes + 1):
            episode_seed = seed + episode - 1
            observation, _ = env.reset(seed=episode_seed)
            if trace:
                print(f"Episode {episode} | stage={selected_stage} | seed={episode_seed}")
            total_reward = 0.0
            steps = 0
            terminated = truncated = False
            while not (terminated or truncated):
                if gui:
                    step_start = perf_counter()
                action = deterministic_action(agent, observation)
                observation, reward, terminated, truncated, info = env.step(action)
                total_reward += float(reward)
                steps += 1
                if trace:
                    print(f"Step {steps:04d} | action [FL FR RL RR] = {action}")
                    env.render()
                if gui:
                    remaining = step_period - (perf_counter() - step_start)
                    if remaining > 0.0:
                        sleep(remaining)

            terms = info["reward_terms"]
            if trace:
                print(
                    f"Episode {episode} | reward={total_reward:.2f} | "
                    f"end={info['termination_reason']}"
                )
            results.append({
                "episode": episode,
                "seed": episode_seed,
                "steps": steps,
                "reward": total_reward,
                "terminated": bool(terminated),
                "truncated": bool(truncated),
                "success": bool(info["is_success"]),
                "survived": bool(info["curriculum_result"]["survived"]),
                "termination_reason": info["termination_reason"],
                "final_position_error_m": terms["position_error_m"],
                "final_attitude_error_rad": terms["attitude_error_rad"],
            })
        metrics = curriculum.window.summarize()
    finally:
        env.close()

    return {
        "simulator": "pybullet",
        "checkpoint": str(checkpoint_path.resolve()),
        "checkpoint_source_id": metadata.get("source_id"),
        "policy_distribution": metadata["policy_distribution"],
        "training_reward_version": metadata.get("reward_version"),
        "evaluation_reward_version": ProjectAirSimMotorHoverAviary.REWARD_VERSION,
        "checkpoint_stage": checkpoint_stage,
        "stage": selected_stage,
        "summary": {
            "episode_count": episodes,
            "success_rate": metrics.success_rate,
            "survival_rate": metrics.survival_rate,
            "mean_reward": fmean(row["reward"] for row in results),
            "position_rmse_m": metrics.position_rmse_m,
            "attitude_rmse_rad": metrics.attitude_rmse_rad,
            "termination_counts": dict(Counter(row["termination_reason"] for row in results)),
        },
        "episodes": results,
    }


def main(*, gui_default: bool = False, trace_default: bool = False) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--stage", choices=[stage.name for stage in default_motor_curriculum()],
        help="Scenario to evaluate (default: checkpoint curriculum stage)",
    )
    parser.add_argument(
        "--gui", action=argparse.BooleanOptionalAction, default=gui_default,
        help="Open the PyBullet viewer",
    )
    parser.add_argument(
        "--speed", type=float, default=0.5,
        help="GUI playback speed relative to real time (default: 0.5)",
    )
    parser.add_argument(
        "--trace", action=argparse.BooleanOptionalAction, default=trace_default,
        help="Print the action and drone state at every step",
    )
    parser.add_argument("--output", type=Path, help="Path to a new JSON report")
    args = parser.parse_args()

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output = args.output or PROJECT_ROOT / "evaluation_results" / f"motor_pybullet_{stamp}.json"
    if output.exists():
        parser.error(f"Output already exists: {output}")
    if args.trace:
        print(f"Checkpoint: {args.checkpoint}")
    try:
        report = evaluate(
            args.checkpoint, episodes=args.episodes, seed=args.seed,
            stage=args.stage, gui=args.gui, speed=args.speed, trace=args.trace,
        )
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))
    report_text = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as report_file:
        report_file.write(report_text + "\n")

    summary = report["summary"]
    print(
        f"{report['stage']}: success={summary['success_rate']:.0%}, "
        f"survival={summary['survival_rate']:.0%}, "
        f"position RMSE={summary['position_rmse_m']:.3f} m"
    )
    print(f"Evaluation report: {output}")


if __name__ == "__main__":
    main()
