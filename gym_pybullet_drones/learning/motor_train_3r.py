"""Train or verify the PPO-3R motor policy in PyBullet."""

from gym_pybullet_drones.envs.ProjectAirSimMotorHoverAviary import (
    ProjectAirSimMotorHover3RAviary,
)
from gym_pybullet_drones.learning.motor_train import main


if __name__ == "__main__":
    main(environment_type=ProjectAirSimMotorHover3RAviary)
