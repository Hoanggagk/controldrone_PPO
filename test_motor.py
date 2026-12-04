"""Watch a trained motor policy in the PyBullet GUI."""

from gym_pybullet_drones.learning.motor_evaluate import main


if __name__ == "__main__":
    main(gui_default=True, trace_default=True)
