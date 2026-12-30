"""Configuration- and command-dependent disturbances of the PyBullet Panda."""

from __future__ import annotations

import numpy as np
from scipy.special import expit

from experiments.rep_verification.data import Panda
from experiments.route1_heteroscedastic.pendulum import TRAIN_BACKGROUND_STD


SERVO_RELATIVE_STD = 0.15
DAMPING = 0.08  # m/rad
POSITION_SIGMOID_SLOPE = 30.0  # /m
CARTESIAN_STD_MIN = np.array([0.003, 0.004, 0.003])  # m/s
CARTESIAN_STD_SPAN = np.array([0.004, 0.022, 0.017])  # m/s


class DisturbedPanda(Panda):
    """Reuse the existing normalization, Bullet servo and joint state management."""

    def __init__(self) -> None:
        super().__init__()
        self.moving = [
            j for j in range(self.pb.getNumJoints(self.env.robot, physicsClientId=self.env.client))
            if self.pb.getJointInfo(self.env.robot, j, physicsClientId=self.env.client)[3] >= 0
        ]
        assert self.moving[:7] == list(self.joints)
        self.home_position = self.end_effector()
        self.damping_gram = DAMPING**2 * np.eye(3)
        self.jacobian_zero = [0.0] * len(self.moving)

    def end_effector(self) -> np.ndarray:
        """Position of the tracked world link-frame origin, in metres."""
        return np.asarray(self.pb.getLinkState(
            self.env.robot, self.env.ee_id, computeForwardKinematics=True, physicsClientId=self.env.client
        )[4])

    def disturbance_factors(self, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Actuator standard deviations and Cartesian-to-joint disturbance factor.

        The simulator must already be set to the pre-transition state. The
        factors are in rad/s per unit standard-normal innovation.
        """
        p = self.end_effector() - self.home_position
        gate_y, gate_z = expit(POSITION_SIGMOID_SLOPE * p[1:])
        cart_std = CARTESIAN_STD_MIN + CARTESIAN_STD_SPAN * np.array([gate_z, gate_y, gate_z])
        q = [row[0] for row in self.pb.getJointStates(
            self.env.robot, self.moving, physicsClientId=self.env.client
        )]
        rows, _ = self.pb.calculateJacobian(
            self.env.robot, self.env.ee_id, [0., 0., 0.], q,
            self.jacobian_zero, self.jacobian_zero, physicsClientId=self.env.client
        )
        jacobian = np.asarray(rows)[:, :7]
        inverse = np.linalg.solve(jacobian @ jacobian.T + self.damping_gram, jacobian).T
        return SERVO_RELATIVE_STD * np.abs(u * self.limit), inverse * cart_std

    def disturbed_step(
        self, u: np.ndarray, draw: np.ndarray, background_std: float = TRAIN_BACKGROUND_STD
    ) -> np.ndarray:
        """Advance from the current state with one paired (7 + 3 + 14)-D innovation."""
        servo, cart = self.disturbance_factors(u)
        target = u * self.limit + servo * draw[:7] + cart @ draw[7:10]
        self.pb.setJointMotorControlArray(
            self.env.robot, self.joints, self.pb.VELOCITY_CONTROL,
            targetVelocities=target, physicsClientId=self.env.client
        )
        for _ in range(self.env.frame_skip):
            self.pb.stepSimulation(physicsClientId=self.env.client)
        values = self.pb.getJointStates(self.env.robot, self.joints, physicsClientId=self.env.client)
        state = np.array([row[:2] for row in values]).T.reshape(14)
        normalized = (state - self.center) / self.scale + background_std * draw[10:]
        self.set(normalized)
        return normalized
