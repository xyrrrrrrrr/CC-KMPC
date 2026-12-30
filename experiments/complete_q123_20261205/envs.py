"""RK4 physical plants and bounded, symmetric process-noise sampling."""

from pathlib import Path
import numpy as np
from scipy.stats import chi2


def rk4(rhs, x, u, dt, substeps=4):
    value = np.array(x, dtype=np.float64, copy=True)
    step = dt / substeps
    for _ in range(substeps):
        a = rhs(value, u)
        b = rhs(value + step * a / 2, u)
        c = rhs(value + step * b / 2, u)
        d = rhs(value + step * c, u)
        value += step * (a + 2 * b + 2 * c + d) / 6
    return value


def bounded_noise(rng, shape, sigma, radius_units=3.0):
    n = shape[-1]
    radius = radius_units * np.sqrt(n)
    variance = chi2.cdf(radius ** 2, n + 2) / chi2.cdf(radius ** 2, n)
    draws = rng.standard_normal(shape)
    flat = draws.reshape(-1, n)
    rejected = np.linalg.norm(flat, axis=1) > radius
    while np.any(rejected):
        flat[rejected] = rng.standard_normal((int(rejected.sum()), n))
        rejected = np.linalg.norm(flat, axis=1) > radius
    return sigma / np.sqrt(variance) * draws


class ScalarPlant:
    def __init__(self, name, config):
        self.name, self.config = name, config
        self.n, self.m, self.dt = 2, 1, config["dt"]
        self.limit = np.asarray(config["input_limits"])
        self.safe_low, self.safe_high = np.asarray(config["safe_low"]), np.asarray(config["safe_high"])
        self.Gamma = np.r_[np.eye(2), -np.eye(2)]
        self.gamma = np.r_[self.safe_high, -self.safe_low]

    def acceleration(self, x):
        p = self.config["constants"]
        if self.name == "duffing":
            return -p["c"] * x[..., 1] - p["k1"] * x[..., 0] - p["k3"] * x[..., 0] ** 3
        return p["g"] / p["l"] * np.sin(x[..., 0]) - p["b"] * x[..., 1]

    def input_coefficient(self):
        if self.name == "duffing":
            return 1.0
        p = self.config["constants"]
        return 1 / (p["mass"] * p["l"] ** 2)

    def rhs(self, x, u):
        return np.stack((x[..., 1], self.acceleration(x) + self.input_coefficient() * u[..., 0]), axis=-1)

    def step(self, x, u, noise=None):
        value = rk4(self.rhs, x, u, self.dt)
        return value if noise is None else value + noise

    def reference(self, steps, amplitude=None, frequency=None, phase=0):
        amplitude = amplitude if amplitude is not None else self.config.get("reference_angle_amplitude", 0.60)
        frequency = frequency if frequency is not None else self.config.get("reference_frequency_hz", 0.20)
        time = np.arange(steps) * self.dt
        angle = 2 * np.pi * frequency * time + phase
        return np.stack((amplitude * np.sin(angle), amplitude * 2 * np.pi * frequency * np.cos(angle)), axis=-1)


class PandaPlant:
    """FCI-style gravity-compensated torque with physical inertia and Coriolis."""

    def __init__(self, config):
        import pybullet as pb
        import pybullet_data
        self.pb, self.config = pb, config
        self.client = pb.connect(pb.DIRECT)
        pb.setGravity(*config["gravity"], physicsClientId=self.client)
        self.urdf_path = Path(pybullet_data.getDataPath()) / config["urdf"]
        self.robot = pb.loadURDF(str(self.urdf_path), useFixedBase=True, physicsClientId=self.client)
        self.movable = [j for j in range(pb.getNumJoints(self.robot, physicsClientId=self.client))
                        if pb.getJointInfo(self.robot, j, physicsClientId=self.client)[3] >= 0]
        self.fingers = np.zeros(len(self.movable) - 7)
        self.n, self.m, self.dt = 14, 7, config["dt"]
        self.scale = np.asarray(config["torque_scale"])
        self.limit = np.asarray(config["input_limits"])

    def mass_coriolis(self, x):
        q = np.r_[x[:7], self.fingers].tolist()
        velocity = np.r_[x[7:], self.fingers].tolist()
        zero = np.zeros(len(q)).tolist()
        mass = np.asarray(self.pb.calculateMassMatrix(self.robot, q, physicsClientId=self.client))[:7, :7]
        total = np.asarray(self.pb.calculateInverseDynamics(
            self.robot, q, velocity, zero, physicsClientId=self.client))[:7]
        gravity = np.asarray(self.pb.calculateInverseDynamics(
            self.robot, q, zero, zero, physicsClientId=self.client))[:7]
        return mass, total - gravity

    def rhs(self, x, physical_torque):
        mass, coriolis = self.mass_coriolis(x)
        return np.r_[x[7:], np.linalg.solve(mass, physical_torque - coriolis)]

    def step(self, x, physical_torque, noise=None):
        value = rk4(self.rhs, x, physical_torque, self.dt)
        return value if noise is None else value + noise

    def exploration_torque(self, x, reference, acceleration, rng, time):
        """Smooth trajectory tracking plus multi-frequency and random exploration."""
        mass, coriolis = self.mass_coriolis(x)
        target_acceleration = acceleration + 36 * (reference[:7] - x[:7]) + 12 * (reference[7:] - x[7:])
        phases = np.arange(7)
        wave = np.sin(2 * np.pi * 0.7 * time + phases) + 0.5 * np.sin(2 * np.pi * 1.3 * time + phases)
        exploration_acceleration = 0.5 * (wave / 1.5 + 0.1 * rng.standard_normal(7))
        excitation = np.clip(mass @ exploration_acceleration, -0.05*self.scale, 0.05*self.scale)
        return np.clip(mass @ target_acceleration + coriolis + excitation, -self.limit, self.limit)

    def reference(self, task, steps, amplitude=1.0, frequency=1.0):
        """Generate smooth Cartesian Eight/Star targets and offline IK states."""
        pb = self.pb
        home = np.asarray(self.config["home_q"])
        if task == "boundary":
            time = np.arange(steps)*self.dt
            phase = 2*np.pi*0.08*frequency*time[:, None]+np.arange(7)[None]*0.35
            width = np.asarray(self.config["safe_angle_halfwidth"])*min(amplitude, 1.0)*0.95
            positions = home+width*np.sin(phase)
            velocities = width*(2*np.pi*0.08*frequency)*np.cos(phase)
            accelerations = -width*(2*np.pi*0.08*frequency)**2*np.sin(phase)
            return np.c_[positions, velocities], accelerations, np.empty((steps, 0))
        for index, joint in enumerate(self.movable):
            pb.resetJointState(self.robot, joint, home[index] if index < 7 else 0,
                               physicsClientId=self.client)
        tip = next(j for j in range(pb.getNumJoints(self.robot, physicsClientId=self.client))
                   if pb.getJointInfo(self.robot, j, physicsClientId=self.client)[12] == b"panda_grasptarget")
        pose = pb.getLinkState(self.robot, tip, computeForwardKinematics=True, physicsClientId=self.client)
        center, orientation = np.asarray(pose[4]), pose[5]
        time = np.arange(steps)*self.dt
        phase = 2*np.pi*0.08*frequency*time
        if task == "eight":
            offset = np.stack((0.035*np.sin(phase), 0.025*np.sin(2*phase),
                               0.01*np.sin(phase)), axis=-1)
        elif task == "star":
            # Smooth five-lobed star, avoiding piecewise corner acceleration.
            radius = 0.03+0.01*np.cos(5*phase)
            offset = np.stack((radius*np.cos(phase)-radius[0],
                               radius*np.sin(phase), 0.008*np.sin(2*phase)), axis=-1)
        else:
            raise ValueError(task)
        targets = center+amplitude*offset
        positions = []
        for target in targets:
            solution = np.asarray(pb.calculateInverseKinematics(
                self.robot, tip, target.tolist(), orientation,
                maxNumIterations=200, residualThreshold=1e-9, physicsClientId=self.client))[:7]
            positions.append(solution)
            for joint in range(7):
                pb.resetJointState(self.robot, joint, solution[joint], physicsClientId=self.client)
        positions = np.asarray(positions)
        velocities = np.gradient(positions, self.dt, axis=0, edge_order=2)
        accelerations = np.gradient(velocities, self.dt, axis=0, edge_order=2)
        return np.c_[positions, velocities], accelerations, targets

    def close(self):
        self.pb.disconnect(self.client)


def make_dataset(plant, counts, steps, sigma, seed):
    """Generate complete independent trajectory splits under smooth excitation."""
    rng = np.random.default_rng(seed)
    count = counts
    states = np.zeros((count, steps + 1, 2))
    controls = np.zeros((count, steps, 1))
    valid = np.zeros((count, steps), dtype=bool)
    terminations = 0
    for episode in range(count):
        amplitude = rng.uniform(0.1, 0.9 if plant.name == "duffing" else 0.65)
        frequency = rng.uniform(0.08, 0.55)
        phase = rng.uniform(-np.pi, np.pi)
        reference = plant.reference(steps + 1, amplitude, frequency, phase)
        states[episode, 0] = reference[0] + rng.uniform(-0.15, 0.15, 2)
        draws = bounded_noise(rng, (steps, 2), sigma)
        excitation_phase = rng.uniform(-np.pi, np.pi)
        for k in range(steps):
            x = states[episode, k]
            target_acc = -(2 * np.pi * frequency) ** 2 * reference[k, 0]
            feedback = 16 * (reference[k, 0] - x[0]) + 7 * (reference[k, 1] - x[1])
            excitation = 0.20 * plant.limit[0] * (
                np.sin(0.13 * k + excitation_phase) + 0.25 * rng.standard_normal())
            u = np.clip((target_acc - plant.acceleration(x) + feedback)
                        / plant.input_coefficient() + excitation, -plant.limit[0], plant.limit[0])
            controls[episode, k, 0] = u
            states[episode, k + 1] = plant.step(x, np.array([u]), draws[k])
            valid[episode, k] = True
            following = states[episode, k + 1]
            if np.any(following < plant.config["domain_low"]) or np.any(following > plant.config["domain_high"]):
                terminations += 1
                break
    return dict(states=states, controls=controls, valid=valid,
                terminated_episodes=np.array(terminations), seed=np.array(seed), sigma=np.array(sigma))
