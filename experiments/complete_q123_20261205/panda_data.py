"""Collect compact torque-interface Panda trajectories for the subsequent phase."""

import argparse
import json
from pathlib import Path
import numpy as np
import yaml

from envs import PandaPlant, bounded_noise


def collect(config, output, episodes=2, steps=100, seed=2026120510):
    plant = PandaPlant(config)
    rng = np.random.default_rng(seed)
    arrays, episode_metadata = {}, []
    try:
        for episode in range(episodes):
            task = ("eight", "star", "boundary")[episode % 3]
            amplitude = (0.6, 0.8, 1.0, 1.1)[episode % 4]
            frequency = (0.5, 0.8, 1.0)[episode % 3]
            references, accelerations, targets = plant.reference(task, steps+1, amplitude, frequency)
            x = references[0].copy()
            x += np.r_[rng.uniform(-0.02, 0.02, 7), np.zeros(7)]
            states, actions = [x], []
            noise = bounded_noise(rng, (steps, 14), config["train_sigma"])
            home = np.asarray(config["home_q"])
            low = home-np.asarray(config["safe_angle_halfwidth"])
            high = home+np.asarray(config["safe_angle_halfwidth"])
            domain_exit = False
            for k in range(steps):
                torque = plant.exploration_torque(x, references[k], accelerations[k], rng, k*plant.dt)
                x = plant.step(x, torque, noise[k])
                states.append(x)
                actions.append(torque)
                if (not np.isfinite(x).all() or np.any(x[:7] < low-0.1)
                        or np.any(x[:7] > high+0.1) or np.max(np.abs(x[7:])) > 3):
                    domain_exit = True
                    break
            count = len(actions)
            arrays["states_%d" % episode] = np.asarray(states)
            arrays["physical_torque_%d" % episode] = np.asarray(actions)
            arrays["normalized_torque_%d" % episode] = np.asarray(actions)/plant.scale
            arrays["references_%d" % episode] = references[:count+1]
            arrays["targets_%d" % episode] = targets[:count+1]
            episode_metadata.append(dict(task=task, amplitude=amplitude, frequency=frequency,
                                         steps=count, domain_exit=domain_exit))
    finally:
        plant.close()
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **arrays)
    info = dict(seed=seed, torque_scale=config["torque_scale"],
                input_semantics=config["input_semantics"], episodes=episode_metadata,
                role="backend/data-collection smoke, not Phase 3 evaluation")
    output.with_suffix(".json").write_text(json.dumps(info, indent=2))
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--episodes", type=int, default=2)
    parser.add_argument("--steps", type=int, default=100)
    args = parser.parse_args()
    cfg = yaml.safe_load((Path(__file__).parent/"configs/initial.yaml").read_text())["systems"]["franka"]
    print(json.dumps(collect(cfg, args.output, args.episodes, args.steps), indent=2))
