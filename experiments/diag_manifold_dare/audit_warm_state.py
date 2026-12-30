"""Differentiate the simulator and the shifted LQT input buffer together."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from run_manifold import FINITE, MANIFOLD, STEP, PhysicalCase, write_json
from run_closed_loop import Panda, load_references, spectral_radius


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    panda = Panda()
    rows = []
    try:
        refs = load_references(args.prior, panda)
        mean = np.concatenate([ref for ref, _, _ in refs.values()]).mean(0)
        previous = json.loads((args.prior / "step0.json").read_text())
        for record in previous["dare"]:
            case = PhysicalCase(record, panda, mean if record["system"] == "franka" else np.zeros(2))
            static_ref = np.repeat(case.reference[None, :], 6, axis=0)
            for method in (MANIFOLD, FINITE):
                ctl = case.controller(method, 5)
                anchor = np.r_[case.reference, ctl.u_warm.ravel()]

                def closed(state):
                    ctl.reset()
                    x = state[:case.n]
                    ctl.u_warm = state[case.n:].reshape(5, case.m).copy()
                    u = ctl.compute_control(x, static_ref)
                    return np.r_[case.plant(x, u), ctl.u_warm.ravel()]

                radii, physical_radii = [], []
                for delta in (STEP, 2 * STEP):
                    a = np.column_stack([
                        (closed(anchor + q) - closed(anchor - q)) / (2 * delta)
                        for q in delta * np.eye(len(anchor))
                    ])
                    radii.append(spectral_radius(a))
                    physical_radii.append(spectral_radius(a[:case.n, :case.n]))
                row = dict(system=case.system, mode=case.mode, method=method, steps=[STEP, 2 * STEP],
                           rho_sim_with_warm=radii, rho_sim_fixed_warm=physical_radii,
                           warm_drift_norm=float(np.linalg.norm((closed(anchor)-anchor)[case.n:])))
                rows.append(row)
                print(row, flush=True)
        write_json(args.output / "warm_state.json", rows)
    finally:
        panda.close()


if __name__ == "__main__":
    main()

