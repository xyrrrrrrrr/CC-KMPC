"""Physical unit conversion and high-dimensional online inference checks."""

import sys
from pathlib import Path
import numpy as np
import torch
import yaml
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from phase2_5_panda import PandaCoordinates
from models import MeanModel, NumpyModel, NumpyCovariance
from controllers import KMPC

ROOT = Path(__file__).resolve().parents[1]


def test_panda_centered_state_and_torque_cost_equivalence():
    config = yaml.safe_load((ROOT/"configs/initial.yaml").read_text())["systems"]["franka"]
    config["safe_low"] = [-0.4]*7+[-1.0]*7
    config["safe_high"] = [0.4]*7+[1.0]*7
    config["torque_scale"] = [1.0, 1.2, 1.0, 0.5, 0.02, 0.02, 0.01]
    plant = PandaCoordinates(config)
    try:
        x = np.r_[np.linspace(-0.02, 0.02, 7), np.linspace(-0.04, 0.04, 7)]
        u = np.linspace(-0.05, 0.05, 7)
        expected = plant.physics.step(x+plant.offset, u*plant.scale)-plant.offset
        np.testing.assert_allclose(plant.step(x, u), expected, atol=1e-13)
        physical_cost = np.sum(np.asarray(config["r_diagonal"])*(u*plant.scale)**2)
        normalized_cost = np.sum(np.asarray(plant.config["r_diagonal"])*u**2)
        np.testing.assert_allclose(physical_cost, normalized_cost, rtol=1e-14)
        np.testing.assert_allclose(plant.step(np.zeros(14), np.zeros(7)), 0, atol=1e-12)
    finally:
        plant.close()


def test_fourteen_state_seven_input_jacobian_and_cached_controller():
    config = yaml.safe_load((ROOT/"configs/initial.yaml").read_text())
    cfg = config["systems"]["franka"]
    cfg.update(safe_low=[-0.4]*7+[-1.0]*7, safe_high=[0.4]*7+[1.0]*7,
               domain_low=[-0.6]*7+[-3]*7, domain_high=[0.6]*7+[3]*7)
    plant = PandaCoordinates(cfg)
    try:
        torch.manual_seed(11)
        model = MeanModel(14, 7, 46, "control-lifted").double()
        with torch.no_grad():
            model.A.weight[:7, 7:14] = 0.02*torch.eye(7)
            model.B[7:14] = 0.05*torch.eye(7)
        nm = NumpyModel(model)
        x = np.linspace(-0.01, 0.01, 14)
        finite = np.stack([(nm.lift(x+1e-5*np.eye(14)[i])[14:]
                            - nm.lift(x-1e-5*np.eye(14)[i])[14:])/2e-5 for i in range(14)], axis=-1)
        np.testing.assert_allclose(nm.jacobian(x), finite, atol=1e-8)
        controller = KMPC(nm, NumpyCovariance(constant=1e-6*np.eye(46)),
                          plant, config["controller"], ood=True)
        for _ in range(2):
            action = controller.compute(x, np.zeros((6, 14)))
            assert np.isfinite(action).all() and np.all(np.abs(action) <= plant.limit)
        assert controller.qp.setup_count == 1 and controller.qp.update_count == 1
    finally:
        plant.close()
