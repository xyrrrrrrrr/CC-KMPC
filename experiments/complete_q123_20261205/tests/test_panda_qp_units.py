"""Independent optimality checks for fixed Panda QP variable units."""

import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from controllers import SoftQP, HardQPInfeasible
from panda_qp_units import FixedInputUnits, DirectHardQP


def test_fixed_units_active_constraint_optimum_and_persistent_updates():
    diagonal = np.geomspace(1e-5, 1, 7)
    desired = np.full(7, 0.4)
    G = np.zeros((1, 7));G[0, :2] = [0.003, 0.002]
    b, low, high = np.array([0.0002]), -np.ones(7), np.ones(7)
    qp = FixedInputUnits(SoftQP(7, 1))
    fixed = None
    for multiplier in (1.0, 1.3):
        weights = multiplier*diagonal
        H, f = np.diag(weights), -weights*desired
        inverse_g = G[0]/weights
        lagrange = (G[0]@desired-b[0])/(G[0]@inverse_g)
        expected = desired-inverse_g*lagrange
        action, slack, _ = qp.solve(H, f, G, b, low, high)
        np.testing.assert_allclose(action, expected, atol=1e-6)
        assert slack[0] < 1e-8
        if fixed is None:
            fixed = qp.diagonal.copy()
        else:
            np.testing.assert_array_equal(qp.diagonal, fixed)
    assert qp.setup_count == 1 and qp.update_count == 1
    assert qp.inner.solver.adaptive_rho_interval_used == 25
    direct = DirectHardQP(7, 1)
    action = direct.solve(np.diag(diagonal), -diagonal*desired, G, b, low, high)[0]
    np.testing.assert_allclose(action, expected, atol=1e-6)


def test_fixed_units_infeasible_hard_filter_retains_status():
    qp = FixedInputUnits(SoftQP(7, 1, hard=True), np.geomspace(0.1, 100, 7))
    G = np.zeros((1, 7));G[0, 0] = 1
    with pytest.raises(HardQPInfeasible):
        qp.solve(np.diag(np.geomspace(1e-5, 1, 7)), np.zeros(7), G,
                 np.array([-2.0]), -np.ones(7), np.ones(7))
    direct = DirectHardQP(7, 1)
    with pytest.raises(HardQPInfeasible):
        direct.solve(np.diag(np.geomspace(1e-5, 1, 7)), np.zeros(7), G,
                     np.array([-2.0]), -np.ones(7), np.ones(7))
