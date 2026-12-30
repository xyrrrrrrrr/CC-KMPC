"""Check physical disturbance scaling and pairing independently of control gains."""
import unittest
import numpy as np
from tsmc_control_validate import plant_step, scenarios


class SweepChecks(unittest.TestCase):
    def test_continuous_mismatch_preserves_original_plants(self):
        x, u, noise = np.array([.35, -.4]), np.array([2.]), np.array([.01, -.02])
        for m, g, b in [(0., 9.8, 1.), (1., 11.76, .7), (2., 13.72, .4)]:
            expected = x+.02*np.array([x[1], -g*np.sin(x[0])-b*x[1]+np.cos(x[0])*u[0]])+noise
            np.testing.assert_allclose(plant_step(x, u, noise, m), expected, atol=1e-15)
        base = plant_step(x, u, noise, 0.)
        np.testing.assert_allclose(plant_step(x, u, noise, 2.)-base,
                                   2*(plant_step(x, u, noise, 1.)-base), atol=1e-15)

    def test_noise_and_initial_conditions_are_paired_across_amplitudes(self):
        a = scenarios(42, 16, 400, .02, 'tracking', 0.)
        b = scenarios(42, 16, 400, .04, 'tracking', 2.)
        zero = scenarios(42, 16, 400, 0., 'tracking', 1.)
        np.testing.assert_array_equal(a['initial'], b['initial'])
        np.testing.assert_array_equal(a['reference'], b['reference'])
        np.testing.assert_array_equal(2*a['noise'], b['noise'])
        np.testing.assert_array_equal(zero['noise'], np.zeros_like(zero['noise']))
        self.assertLessEqual(np.max(np.abs(b['noise']/(.04*np.array([np.pi, 8.])))), np.sqrt(3))


if __name__ == '__main__':
    unittest.main()
