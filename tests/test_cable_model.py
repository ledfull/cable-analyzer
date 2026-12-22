import unittest

import numpy as np

from cable_model import estimate_characteristic_impedance


def line_input_impedance(zc, tanh_gamma_l, load):
    return zc * (load + zc * tanh_gamma_l) / (zc + load * tanh_gamma_l)


class CharacteristicImpedanceTests(unittest.TestCase):
    def setUp(self):
        self.frequency = np.array([145e6, 146e6, 147e6])
        self.zc = 75.0 + 0j
        self.t = np.array([0.30 + 0.20j, 0.25 + 0.18j, 0.20 + 0.15j])

    def make_measurements(self, capacitance_pf=0.0, inductance_nh=0.0):
        omega = 2 * np.pi * self.frequency
        if capacitance_pf:
            load_open = 1 / (1j * omega * capacitance_pf * 1e-12)
        else:
            load_open = np.full(self.frequency.shape, np.inf + 0j)
        load_short = 1j * omega * inductance_nh * 1e-9
        z_open = np.empty(self.frequency.shape, dtype=complex)
        z_short = np.empty(self.frequency.shape, dtype=complex)
        for i in range(len(self.frequency)):
            if np.isinf(load_open[i].real) or np.isinf(load_open[i].imag):
                # Exact limiting expression for an open termination.
                z_open[i] = self.zc / self.t[i]
            else:
                z_open[i] = line_input_impedance(self.zc, self.t[i], load_open[i])
            z_short[i] = line_input_impedance(self.zc, self.t[i], load_short[i])
        return z_open, z_short

    def assert_recovers(self, capacitance_pf, inductance_nh):
        z_open, z_short = self.make_measurements(capacitance_pf, inductance_nh)
        estimate = estimate_characteristic_impedance(
            z_open, z_short, self.frequency, capacitance_pf, inductance_nh
        )
        np.testing.assert_allclose(estimate.real, 75.0, rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(estimate.imag, 0.0, atol=1e-8)

    def test_ideal_open_and_short(self):
        self.assert_recovers(0.0, 0.0)

    def test_open_capacitance_only(self):
        self.assert_recovers(0.3, 0.0)

    def test_short_inductance_only(self):
        self.assert_recovers(0.0, 1.2)

    def test_both_termination_parasitics(self):
        self.assert_recovers(0.3, 1.2)

    def test_rejects_negative_parasitics(self):
        with self.assertRaises(ValueError):
            estimate_characteristic_impedance(
                np.ones(3), np.ones(3), self.frequency, -0.1, 0.0
            )


if __ ( __name__ == "__main__" ):
    unittest.main()
