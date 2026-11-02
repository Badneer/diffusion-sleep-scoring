import unittest

import numpy as np

from utils.evaluate_generated import distances, signal_features


class SignalMetricTests(unittest.TestCase):
    def test_power_energy_and_frequency(self):
        for length in (63, 64):
            x = np.sin(2*np.pi*3*np.arange(length)/length)[None, :]
            features = signal_features(x)
            self.assertEqual(np.argmax(features["power"][0]), 3)
            np.testing.assert_allclose(features["power"].sum(axis=1), x.var(axis=1))
            np.testing.assert_allclose(features["acf"][:, 0], 1)

    def test_distributions_ignore_order_and_detect_amplitude_change(self):
        x = np.random.default_rng(42).normal(size=(30, 64))
        reference = signal_features(x)
        self.assertTrue(all(v < 1e-12 for v in distances(reference, signal_features(x[::-1])).values()))
        changed = distances(reference, signal_features(2*x))
        self.assertGreater(changed["rms_w1"], 0)
        self.assertGreater(changed["spectral_w1_sum"], 0)
        self.assertLess(changed["acf_w1_mean"], 1e-12)
        self.assertTrue(np.isfinite(signal_features(np.ones((2, 64)))["acf"]).all())

    def test_reject_nonfinite_or_wrong_shape(self):
        for x in (np.ones(64), np.ones((0, 64)), np.array([[np.nan, 1]])):
            with self.assertRaises(ValueError):
                signal_features(x)
