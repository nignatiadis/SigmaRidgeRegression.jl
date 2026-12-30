"""Fast checks for the Midway task layout and the matched experiments."""
import unittest
from pathlib import Path

import numpy as np

from designs import SETTINGS, simulate
from pilot import batch, fold_ids


class SimulationTests(unittest.TestCase):
    def test_array(self):
        script = Path(__file__).with_name("midway3.sbatch").read_text()
        self.assertIn("#SBATCH --array=0-799\n", script)
        jobs = [job for task in range(800) for job in batch(task)]
        expected = {(rep, name, i) for rep in range(400)
                    for name, settings in SETTINGS.items() for i in range(len(settings))}
        self.assertEqual(len(jobs), 28800)
        self.assertEqual(set(jobs), expected)

    def test_zero_rows(self):
        for i in range(len(SETTINGS["main"])):
            original = simulate("main", i, 0, smoke=True)
            augmented = simulate("zeros", i, 0, smoke=True)
            n = len(original.y)
            np.testing.assert_array_equal(augmented.X[:n], original.X)
            np.testing.assert_array_equal(augmented.y[:n], original.y)
            self.assertFalse(augmented.X[n:].any() or augmented.y[n:].any())
            np.testing.assert_array_equal(augmented.bayes, original.bayes)
            self.assertAlmostEqual(2 * augmented.risk(original.bayes), original.risk(original.bayes))
            folds = fold_ids("main", n, 2026)
            np.testing.assert_array_equal(fold_ids("zeros", 2*n, 2026), np.tile(folds, 2))

    def test_controls(self):
        for i in (0, 1):
            original = simulate("main", 14 + 5*i, 0, smoke=True)
            for name, scale in (("random", .5), ("small", .52)):
                sample = simulate(name, i, 0, smoke=True)
                np.testing.assert_array_equal(sample.beta, original.beta)
                self.assertAlmostEqual(sample.risk(sample.beta), 25 * scale)
                self.assertEqual(len(sample.y), 2 * len(original.y))
            wide = simulate("wide", i, 0)
            np.testing.assert_allclose(np.diag(wide.covariance), 1)
            self.assertAlmostEqual(wide.covariance[120, 121], .95 if i else 0.)
            self.assertAlmostEqual(wide.covariance[129, 130], 0.)


if __name__ == "__main__":
    unittest.main()
