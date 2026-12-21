"""CPU-only contracts for the demonstration and independent evaluation."""
import unittest

import numpy as np

from scripts.repro.verify_research import image_metrics
from src.single_reference import donor_maps, recover


class ResearchChecks(unittest.TestCase):
    def test_ordering(self):
        q, r = np.random.default_rng(1).normal(size=(2, 11, 11, 9))
        ref, free, spaced = donor_maps(q, r)
        self.assertTrue(np.all(free <= spaced + 1e-12))
        self.assertTrue(np.all(spaced <= ref + 1e-12))
        self.assertTrue(np.any(free < spaced - 1e-6))

    def test_reference_always_eligible(self):
        q, r = np.random.default_rng(2).normal(size=(2, 2, 2, 5))
        ref, free, spaced = donor_maps(q, r)
        np.testing.assert_allclose(ref, free)
        np.testing.assert_allclose(ref, spaced)

    def test_repeated_donors(self):
        q = np.zeros((4, 4, 2))
        q[:, :, 0] = 1
        r = q[:, :, ::-1]
        ref, free, spaced = donor_maps(q, r)
        self.assertEqual(ref[0, 0], 1)
        self.assertEqual(free[0, 0], 0)
        # Three other corners survive. The fourth vote must come from the reference.
        self.assertEqual(spaced[0, 0], 0.25)

    def test_budget_and_no_borrowing(self):
        base, free, ref, pooled, diverse = np.random.default_rng(3).random((5, 11, 10))
        a, b = recover(base, free, ref, pooled, diverse)
        for surface in (a, b):
            self.assertTrue(np.all(surface >= free))
            self.assertTrue(np.all(surface <= np.maximum(base, free) + 1e-12))
        self.assertAlmostEqual(a.sum(), b.sum())
        for surface in recover(free, free, ref, pooled, diverse):
            np.testing.assert_array_equal(surface, free)
        for surface in recover(base, free, ref, pooled, pooled):
            np.testing.assert_array_equal(surface, free)

    def test_ranking_ties(self):
        self.assertEqual(image_metrics([(1, 1), (1, 0)]), (50., 50., 100.))
        self.assertEqual(image_metrics([(2, 1), (1, 0)]), (100., 100., 0.))
