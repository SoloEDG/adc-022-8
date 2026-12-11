"""Tests for noise-multiplier calibration against independent oracles."""
import json
import math
import os
import subprocess
import sys
import time
import unittest

from dptrain.account import DEFAULT_ORDERS, epsilon_fixed
from dptrain.calibrate import (
    CalibrationError,
    CalibrationResult,
    build_plan_engine,
    calibrate_sigma,
    epsilon_for_plan,
    normalize_rates,
)

from calibration_plans import (
    DELTA,
    PLANS,
    SIGMA_MAX,
    TARGET_EPSILON,
    all_plan_names,
    bare_rates,
)
from reference_calibrator import (
    decimal_epsilon,
    reference_calibrate,
    reference_epsilon,
)

SIGMA_REL_TOL = 1e-4
EPSILON_GAP_TOL = 1e-6


class TestCalibrationAgainstReference(unittest.TestCase):
    """The five required plan families: fixed, rising, falling, sparse, failed."""

    def test_all_five_plans_meet_acceptance_bounds(self):
        for name in all_plan_names():
            with self.subTest(plan=name):
                label, rates = PLANS[name]
                result = calibrate_sigma(
                    TARGET_EPSILON, DELTA, rates, sigma_max=SIGMA_MAX
                )
                ref_sigma = reference_calibrate(
                    TARGET_EPSILON, DELTA, rates, sigma_max=SIGMA_MAX
                )
                rel_err = abs(result.sigma - ref_sigma) / ref_sigma
                self.assertLessEqual(
                    rel_err, SIGMA_REL_TOL,
                    "sigma rel error %.3e for %s" % (rel_err, name),
                )

                # Reported epsilon must stay within target and close to it.
                self.assertLessEqual(result.actual_epsilon, TARGET_EPSILON)
                self.assertLessEqual(
                    TARGET_EPSILON - result.actual_epsilon, EPSILON_GAP_TOL,
                    "epsilon gap too large for %s" % name,
                )
                self.assertLessEqual(result.sigma, SIGMA_MAX)
                self.assertEqual(result.steps, len(rates))

    def test_reported_epsilon_matches_both_independent_oracles(self):
        for name in all_plan_names():
            with self.subTest(plan=name):
                _label, rates = PLANS[name]
                result = calibrate_sigma(
                    TARGET_EPSILON, DELTA, rates, sigma_max=SIGMA_MAX
                )
                eps_scalar = reference_epsilon(rates, result.sigma, DELTA)
                eps_decimal = decimal_epsilon(rates, result.sigma, DELTA)
                self.assertLess(
                    abs(result.actual_epsilon - eps_scalar), 1e-9,
                    "scalar oracle mismatch for %s" % name,
                )
                # Decimal oracle is high precision; float64 report tracks it.
                self.assertLess(
                    abs(result.actual_epsilon - eps_decimal), 1e-8,
                    "decimal oracle mismatch for %s" % name,
                )
                # And the decimal oracle itself must confirm the target holds.
                self.assertLessEqual(eps_decimal, TARGET_EPSILON + 1e-12)

    def test_sigma_is_minimal(self):
        for name in all_plan_names():
            with self.subTest(plan=name):
                _label, rates = PLANS[name]
                result = calibrate_sigma(
                    TARGET_EPSILON, DELTA, rates, sigma_max=SIGMA_MAX
                )
                smaller = result.sigma * (1.0 - 1e-6)
                self.assertGreater(
                    reference_epsilon(rates, smaller, DELTA), TARGET_EPSILON,
                    "a smaller multiplier already meets the target for %s" % name,
                )

    def test_fixed_plan_matches_legacy_fixed_accountant(self):
        result = calibrate_sigma(TARGET_EPSILON, DELTA, bare_rates("fixed"),
                                 sigma_max=SIGMA_MAX)
        q = bare_rates("fixed")[0]
        steps = len(bare_rates("fixed"))
        legacy = epsilon_fixed(q, result.sigma, steps, DELTA)
        self.assertLess(abs(legacy - result.actual_epsilon), 1e-12)

    def test_failed_steps_are_charged_like_committed_ones(self):
        rates = PLANS["failed"][1]
        stripped = [(q, False) for q, _failed in rates]
        a = calibrate_sigma(TARGET_EPSILON, DELTA, rates, sigma_max=SIGMA_MAX)
        b = calibrate_sigma(TARGET_EPSILON, DELTA, stripped, sigma_max=SIGMA_MAX)
        self.assertEqual(a.sigma, b.sigma)
        self.assertEqual(a.failed_steps, 3)
        self.assertEqual(a.charged_steps, 8)
        # Explicit failed flag must change the accounting vs. dropping a step.
        dropped = [(q, False) for q, failed in rates if not failed]
        c = calibrate_sigma(TARGET_EPSILON, DELTA, dropped, sigma_max=SIGMA_MAX)
        self.assertNotAlmostEqual(a.sigma, c.sigma)

    def test_zero_rate_steps_release_nothing(self):
        rates = PLANS["sparse"][1]
        active = [(q, f) for q, f in rates if q > 0.0]
        a = calibrate_sigma(TARGET_EPSILON, DELTA, rates, sigma_max=SIGMA_MAX)
        b = calibrate_sigma(TARGET_EPSILON, DELTA, active, sigma_max=SIGMA_MAX)
        self.assertEqual(a.sigma, b.sigma)
        self.assertEqual(a.steps, len(rates))
        self.assertEqual(a.charged_steps, len(active))
        # Zero-releasing steps carry no RDP; the composed epsilon equals the
        # pure conversion floor log(1/delta)/(alpha-1), independent of sigma.
        silent = epsilon_for_plan([0.0, 0.0], 1.0, DELTA)
        floor = min(
            math.log(1.0 / DELTA) / (alpha - 1.0) for alpha in DEFAULT_ORDERS
        )
        self.assertAlmostEqual(silent, floor, places=12)


class TestUnreachableTargetsFailExplicitly(unittest.TestCase):
    def test_cap_violation_raises(self):
        # 40 heavy steps cannot be covered within sigma 20 at epsilon 0.2.
        with self.assertRaises(CalibrationError) as ctx:
            calibrate_sigma(0.2, DELTA, [0.5] * 40, sigma_max=SIGMA_MAX)
        self.assertIn("unreachable", str(ctx.exception))
        self.assertIn("sigma_max", str(ctx.exception))

    def test_tight_cap_raises_instead_of_clamping(self):
        # A target reachable at sigma ~1.5 must fail when the cap is 0.5.
        with self.assertRaises(CalibrationError):
            calibrate_sigma(TARGET_EPSILON, DELTA, bare_rates("fixed"),
                            sigma_max=0.5)

    def test_infinite_sigma_floor_raises(self):
        floor = math.log(1.0 / DELTA) / (max(DEFAULT_ORDERS) - 1)
        with self.assertRaises(CalibrationError) as ctx:
            calibrate_sigma(floor, DELTA, bare_rates("fixed"), sigma_max=SIGMA_MAX)
        self.assertIn("floor", str(ctx.exception))

    def test_empty_or_silent_plan_raises(self):
        with self.assertRaises(CalibrationError):
            calibrate_sigma(1.0, DELTA, [])
        with self.assertRaises(CalibrationError):
            calibrate_sigma(1.0, DELTA, [0.0, 0.0])

    def test_non_positive_target_raises(self):
        with self.assertRaises(CalibrationError):
            calibrate_sigma(0.0, DELTA, [0.1])
        with self.assertRaises(CalibrationError):
            calibrate_sigma(-1.0, DELTA, [0.1])

    def test_malformed_arguments_raise_value_error(self):
        with self.assertRaises(ValueError):
            normalize_rates([1.1])
        with self.assertRaises(ValueError):
            normalize_rates([-0.1])
        with self.assertRaises(ValueError):
            calibrate_sigma(1.0, 0.0, [0.1])
        with self.assertRaises(ValueError):
            calibrate_sigma(1.0, DELTA, [0.1], sigma_max=0.0)
        with self.assertRaises(ValueError):
            calibrate_sigma(1.0, DELTA, [0.1], orders=(1, 2, 3))


class TestCalibrationProperties(unittest.TestCase):
    def test_monotone_in_target(self):
        rates = bare_rates("rising")
        sigmas = [
            calibrate_sigma(e, DELTA, rates, sigma_max=SIGMA_MAX).sigma
            for e in (0.5, 1.0, 2.0, 4.0)
        ]
        self.assertEqual(sigmas, sorted(sigmas, reverse=True))
        self.assertGreater(sigmas[0], sigmas[-1])

    def test_deterministic(self):
        rates = PLANS["failed"][1]
        a = calibrate_sigma(TARGET_EPSILON, DELTA, rates, sigma_max=SIGMA_MAX)
        b = calibrate_sigma(TARGET_EPSILON, DELTA, rates, sigma_max=SIGMA_MAX)
        self.assertEqual(a, b)
        self.assertIsInstance(a, CalibrationResult)
        self.assertEqual(set(a.as_dict()), {
            "ok", "sigma", "target_epsilon", "actual_epsilon", "epsilon_gap",
            "delta", "sigma_max", "steps", "charged_steps", "failed_steps", "orders",
        })

    def test_full_batch_group(self):
        result = calibrate_sigma(1.0, DELTA, [1.0, 1.0, 0.5], sigma_max=SIGMA_MAX)
        ref = reference_calibrate(1.0, DELTA, [1.0, 1.0, 0.5], sigma_max=SIGMA_MAX)
        self.assertLess(abs(result.sigma - ref) / ref, SIGMA_REL_TOL)
        self.assertLessEqual(result.actual_epsilon, 1.0)

    def test_runs_well_under_time_budget(self):
        # Median calibration for the largest plan must be far below the 2 s
        # budget; 9 repetitions make the median robust on shared runners.
        rates = PLANS["failed"][1]
        timings = []
        for _ in range(9):
            t0 = time.perf_counter()
            calibrate_sigma(TARGET_EPSILON, DELTA, rates, sigma_max=SIGMA_MAX)
            timings.append(time.perf_counter() - t0)
        median = sorted(timings)[len(timings) // 2]
        self.assertLess(median, 0.5)

    def test_prebuilt_engine_reuses_tables_and_validates_arguments(self):
        rates = PLANS["rising"][1]
        engine = build_plan_engine(rates, DELTA)
        a = calibrate_sigma(TARGET_EPSILON, DELTA, rates, sigma_max=SIGMA_MAX)
        b = calibrate_sigma(TARGET_EPSILON, DELTA, rates, sigma_max=SIGMA_MAX,
                            engine=engine)
        self.assertEqual(a.sigma, b.sigma)
        with self.assertRaises(ValueError):
            calibrate_sigma(TARGET_EPSILON, 1e-6, rates,
                            sigma_max=SIGMA_MAX, engine=engine)
        with self.assertRaises(CalibrationError):
            build_plan_engine([0.0, 0.0], DELTA)


class TestCalibrateCli(unittest.TestCase):
    def _run(self, *args):
        env = dict(os.environ)
        env["PYTHONPATH"] = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        return subprocess.run(
            [sys.executable, "-m", "dptrain", "calibrate", *args],
            capture_output=True, text=True, env=env,
            cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        )

    def test_cli_success_json(self):
        proc = self._run(
            "--epsilon", "2.0", "--delta", "1e-5",
            "--rates", "0.1,0.2:1,0.15,0.3", "--sigma-max", "20",
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        payload = json.loads(proc.stdout)
        self.assertTrue(payload["ok"])
        self.assertLessEqual(payload["actual_epsilon"], payload["target_epsilon"])
        self.assertEqual(payload["failed_steps"], 1)

    def test_cli_unreachable_exits_nonzero_without_sigma(self):
        proc = self._run(
            "--epsilon", "0.01", "--delta", "1e-5",
            "--rates", "0.5,0.5,0.5", "--sigma-max", "20",
        )
        self.assertNotEqual(proc.returncode, 0)
        payload = json.loads(proc.stderr)
        self.assertFalse(payload["ok"])
        self.assertNotIn("sigma", payload)
        self.assertIn("error", payload)


if __name__ == "__main__":
    unittest.main()
