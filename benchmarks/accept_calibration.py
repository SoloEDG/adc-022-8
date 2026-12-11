"""Acceptance probe for noise-multiplier calibration.

Runs the five required inclusion plans end to end and enforces every
acceptance criterion from the feature request:

* multiplier relative error vs. an independent scalar/Decimal oracle <= 1e-4;
* reported epsilon <= target with gap <= 1e-6;
* unreachable targets fail explicitly (no approximate answer);
* median wall time <= 2 s and peak memory <= 64 MiB.

Exits non-zero if any criterion is violated.

Usage: python3 benchmarks/accept_calibration.py
"""
import json
import os
import statistics
import sys
import time
import tracemalloc

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))

from dptrain.calibrate import (  # noqa: E402
    CalibrationError,
    build_plan_engine,
    calibrate_sigma,
)

from calibration_plans import (  # noqa: E402
    DELTA,
    PLANS,
    SIGMA_MAX,
    TARGET_EPSILON,
    all_plan_names,
)
from reference_calibrator import (  # noqa: E402
    decimal_epsilon,
    reference_calibrate,
    reference_epsilon,
)

SIGMA_REL_TOL = 1e-4
EPSILON_GAP_TOL = 1e-6
TIME_BUDGET_S = 2.0
MEMORY_BUDGET_MIB = 64.0
TIMING_REPEATS = 11


def main():
    failures = []
    rows = []
    medians = []
    tracemalloc.start(25)
    mem_peak = 0

    for name in all_plan_names():
        _label, rates = PLANS[name]

        # Cold call: includes one-time construction of the plan RDP tables.
        t0 = time.perf_counter()
        result = calibrate_sigma(
            TARGET_EPSILON, DELTA, rates, sigma_max=SIGMA_MAX
        )
        cold_s = time.perf_counter() - t0

        # Warm calls: tables prebuilt, only the bisection is timed.
        engine = build_plan_engine(rates, DELTA)
        timings = []
        for _ in range(TIMING_REPEATS):
            t0 = time.perf_counter()
            result = calibrate_sigma(
                TARGET_EPSILON, DELTA, rates, sigma_max=SIGMA_MAX, engine=engine
            )
            timings.append(time.perf_counter() - t0)
        _, peak = tracemalloc.get_traced_memory()
        mem_peak = max(mem_peak, peak)

        median_s = statistics.median(timings)
        medians.append(median_s)

        ref_sigma = reference_calibrate(
            TARGET_EPSILON, DELTA, rates, sigma_max=SIGMA_MAX
        )
        rel_err = abs(result.sigma - ref_sigma) / ref_sigma
        eps_scalar = reference_epsilon(rates, result.sigma, DELTA)
        eps_decimal = decimal_epsilon(rates, result.sigma, DELTA)
        gap = TARGET_EPSILON - result.actual_epsilon

        row = {
            "plan": name,
            "steps": result.steps,
            "failed_steps": result.failed_steps,
            "sigma": result.sigma,
            "reference_sigma": ref_sigma,
            "sigma_relative_error": rel_err,
            "actual_epsilon": result.actual_epsilon,
            "epsilon_gap": gap,
            "epsilon_vs_scalar_oracle": abs(result.actual_epsilon - eps_scalar),
            "epsilon_vs_decimal_oracle": abs(result.actual_epsilon - eps_decimal),
            "cold_calibration_ms": cold_s * 1000.0,
            "median_calibration_ms": median_s * 1000.0,
        }
        rows.append(row)

        if rel_err > SIGMA_REL_TOL:
            failures.append("%s: sigma rel error %.3e > %.0e"
                            % (name, rel_err, SIGMA_REL_TOL))
        if result.actual_epsilon > TARGET_EPSILON:
            failures.append("%s: epsilon %.12g exceeds target"
                            % (name, result.actual_epsilon))
        if gap > EPSILON_GAP_TOL or gap < 0.0:
            failures.append("%s: epsilon gap %.3e outside [0, %.0e]"
                            % (name, gap, EPSILON_GAP_TOL))
        if result.sigma > SIGMA_MAX:
            failures.append("%s: sigma %.6g exceeds cap" % (name, result.sigma))
        if median_s > TIME_BUDGET_S:
            failures.append("%s: median time %.3fs > %.0fs"
                            % (name, median_s, TIME_BUDGET_S))

    # Explicit-failure probes.
    bad_cases = [
        ("cap_violation", 0.2, DELTA, [0.5] * 40, SIGMA_MAX),
        ("tight_cap", TARGET_EPSILON, DELTA, PLANS["fixed"][1], 0.5),
        ("empty_plan", 1.0, DELTA, [], SIGMA_MAX),
        ("silent_plan", 1.0, DELTA, [0.0, 0.0], SIGMA_MAX),
        ("zero_target", 0.0, DELTA, [0.1] * 4, SIGMA_MAX),
    ]
    for label, eps, delta, rates, cap in bad_cases:
        try:
            calibrate_sigma(eps, delta, rates, sigma_max=cap)
        except CalibrationError:
            continue
        failures.append("%s: unreachable target did not raise" % label)

    mem_mib = mem_peak / (1024.0 * 1024.0)
    summary = {
        "target_epsilon": TARGET_EPSILON,
        "delta": DELTA,
        "sigma_max": SIGMA_MAX,
        "worst_sigma_relative_error": max(r["sigma_relative_error"] for r in rows),
        "worst_epsilon_gap": max(r["epsilon_gap"] for r in rows),
        "worst_cold_calibration_ms": max(r["cold_calibration_ms"] for r in rows),
        "worst_median_calibration_ms": max(r["median_calibration_ms"] for r in rows),
        "overall_median_calibration_ms": statistics.median(medians) * 1000.0,
        "tracemalloc_peak_mib": mem_mib,
        "memory_budget_mib": MEMORY_BUDGET_MIB,
        "failures": failures,
    }
    print(json.dumps({"summary": summary, "plans": rows}, indent=2, sort_keys=True))

    if mem_mib > MEMORY_BUDGET_MIB:
        failures.append("peak memory %.2f MiB > %.0f MiB"
                        % (mem_mib, MEMORY_BUDGET_MIB))
    if failures:
        print("\nACCEPTANCE FAILED:", file=sys.stderr)
        for item in failures:
            print("  -", item, file=sys.stderr)
        return 1
    print("\nACCEPTANCE PASSED: all criteria met for all five plans.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
