"""Shared calibration fixtures.

The five inclusion plans live here so that the unit tests and the standalone
acceptance probe see exactly the same inputs.  Plans are deliberately small
and heterogeneous so every branch of the composition math is exercised:

1. fixed    - constant inclusion rate
2. rising   - monotone increasing rates
3. falling  - monotone decreasing rates
4. sparse   - many zero-releasing steps between active ones
5. failed   - mix of committed and failed attempts, all still charged
"""

TARGET_EPSILON = 2.0
DELTA = 1e-5
SIGMA_MAX = 20.0

# name -> (label, rates with (q, failed) tuple form)
PLANS = {
    "fixed": (
        "fixed",
        [(0.10, False)] * 12,
    ),
    "rising": (
        "rising",
        [
            (0.02, False), (0.04, False), (0.06, False), (0.08, False),
            (0.10, False), (0.12, False), (0.16, False), (0.20, False),
        ],
    ),
    "falling": (
        "falling",
        [
            (0.25, False), (0.22, False), (0.18, False), (0.15, False),
            (0.12, False), (0.09, False), (0.06, False), (0.03, False),
        ],
    ),
    "sparse": (
        "sparse",
        [
            (0.0, False), (0.0, False), (0.30, False),
            (0.0, False), (0.0, False), (0.0, False),
            (0.20, False), (0.0, False), (0.0, False),
            (0.10, False), (0.0, False),
        ],
    ),
    "failed": (
        "failed",
        [
            (0.10, False), (0.20, True),  (0.15, False), (0.30, True),
            (0.12, False), (0.05, False), (0.25, True),  (0.08, False),
        ],
    ),
}


def bare_rates(name):
    """Plan with failure flags stripped (privacy-releasing rates only)."""
    return [q for q, _failed in PLANS[name][1]]


def all_plan_names():
    return list(PLANS.keys())
