"""Independent reference calibrator used by the calibration tests.

Two oracles, deliberately written without importing :mod:`dptrain.calibrate`:

* :func:`reference_epsilon` recomposes RDP with the scalar, loop-based
  ``logsumexp`` implementation copied from ``account.rdp_single`` (a different
  code path than the calibrator's vectorised precomputed tables);
* :func:`decimal_epsilon` recomputes every per-release RDP with the
  high-precision Decimal oracle in ``dptrain.reference`` and composes the
  heterogeneous plan directly.

The Decimal oracle is slow, so unit tests only invoke it at the final
calibrated point; the full acceptance probe runs it across every plan.
"""
import math

from dptrain.account import DEFAULT_ORDERS
from dptrain.calibrate import normalize_rates
from dptrain.reference import rdp_decimal


def reference_rdp_single(q, sigma, alpha):
    """Scalar reimplementation: same math as account.rdp_single, separate code."""
    if q <= 0.0:
        return 0.0
    if q >= 1.0:
        return float(alpha) / (2.0 * sigma * sigma)
    terms = []
    for k in range(alpha + 1):
        log_c = (
            math.lgamma(alpha + 1.0)
            - math.lgamma(k + 1.0)
            - math.lgamma(alpha - k + 1.0)
        )
        terms.append(
            log_c
            + k * math.log(q)
            + (alpha - k) * math.log1p(-q)
            + (k * k - k) / (2.0 * sigma * sigma)
        )
    m = max(terms)
    lse = m + math.log(sum(math.exp(t - m) for t in terms))
    return lse / (alpha - 1.0)


def reference_epsilon(rates, sigma, delta, orders=DEFAULT_ORDERS):
    """Heterogeneous composition through the scalar RDP path."""
    plan = normalize_rates(rates)  # validation only; no math is shared
    best = math.inf
    log_delta = math.log(1.0 / delta)
    for alpha in orders:
        rdp = 0.0
        for q, _failed in plan:
            rdp += reference_rdp_single(float(q), float(sigma), int(alpha))
        best = min(best, rdp + log_delta / (alpha - 1.0))
    return best


def decimal_epsilon(rates, sigma, delta, orders=DEFAULT_ORDERS, digits=60):
    """High-precision independent epsilon for a heterogeneous plan."""
    plan = normalize_rates(rates)
    best = math.inf
    log_delta = math.log(1.0 / delta)
    for alpha in orders:
        rdp = 0.0
        for q, _failed in plan:
            rdp += rdp_decimal(float(q), float(sigma), int(alpha), digits=digits)
        best = min(best, rdp + log_delta / (alpha - 1.0))
    return best


def reference_calibrate(target_epsilon, delta, rates, sigma_max=20.0,
                        orders=DEFAULT_ORDERS, tol=1e-12):
    """Bisection on the scalar reference oracle, fully independent of calibrate."""
    lo, hi = 1e-12, float(sigma_max)
    if reference_epsilon(rates, hi, delta, orders) > target_epsilon:
        raise RuntimeError("reference: target unreachable at cap")
    for _ in range(200):
        if (hi - lo) <= tol * max(hi, 1.0):
            break
        mid = 0.5 * (lo + hi)
        if reference_epsilon(rates, mid, delta, orders) > target_epsilon:
            lo = mid
        else:
            hi = mid
    return hi
