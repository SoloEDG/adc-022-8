"""Calibration of the DP-SGD noise multiplier from a privacy target.

Given a target (epsilon, delta) and the *step-by-step inclusion plan*, the
calibrator returns the smallest noise multiplier ``sigma`` whose composed
RDP->(epsilon, delta) report stays within the target.  Plans may be
heterogeneous: every logical step carries its own Poisson inclusion rate
``q`` and may be flagged as a failed attempt.  A failed step still consumed
the release, so it is charged exactly like a committed one (the engine calls
``Accountant.charge`` before any failure point).

The module is intentionally strict:

* feasibility is checked at the business limit ``sigma_max`` first, and the
  infinite-sigma floor is checked as well;
* every unreachable target raises :class:`CalibrationError` -- a caller never
  receives a silently truncated or approximate answer;
* the returned multiplier is re-verified against the target after a small
  safety margin, so the reported epsilon is guaranteed not to exceed it.

The hot RDP loop is vectorised over RDP orders and mixture terms; the
plan-dependent parts are precomputed once and reused across the bisection.
"""
import math
from dataclasses import dataclass
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from .account import DEFAULT_ORDERS

# A plan item is either a bare inclusion rate ``q`` or a ``(q, failed)`` pair.
RateItem = Any
Plan = Tuple[Tuple[float, bool], ...]


class CalibrationError(RuntimeError):
    """Raised when the privacy target cannot be met within the multiplier cap.

    This is always an explicit failure: no usable approximate multiplier is
    returned alongside it.
    """


@dataclass(frozen=True)
class CalibrationResult:
    """Outcome of a successful calibration."""

    sigma: float
    target_epsilon: float
    actual_epsilon: float
    epsilon_gap: float
    delta: float
    sigma_max: float
    steps: int
    charged_steps: int
    failed_steps: int
    orders: Tuple[int, ...]

    def as_dict(self) -> Dict[str, Any]:
        return {
            "ok": True,
            "sigma": self.sigma,
            "target_epsilon": self.target_epsilon,
            "actual_epsilon": self.actual_epsilon,
            "epsilon_gap": self.epsilon_gap,
            "delta": self.delta,
            "sigma_max": self.sigma_max,
            "steps": self.steps,
            "charged_steps": self.charged_steps,
            "failed_steps": self.failed_steps,
            "orders": list(self.orders),
        }


def normalize_rates(rates: Sequence[RateItem]) -> Plan:
    """Validate and normalise a plan into ``(q, failed)`` tuples."""
    out: List[Tuple[float, bool]] = []
    for item in rates:
        if isinstance(item, (tuple, list)):
            if len(item) == 1:
                q_raw, failed_raw = item[0], False
            elif len(item) == 2:
                q_raw, failed_raw = item
            else:
                raise ValueError("plan items must be q or (q, failed)")
            failed = bool(failed_raw)
        else:
            q_raw = item
            failed = False
        q = float(q_raw)
        if not math.isfinite(q) or not (0.0 <= q <= 1.0):
            raise ValueError("inclusion rate q must be in [0, 1]")
        out.append((q, failed))
    return tuple(out)


class _PlanRDP:
    """Vectorised RDP composition for one fixed plan.

    For every RDP order alpha the per-release RDP of a Poisson-sampled
    Gaussian release is, with mixture weights c_k = C(alpha,k) q^k (1-q)^(alpha-k),

        rdp(q, sigma, alpha)
            = (1/(alpha-1)) * log sum_k c_k * exp((k^2-k)/(2 sigma^2)).

    Mixture weights depend only on (q, alpha), never on sigma, so the log
    weights and the (k^2-k)/2 coefficients are materialised once; each
    bisection evaluation only adds ``coefs / sigma^2`` and runs a
    vectorised log-sum-exp.
    """

    def __init__(self, plan: Plan, delta: float, orders: Sequence[int]):
        if not (0.0 < float(delta) < 1.0):
            raise ValueError("delta must be in (0, 1)")
        self.orders = tuple(int(a) for a in orders)
        if any(a <= 1 for a in self.orders):
            raise ValueError("RDP orders must be >= 2")
        self.alphas = np.asarray(self.orders, dtype=np.float64)
        self.delta = float(delta)
        self._conversion = math.log(1.0 / self.delta) / (self.alphas - 1.0)

        # Aggregate steps sharing the same q; q == 0 steps release nothing.
        counts: Dict[float, int] = {}
        for q, _failed in plan:
            if q > 0.0:
                counts[q] = counts.get(q, 0) + 1
        self._groups: List[Tuple[int, np.ndarray, np.ndarray]] = []
        self._full_batch = 0
        width = max(self.orders) + 1
        k_index = np.arange(width, dtype=np.float64)
        coef = (k_index * k_index - k_index) * 0.5
        for q, count in counts.items():
            if q >= 1.0:
                # Full-batch Gaussian: rdp = alpha / (2 sigma^2).
                self._full_batch += int(count)
                continue
            log_q = math.log(q)
            log_1mq = math.log1p(-q)
            base = np.empty((len(self.orders), width), dtype=np.float64)
            coefs = np.empty_like(base)
            for row, alpha in enumerate(self.orders):
                for k in range(alpha + 1):
                    base[row, k] = (
                        math.lgamma(alpha + 1.0)
                        - math.lgamma(k + 1.0)
                        - math.lgamma(alpha - k + 1.0)
                        + k * log_q
                        + (alpha - k) * log_1mq
                    )
                    coefs[row, k] = coef[k]
                # Padding columns never participate in the sum; force their
                # exponents to -inf so max/log-sum-exp ignore them.
                base[row, alpha + 1:] = -math.inf
                coefs[row, alpha + 1:] = 0.0
            self._groups.append((int(count), base, coefs))

    def rdp_by_order(self, sigma: float) -> np.ndarray:
        if not math.isfinite(sigma) or sigma <= 0.0:
            raise ValueError("sigma must be a positive finite number")
        sigma2 = sigma * sigma
        inv_sigma2 = 1.0 / sigma2
        total = np.zeros(len(self.orders), dtype=np.float64)
        for count, base, coefs in self._groups:
            # coefs already hold (k^2-k)/2, so the Gaussian exponent factor
            # is (k^2-k)/(2 sigma^2) = coefs / sigma^2.
            exponents = base + coefs * inv_sigma2
            row_max = exponents.max(axis=1, keepdims=True)
            lse = row_max[:, 0] + np.log(
                np.sum(np.exp(exponents - row_max), axis=1)
            )
            total += float(count) * lse / (self.alphas - 1.0)
        if self._full_batch:
            total += float(self._full_batch) * self.alphas * (0.5 / sigma2)
        return total

    def epsilon(self, sigma: float) -> float:
        return float(np.min(self.rdp_by_order(sigma) + self._conversion))

    def floor_epsilon(self) -> float:
        """Infimum epsilon as sigma -> infinity (RDP terms vanish)."""
        return float(np.min(self._conversion))


def epsilon_for_plan(rates: Sequence[RateItem], sigma: float, delta: float,
                     orders: Sequence[int] = DEFAULT_ORDERS) -> float:
    """Composed epsilon for a heterogeneous step-by-step inclusion plan."""
    plan = normalize_rates(rates)
    engine = _PlanRDP(plan, delta, orders)
    return engine.epsilon(sigma)


def build_plan_engine(rates: Sequence[RateItem], delta: float,
                      orders: Sequence[int] = DEFAULT_ORDERS) -> "_PlanRDP":
    """Prebuild the plan-dependent RDP tables for repeated calibrations.

    The returned engine can be passed to :func:`calibrate_sigma` so the
    one-time construction cost is paid once even when sweeping targets.
    """
    plan = normalize_rates(rates)
    if not any(q > 0.0 for q, _failed in plan):
        raise CalibrationError(
            "plan has no privacy-releasing step; an RDP engine is not defined"
        )
    return _PlanRDP(plan, delta, orders)


def calibrate_sigma(target_epsilon: float, delta: float,
                    rates: Sequence[RateItem], sigma_max: float = 20.0,
                    orders: Sequence[int] = DEFAULT_ORDERS,
                    engine: "_PlanRDP" = None) -> CalibrationResult:
    """Smallest noise multiplier meeting ``epsilon <= target_epsilon``.

    Parameters
    ----------
    target_epsilon:
        Strictly positive privacy budget.
    delta:
        DP delta in (0, 1).
    rates:
        Per-step inclusion rates as ``q`` or ``(q, failed)`` items.  Failed
        steps are charged but reported separately.
    sigma_max:
        Business limit on the multiplier (default 20).  If the target needs
        more, :class:`CalibrationError` is raised.
    engine:
        Optional prebuilt :class:`_PlanRDP` for the same plan/delta/orders;
        lets callers pay the one-time table construction only once when
        calibrating repeatedly.  When omitted it is built from ``rates``.

    Raises
    ------
    CalibrationError
        For any unreachable target: empty/zero-releasing plan, target at or
        below the infinite-sigma floor, or a multiplier above ``sigma_max``.
    ValueError
        For malformed arguments (out-of-range q, delta, cap or orders).
    """
    target = float(target_epsilon)
    cap = float(sigma_max)
    if not math.isfinite(target) or target <= 0.0:
        raise CalibrationError("target_epsilon must be a positive finite number")
    if not math.isfinite(cap) or cap <= 0.0:
        raise ValueError("sigma_max must be a positive finite number")
    plan = normalize_rates(rates)
    steps = len(plan)
    failed_steps = sum(1 for _q, failed in plan if failed)
    charged_steps = sum(1 for q, _failed in plan if q > 0.0)
    if charged_steps == 0:
        raise CalibrationError(
            "plan has no privacy-releasing step (empty or all-zero inclusion "
            "rates); a minimum multiplier is not defined"
        )

    if engine is None:
        engine = _PlanRDP(plan, delta, orders)
    elif engine.delta != float(delta) or tuple(engine.orders) != tuple(int(a) for a in orders):
        raise ValueError("prebuilt engine does not match delta/orders of this call")

    # Even infinite noise cannot beat the pure RDP->delta conversion floor.
    floor = engine.floor_epsilon()
    if target <= floor:
        raise CalibrationError(
            "target epsilon %.12g is not reachable by any finite multiplier: "
            "infinite-sigma floor is %.12g (delta=%g, orders up to %d)"
            % (target, floor, float(delta), max(int(a) for a in orders))
        )

    # Feasibility at the business cap: this is the authoritative reachability
    # check.  Never clamp the answer to sigma_max -- fail explicitly instead.
    epsilon_at_cap = engine.epsilon(cap)
    if epsilon_at_cap > target:
        raise CalibrationError(
            "target epsilon %.12g unreachable within sigma_max=%g: epsilon at "
            "the cap is %.12g (delta=%g, %d charged steps)"
            % (target, cap, epsilon_at_cap, float(delta), charged_steps)
        )

    # Build a strict bracket: epsilon(lo) > target >= epsilon(hi).
    lo, hi = 1e-12, cap
    if engine.epsilon(lo) <= target:
        guard = 0
        while engine.epsilon(lo) <= target and guard < 40:
            lo *= 0.1
            guard += 1
        if engine.epsilon(lo) <= target:
            raise CalibrationError(
                "root lies below the representable multiplier range; refusing "
                "to return an approximate value"
            )

    # Epsilon is continuous and strictly decreasing in sigma while any step
    # releases information, so plain bisection converges to the minimum.
    for _ in range(100):
        if (hi - lo) <= 1e-12 * max(hi, 1.0):
            break
        mid = 0.5 * (lo + hi)
        if engine.epsilon(mid) > target:
            lo = mid
        else:
            hi = mid

    # hi is feasible by construction; add a tiny safety margin so that float
    # rounding cannot make the reported epsilon overshoot the target.
    sigma = min(cap, hi + max(1e-12, 1e-10 * hi))
    actual = engine.epsilon(sigma)
    for _ in range(6):
        if actual <= target:
            break
        step = max(1e-12, 1e-9 * sigma)
        if sigma + step > cap:
            break
        sigma += step
        actual = engine.epsilon(sigma)
    if actual > target:
        raise CalibrationError(
            "post-calibration verification failed: epsilon %.12g exceeds "
            "target %.12g at sigma %.12g" % (actual, target, sigma)
        )

    gap = target - actual
    if gap < 0.0 or not math.isfinite(gap):
        raise CalibrationError("internal calibration check produced an invalid gap")
    return CalibrationResult(
        sigma=float(sigma),
        target_epsilon=target,
        actual_epsilon=float(actual),
        epsilon_gap=float(gap),
        delta=float(delta),
        sigma_max=cap,
        steps=int(steps),
        charged_steps=int(charged_steps),
        failed_steps=int(failed_steps),
        orders=tuple(int(a) for a in orders),
    )
