"""Opt-in context-adaptive cycle AR ablation, not additional pretrained weights.

This module leaves the default state bank unchanged. It appends higher-order,
context-fitted cycle AR states and two readout-only boundary variants per period.
Ridge settings and boundary constants are fixed; pseudo labels select mixtures,
but never enter a prefix's AR regression or its frozen period discovery.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Sequence

import numpy as np

from .state_bank import (
    CycleStateBank, CycleStateBankOutput, _State, _cycle_rollout, _observations,
)


@dataclass(frozen=True)
class _AdaptiveState(_State):
    constraint: str = "sum_one"
    boundary: bool = False

    @property
    def name(self) -> str:
        suffix = "_boundary" if self.boundary else ""
        return f"adaptive_ar_p{self.period}_q{self.memory}_{self.constraint}{suffix}"


@dataclass(frozen=True)
class AdaptiveCycleStateBankOutput(CycleStateBankOutput):
    context_adaptation: bool
    pretrained_parameter_count: int
    independent_context_coefficients_upper_bound: int
    peak_live_context_coefficients: int
    full_context_coefficients: int
    cumulative_context_coefficients: int
    fit_diagnostics: tuple[dict, ...]


class AdaptiveCycleStateBank(CycleStateBank):
    """At most 32 states; context coefficients are fitted anew at each origin.

    With two periods and orders (8, 29), at most 148 independently fitted scalar
    coefficients coexist: 2 periods * 2 constraints * (8 + 29). Boundary states
    reuse those arrays. Each prefix's cache is released before the next prefix;
    the ridge Gram matrices and forecast buffers are separate working memory.

    ``include_context_ar`` is accepted for saved-config compatibility. Legacy
    4/8-order states are replaced by these states, never appended a second time.
    Regression targets must always be observed. By default, lag features may
    use the bank's causal forward filling; ``require_observed_lags=True`` gives
    the stricter complete-regression-row ablation. Missing values are never
    filled backward from later observations.

    Instances should not be shared between concurrent ``generate`` calls because
    per-call masks and accounting are held in a temporary, cleared session.
    """

    pretrained_parameter_count = 0
    context_adaptation_enabled = True

    def __init__(
        self,
        *,
        max_periods: int = 2,
        max_states: int = 32,
        validation_origins: int = 3,
        temperature: float = 0.15,
        include_context_ar: bool = False,
        ar_orders: Sequence[int] = (8, 29),
        ridge: float = 0.01,
        include_boundary: bool = True,
        boundary_gain: float = 1.0,
        boundary_decay: float = 3.0,
        require_observed_lags: bool = False,
    ) -> None:
        if not 8 <= max_states <= 32:
            raise ValueError("max_states must be between 8 and 32")
        if len(ar_orders) != 2 or any(not isinstance(q, (int, np.integer)) or not 1 <= q <= 29 for q in ar_orders):
            raise ValueError("ar_orders must contain two integer orders between 1 and 29")
        if not np.isfinite(ridge) or ridge <= 0:
            raise ValueError("ridge must be finite and positive")
        if not 0 <= boundary_gain <= 1 or not np.isfinite(boundary_decay) or boundary_decay <= 0:
            raise ValueError("boundary gain must be in [0,1] and decay finite and positive")
        super().__init__(max_periods=max_periods, max_states=min(max_states, 24),
                         validation_origins=validation_origins, temperature=temperature,
                         include_context_ar=False)
        self.max_states = max_states
        self.legacy_context_ar_requested = bool(include_context_ar)
        self.ar_orders = tuple(int(q) for q in ar_orders)
        self.ridge = float(ridge)
        self.include_boundary = bool(include_boundary)
        self.boundary_gain = float(boundary_gain)
        self.boundary_decay = float(boundary_decay)
        self.require_observed_lags = bool(require_observed_lags)
        self._session = None

    @property
    def context_coefficients_upper_bound(self) -> int:
        return self.max_periods * 2 * sum(set(self.ar_orders))

    def _specifications(self, periods: Sequence[int]) -> tuple[_State, ...]:
        states = list(super()._specifications(periods))
        for period in periods:
            for order in self.ar_orders:
                for constraint in ("sum_one", "free"):
                    states.append(_AdaptiveState("context_ar", period, order, constraint, False))
            if self.include_boundary:
                states.extend(_AdaptiveState("context_ar", period, order, "free", True)
                              for order in self.ar_orders)
        return tuple(states[:self.max_states])

    @staticmethod
    def _effective_order(length: int, period: int, requested: int) -> int:
        # Reserve at least q+8 training rows when possible, rather than fitting
        # the maximal cycle count against only one or two final observations.
        return min(requested, max(1, (length - 8) // (period + 1)))

    def _fit(self, values: np.ndarray, observed: np.ndarray, period: int, order: int, constraint: str):
        prior = np.r_[1.0, np.zeros(order - 1)]
        center = float(values[observed].mean()) if observed.any() else 0.0
        spread = max(float(values[observed].std()) if observed.any() else 0.0, 1e-4)
        times = np.arange(order * period, values.size)
        if times.size:
            available = observed[times].copy()
            if self.require_observed_lags:
                for lag in range(1, order + 1):
                    available &= observed[times - lag * period]
            times = times[available]
        if times.size > 2048:
            times = times[np.linspace(0, times.size - 1, 2048).round().astype(int)]
        imputed = np.zeros(times.size, dtype=bool)
        for lag in range(1, order + 1):
            imputed |= ~observed[times - lag * period]
        diagnostics = {"history_length": int(values.size), "period": int(period), "order": int(order),
                       "constraint": constraint, "fit_rows": int(times.size), "fallback": None,
                       "spectral_radius": 1.0, "imputed_feature_rows": int(imputed.sum()),
                       "require_observed_lags": self.require_observed_lags,
                       "unobserved_regression_targets": int((~observed[times]).sum())}
        if times.size < max(8, order + 2):
            diagnostics["fallback"] = "insufficient_observed_regression_rows"
            return prior, center, diagnostics
        x = np.stack([values[times - lag * period] for lag in range(1, order + 1)], axis=1)
        x = (x - center) / spread
        y = (values[times] - center) / spread
        gram = np.einsum("ti,tj->ij", x, x, optimize=False)
        regularization = self.ridge * max(float(np.trace(gram)) / order, 1e-12)
        matrix = gram + regularization * np.eye(order)
        target = np.einsum("ti,t->i", x, y, optimize=False) + regularization * prior
        try:
            if constraint == "sum_one":
                kkt = np.empty((order + 1, order + 1))
                kkt[:order, :order] = matrix
                kkt[order, :order] = kkt[:order, order] = 1.0
                kkt[-1, -1] = 0.0
                weights = np.linalg.solve(kkt, np.r_[target, 1.0])[:-1]
            else:
                weights = np.linalg.solve(matrix, target)
            roots = np.roots(np.r_[1.0, -weights])
            radius = float(np.max(np.abs(roots)))
            diagnostics["spectral_radius"] = radius
            if not np.isfinite(weights).all() or np.abs(weights).sum() > 30 or radius > 1.0 + 1e-8:
                diagnostics["fallback"] = "unstable_or_excessive_gain"
                weights = prior
            elif constraint == "sum_one" and roots.size > 1:
                non_unit = np.delete(roots, np.argmin(np.abs(roots - 1)))
                if np.max(np.abs(non_unit)) >= 1.0 - 1e-8:
                    diagnostics["fallback"] = "nondecaying_transient"
                    weights = prior
        except np.linalg.LinAlgError:
            diagnostics["fallback"] = "singular_solve"
            weights = prior
        return weights, center, diagnostics

    @staticmethod
    def _clip(prediction: np.ndarray, history: np.ndarray, period: int) -> np.ndarray:
        recent = history[-min(history.size, max(32, period * 8)):]
        center = float(np.median(recent))
        lag = min(period, max(1, recent.size - 1))
        difference = recent[lag:] - recent[:-lag]
        if difference.size:
            robust = 1.4826 * float(np.median(np.abs(difference - np.median(difference))))
            if robust <= 1e-8:
                robust = float(np.mean(np.abs(difference)))
        else:
            robust = 0.0
        spread = max(robust, float(recent.std()) * 0.25, 1e-6)
        low, high = center - 30 * spread, center + 30 * spread
        return np.nan_to_num(np.clip(prediction, low, high), nan=center, posinf=high, neginf=low)

    def _forecast_states(self, history: np.ndarray, horizon: int, specs: Sequence[_State]) -> np.ndarray:
        result = np.empty((horizon, len(specs)), dtype=np.float64)
        standard_indices = [i for i, spec in enumerate(specs) if not isinstance(spec, _AdaptiveState)]
        if standard_indices:
            result[:, standard_indices] = super()._forecast_states(history, horizon, [specs[i] for i in standard_indices])
        if not history.size:
            result.fill(0.0)
            return result
        observed = self._session["observed"][:history.size] if self._session is not None else np.ones(history.size, bool)
        # This cache exists only for this one prefix; boundary variants share it.
        cache = {}
        diagnostics = []
        for index, spec in enumerate(specs):
            if not isinstance(spec, _AdaptiveState):
                continue
            period = min(spec.period, history.size)
            order = self._effective_order(history.size, period, spec.memory)
            key = (period, order, spec.constraint)
            if key not in cache:
                weights, center, diagnostic = self._fit(history, observed, period, order, spec.constraint)
                cache[key] = (weights, center)
                diagnostics.append(diagnostic)
            weights, center = cache[key]
            base = center + _cycle_rollout(history - center, horizon, period, weights)
            if spec.boundary and observed[-1]:
                phase = history[-order * period:].reshape(order, period)[:, -1]
                valid = observed[-order * period:].reshape(order, period)[:, -1]
                deviation = history[-1] - phase[valid].mean()
                leads = np.arange(1, horizon + 1, dtype=np.float64)
                base = base + self.boundary_gain * deviation * np.exp(-leads / (self.boundary_decay * period))
            # Both clipping and the boundary term are readout-only. They never
            # enter the recursive buffer, preserving each state's base dynamics.
            result[:, index] = self._clip(base, history, period)
        live = sum(weights.size for weights, _ in cache.values())
        if self._session is not None:
            self._session["peak"] = max(self._session["peak"], live)
            self._session["cumulative"] += live
            if history.size == self._session["full_length"]:
                self._session["full"] = live
            self._session["diagnostics"].extend(diagnostics)
        return result

    def generate(self, history: np.ndarray, horizon: int, seasonality: int = 1,
                 observed_mask: np.ndarray | None = None) -> AdaptiveCycleStateBankOutput:
        if self._session is not None:
            raise RuntimeError("Concurrent/reentrant generate on the same adaptive bank is unsupported")
        _, observed = _observations(history, observed_mask)
        session = {"observed": observed, "full_length": observed.size, "peak": 0, "full": 0,
                   "cumulative": 0, "diagnostics": []}
        self._session = session
        try:
            output = super().generate(history, horizon, seasonality, observed_mask)
        finally:
            self._session = None
        original = {field.name: getattr(output, field.name) for field in fields(CycleStateBankOutput)}
        return AdaptiveCycleStateBankOutput(
            **original, context_adaptation=True, pretrained_parameter_count=0,
            independent_context_coefficients_upper_bound=self.context_coefficients_upper_bound,
            peak_live_context_coefficients=session["peak"], full_context_coefficients=session["full"],
            cumulative_context_coefficients=session["cumulative"], fit_diagnostics=tuple(session["diagnostics"]),
        )


__all__ = ["AdaptiveCycleStateBank", "AdaptiveCycleStateBankOutput"]
