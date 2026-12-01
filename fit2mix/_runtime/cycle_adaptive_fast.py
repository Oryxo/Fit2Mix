"""Equivalent per-prefix caching for the frozen adaptive cycle state bank.

No matrix multiplication, regression, roots, recurrence, or clipping formula is
changed. Caches live for one forecast prefix only; separate pseudo origins and
separate series cannot reuse fitted quantities. The 148 coefficient bound and
diagnostic accounting remain those of AdaptiveCycleStateBank.
"""
from __future__ import annotations

import numpy as np

from .cycle_adaptive import AdaptiveCycleStateBank, _AdaptiveState
from .state_bank import CycleStateBank, _cycle_rollout


def _same_order_rollouts(history, horizon, period, weights):
    """Batch independent recurrences while preserving the age sum order."""
    if weights.shape[0] == 1:
        return _cycle_rollout(history, horizon, period, weights[0])[None]
    count, order = weights.shape
    blocks = (horizon + period - 1) // period
    buffer = np.empty((count, order + blocks, period), dtype=np.float64)
    buffer[:, :order] = history[-order * period:].reshape(order, period)
    for step in range(blocks):
        buffer[:, order + step] = np.einsum(
            "bo,bop->bp", weights, buffer[:, step:order + step][:, ::-1], optimize=False)
    return buffer[:, order:].reshape(count, -1)[:, :horizon].copy()


class FastAdaptiveCycleStateBank(AdaptiveCycleStateBank):
    """Cache shared fitting work and repeated boundary-state rollouts."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._prefix_work = None

    def _fit(self, values, observed, period, order, constraint):
        work = self._prefix_work
        if work is None:
            return super()._fit(values, observed, period, order, constraint)
        key = (period, order)
        if key not in work["prepared"]:
            prior = np.r_[1.0, np.zeros(order - 1)]
            center, spread = work["center"], work["spread"]
            times = np.arange(order * period, values.size)
            lags = np.arange(1, order + 1) * period
            if times.size and not work["all_observed"]:
                available = observed[times].copy()
                if self.require_observed_lags:
                    available &= observed[times[:, None] - lags].all(axis=1)
                times = times[available]
            if times.size > 2048:
                times = times[np.linspace(0, times.size - 1, 2048).round().astype(int)]
            lag_indices = times[:, None] - lags
            imputed_rows = 0 if work["all_observed"] else int((~observed[lag_indices]).any(axis=1).sum())
            diagnostics = {"history_length": int(values.size), "period": int(period), "order": int(order),
                           "fit_rows": int(times.size), "fallback": None, "spectral_radius": 1.0,
                           "imputed_feature_rows": imputed_rows,
                           "require_observed_lags": self.require_observed_lags,
                           "unobserved_regression_targets": int((~observed[times]).sum())}
            matrix = target = None
            if times.size >= max(8, order + 2):
                # Advanced indexing has the same entries and C layout as the
                # original column gathers + stack, without Q Python calls.
                x = values[lag_indices]
                x = (x - center) / spread
                y = (values[times] - center) / spread
                gram = np.einsum("ti,tj->ij", x, x, optimize=False)
                regularization = self.ridge * max(float(np.trace(gram)) / order, 1e-12)
                matrix = gram + regularization * np.eye(order)
                target = np.einsum("ti,t->i", x, y, optimize=False) + regularization * prior
            work["prepared"][key] = (prior, matrix, target, diagnostics)
        prior, matrix, target, template = work["prepared"][key]
        diagnostics = {**template, "constraint": constraint}
        center = work["center"]
        if matrix is None:
            diagnostics["fallback"] = "insufficient_observed_regression_rows"
            return prior, center, diagnostics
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

    def _cached_clip(self, prediction, history, period):
        cache = self._prefix_work["clip"]
        if period not in cache:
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
            cache[period] = (center, low, high)
        center, low, high = cache[period]
        return np.nan_to_num(np.clip(prediction, low, high), nan=center, posinf=high, neginf=low)

    def _forecast_states(self, history, horizon, specs):
        if self._prefix_work is not None:
            raise RuntimeError("Reentrant forecast prefix is unsupported")
        observed = self._session["observed"][:history.size] if self._session is not None else np.ones(history.size, bool)
        center = float(history[observed].mean()) if observed.any() else 0.0
        spread = max(float(history[observed].std()) if observed.any() else 0.0, 1e-4)
        self._prefix_work = {"prepared": {}, "clip": {}, "center": center, "spread": spread,
                             "all_observed": bool(observed.all())}
        try:
            return self._forecast_cached(history, observed, horizon, specs)
        finally:
            self._prefix_work = None

    def _forecast_cached(self, history, observed, horizon, specs):
        result = np.empty((horizon, len(specs)), dtype=np.float64)
        standard_indices = [i for i, spec in enumerate(specs) if not isinstance(spec, _AdaptiveState)]
        if standard_indices:
            result[:, standard_indices] = CycleStateBank._forecast_states(
                self, history, horizon, [specs[i] for i in standard_indices])
        if not history.size:
            result.fill(0.0)
            return result
        cache, rollouts, decay, groups = {}, {}, {}, {}
        diagnostics = []
        centered = history - self._prefix_work["center"]
        for spec in specs:
            if not isinstance(spec, _AdaptiveState):
                continue
            period = min(spec.period, history.size)
            order = self._effective_order(history.size, period, spec.memory)
            key = (period, order, spec.constraint)
            if key not in cache:
                weights, center, diagnostic = self._fit(history, observed, period, order, spec.constraint)
                cache[key] = (weights, center)
                diagnostics.append(diagnostic)
                groups.setdefault((period, order), []).append(key)
        for (period, order), keys in groups.items():
            weights = np.stack([cache[key][0] for key in keys])
            bases = _same_order_rollouts(centered, horizon, period, weights)
            for row, key in enumerate(keys):
                rollouts[key] = cache[key][1] + bases[row]
        for index, spec in enumerate(specs):
            if not isinstance(spec, _AdaptiveState):
                continue
            period = min(spec.period, history.size)
            order = self._effective_order(history.size, period, spec.memory)
            key = (period, order, spec.constraint)
            base = rollouts[key]
            if spec.boundary and observed[-1]:
                phase = history[-order * period:].reshape(order, period)[:, -1]
                valid = observed[-order * period:].reshape(order, period)[:, -1]
                deviation = history[-1] - phase[valid].mean()
                if period not in decay:
                    leads = np.arange(1, horizon + 1, dtype=np.float64)
                    decay[period] = np.exp(-leads / (self.boundary_decay * period))
                base = base + self.boundary_gain * deviation * decay[period]
            result[:, index] = self._cached_clip(base, history, period)
        live = sum(weights.size for weights, _ in cache.values())
        if self._session is not None:
            self._session["peak"] = max(self._session["peak"], live)
            self._session["cumulative"] += live
            if history.size == self._session["full_length"]:
                self._session["full"] = live
            self._session["diagnostics"].extend(diagnostics)
        return result


__all__ = ["FastAdaptiveCycleStateBank"]
