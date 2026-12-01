"""Source-validation prototype: additive seasons and short-memory residuals.

This adds four context-fitted states to the frozen v4 bank, without changing v4.
The 23-dimensional feature schema is unchanged; new states use the context_ar
kind indicator. There are no pretrained parameters in this state bank. Periods
are discovered by the inherited historical-prefix protocol, before pseudo labels.
Every regression uses only its own prefix; no dataset identifier is accepted.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .cycle_adaptive_fast import FastAdaptiveCycleStateBank
from .state_bank import _State


@dataclass(frozen=True)
class _ResidualState(_State):
    variant: str = "additive_ar8"
    periods: tuple[int, ...] = ()

    @property
    def name(self) -> str:
        return f"residual_{self.variant}_periods_" + "_".join(map(str, self.periods))


class ResidualCycleStateBank(FastAdaptiveCycleStateBank):
    """v4's at-most-32 states plus four fixed-mechanism candidates.

    AR order is at most eight; Fourier regression has at most ten coefficients.
    Each period contributes two harmonics; duplicate/Nyquist terms are removed.
    The conservative independent fitted-scalar budget is 148 + 46 = 194 for the
    default configuration. New states are fitted sequentially, so their scalar
    vectors do not all coexist. Matrices and forecast buffers are not parameters.

    Inherited max_states limits the original bank, not the four additions.
    This class preserves the feature schema, not the original state count.
    Like the parent, one instance must not serve concurrent calls.
    """

    variants = ("additive_ar8", "local_damped_ar8", "difference_ar8", "additive_damped")
    ar_order = 8
    harmonics = 2
    ar_ridge = 0.1
    decomposition_ridge = 1e-3
    trend_damping = 0.98

    @property
    def context_coefficients_upper_bound(self) -> int:
        return super().context_coefficients_upper_bound + 46

    @property
    def total_states_upper_bound(self) -> int:
        return self.max_states + len(self.variants)

    def _specifications(self, periods: Sequence[int]) -> tuple[_State, ...]:
        base = super()._specifications(periods)
        seasonal = tuple(int(p) for p in periods if p >= 2)
        main_period = seasonal[0] if seasonal else 1
        extra = tuple(_ResidualState("context_ar", main_period, self.ar_order, variant, seasonal)
                      for variant in self.variants)
        return base + extra

    @classmethod
    def _frequencies(cls, periods: tuple[int, ...]) -> tuple[float, ...]:
        found = []
        for period in periods:
            for harmonic in range(1, cls.harmonics + 1):
                frequency = harmonic / period
                if frequency <= .5 and all(abs(frequency - old) > 1e-12 for old in found):
                    found.append(frequency)
        return tuple(found)

    def _decomposition(self, values, observed, horizon, periods, trend, width):
        n = values.size
        width = min(n, width)
        time = np.arange(-n + 1, 1, dtype=np.float64)
        leads = np.arange(1, horizon + 1, dtype=np.float64)
        frequencies = self._frequencies(periods)
        history_columns = [np.ones(n)]
        future_columns = [np.ones(horizon)]
        for frequency in frequencies:
            history_columns.append(np.cos(2 * np.pi * frequency * time))
            future_columns.append(np.cos(2 * np.pi * frequency * leads))
            if frequency < .5 - 1e-12:
                history_columns.append(np.sin(2 * np.pi * frequency * time))
                future_columns.append(np.sin(2 * np.pi * frequency * leads))
        if trend:
            history_columns.append(time / max(width, 1))
            damped = -np.expm1(leads * np.log(self.trend_damping)) / (1 - self.trend_damping)
            future_columns.append(damped / max(width, 1))
        design = np.stack(history_columns, axis=1)
        future = np.stack(future_columns, axis=1)
        available = observed.copy()
        available[:n - width] = False
        x, y = design[available], values[available]
        count = int(available.sum())
        coefficients = np.zeros(design.shape[1])
        reason = None
        if count < max(8, design.shape[1] * 2):
            coefficients[0] = float(y.mean()) if y.size else 0.0
            reason = "insufficient_decomposition_rows"
        else:
            gram = np.einsum("ti,tj->ij", x, x, optimize=False)
            penalty = np.eye(gram.shape[0]) * (self.decomposition_ridge * count)
            penalty[0, 0] = 0.0
            cross = np.einsum("ti,t->i", x, y, optimize=False)
            try:
                coefficients = np.linalg.solve(gram + penalty, cross)
            except np.linalg.LinAlgError:
                coefficients[0] = float(y.mean())
                reason = "singular_decomposition"
        fitted = np.einsum("tf,f->t", design, coefficients, optimize=False)
        forecast = np.einsum("hf,f->h", future, coefficients, optimize=False)
        return fitted, forecast, coefficients.size, count, reason

    def _short_ar(self, values, observed, horizon):
        # Fixed maximum fit span controls CPU cost and targets local dynamics.
        values, observed = values[-512:], observed[-512:]
        order = min(self.ar_order, max(1, (values.size - 8) // 2))
        indices = np.arange(order, values.size)
        indices = indices[observed[indices]]
        coefficients = np.zeros(order)
        reason = None
        if indices.size < max(8, 2 * order):
            reason = "insufficient_ar_rows"
        else:
            lags = np.arange(1, order + 1)
            x = values[indices[:, None] - lags]
            y = values[indices]
            spread = max(float(np.std(y)), float(np.mean(np.abs(y))), 1e-5)
            x, y = x / spread, y / spread
            gram = np.einsum("ti,tj->ij", x, x, optimize=False)
            ridge = self.ar_ridge * max(float(np.trace(gram)) / order, 1e-8)
            cross = np.einsum("ti,t->i", x, y, optimize=False)
            try:
                coefficients = np.linalg.solve(gram + ridge * np.eye(order), cross)
                radius = float(np.max(np.abs(np.roots(np.r_[1.0, -coefficients]))))
                if not np.isfinite(coefficients).all() or radius > 1.0 + 1e-8 or np.abs(coefficients).sum() > 10:
                    # A bounded AR(1) fallback keeps short-term residual memory.
                    coefficients.fill(0)
                    coefficients[0] = np.clip(cross[0] / max(gram[0, 0] + ridge, 1e-8), -.98, .98)
                    reason = "unstable_ar_to_bounded_ar1"
            except np.linalg.LinAlgError:
                coefficients.fill(0)
                reason = "singular_ar_to_zero"
        buffer = np.zeros(order + horizon)
        tail = values[-order:]
        buffer[order - tail.size:order] = tail
        for step in range(horizon):
            buffer[order + step] = np.einsum("q,q->", coefficients, buffer[step:order + step][::-1], optimize=False)
        return buffer[order:], coefficients.size, int(indices.size), reason

    def _forecast_residual(self, history, observed, horizon, spec):
        diagnostics = {"history_length": int(history.size), "variant": spec.variant,
                       "periods": list(spec.periods), "unobserved_regression_targets": 0,
                       "context_only": True, "order_upper_bound": self.ar_order}
        if not history.size:
            return np.zeros(horizon), 0, {**diagnostics, "fallback": "empty_history"}
        if spec.variant == "difference_ar8":
            differences = np.diff(history)
            valid = observed[1:] & observed[:-1]
            recent = differences[-32:][valid[-32:]]
            drift = float(recent.mean()) if recent.size else 0.0
            residual, count, rows, reason = self._short_ar(differences - drift, valid, horizon)
            leads = np.arange(1, horizon + 1, dtype=np.float64)
            prediction = history[-1] + np.cumsum((drift + residual) * self.trend_damping ** leads)
            coefficients = count + 1
            diagnostics.update(fit_rows=rows, fallback=reason, decomposition_coefficients=1,
                               ar_coefficients=count)
        else:
            local = spec.variant == "local_damped_ar8"
            trend = local or spec.variant == "additive_damped"
            periods = () if local else spec.periods
            fitted, prediction, count, rows, reason = self._decomposition(
                history, observed, horizon, periods, trend, 128 if local else 1024)
            coefficients = count
            diagnostics.update(fit_rows=rows, decomposition_fallback=reason,
                               decomposition_coefficients=count, ar_coefficients=0, fallback=None)
            if spec.variant != "additive_damped":
                residual, ar_count, ar_rows, ar_reason = self._short_ar(history - fitted, observed, horizon)
                prediction += residual
                coefficients += ar_count
                diagnostics.update(fit_rows=ar_rows, fallback=ar_reason, ar_coefficients=ar_count)
        period = min(max((1, *spec.periods)), history.size)
        return self._clip(prediction, history, period), coefficients, diagnostics

    def _forecast_states(self, history, horizon, specs):
        result = np.empty((horizon, len(specs)), dtype=np.float64)
        old = [i for i, spec in enumerate(specs) if not isinstance(spec, _ResidualState)]
        if old:
            result[:, old] = super()._forecast_states(history, horizon, [specs[i] for i in old])
        observed = self._session["observed"][:history.size] if self._session is not None else np.ones(history.size, bool)
        total = peak = 0
        diagnostics = []
        for index, spec in enumerate(specs):
            if isinstance(spec, _ResidualState):
                result[:, index], count, diagnostic = self._forecast_residual(history, observed, horizon, spec)
                total += count
                peak = max(peak, count)
                diagnostics.append(diagnostic)
        if self._session is not None:
            self._session["peak"] = max(self._session["peak"], peak)
            self._session["cumulative"] += total
            if history.size == self._session["full_length"]:
                self._session["full"] += total
            self._session["diagnostics"].extend(diagnostics)
        return result


__all__ = ["ResidualCycleStateBank"]
