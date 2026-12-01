"""Two fixed source-diagnostic candidates: point AR and additive phase tables.

This is separate from the frozen Fourier residual experiment. It reuses only
that experiment's bounded AR(8) solver, not its four candidate states. All phase
tables are temporary context estimates, not pretrained global parameters.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .cycle_adaptive_fast import FastAdaptiveCycleStateBank
from .cycle_residual import ResidualCycleStateBank
from .state_bank import _State


@dataclass(frozen=True)
class _PhaseResidualState(_State):
    variant: str = "point_ar8"
    periods: tuple[int, ...] = ()

    @property
    def name(self) -> str:
        return f"phase_residual_{self.variant}_periods_" + "_".join(map(str, self.periods))


class PhaseResidualCycleStateBank(FastAdaptiveCycleStateBank):
    """Original v4 states plus explicit point AR and phase-template residual AR.

    The supplied metadata period p contributes p, 2p and 7p when at least two
    cycles fit in the earliest pseudo prefix; p=1 itself is not a seasonal table.
    The explicit point-AR candidate always uses adjacent lags 1..8, independently
    of the two period slots occupied by metadata/FFT in the original bank.

    Joint additive phase tables use two fixed backfitting sweeps and a two-count
    shrinkage prior per phase. Neither sweep count nor shrinkage is fitted using
    validation futures. Tables are capped by observed prefix length and p<=2048.
    For p,2p,7p below 2048 their joint table size is at most 3072 scalar values.
    Conservative fitted-scalar budget: v4 148 + centers/AR 18 + phase tables 3072
    = 3238, distinct from the unchanged 401-parameter pretrained gate.
    """

    variants = ("point_ar8", "additive_phase_ar8")
    ar_order = 8
    ar_ridge = 0.1
    phase_shrinkage = 2.0
    backfitting_sweeps = 2
    maximum_phase_period = 2048
    phase_template_values_upper_bound = 3072
    _short_ar = ResidualCycleStateBank._short_ar

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._phase_periods = ()

    @property
    def context_coefficients_upper_bound(self):
        # Counts phase-table values too, rather than hiding them as free states.
        return super().context_coefficients_upper_bound + 18 + self.phase_template_values_upper_bound

    @property
    def total_states_upper_bound(self):
        return self.max_states + len(self.variants)

    def _discover_periods(self, prefix, seasonality):
        original = super()._discover_periods(prefix, seasonality)
        maximum = min(prefix.size // 2, self.maximum_phase_period)
        self._phase_periods = tuple(sorted({int(seasonality * multiplier) for multiplier in (1, 2, 7)
                                           if 2 <= seasonality * multiplier <= maximum}))
        return original

    def _specifications(self, periods):
        original = super()._specifications(periods)
        phase_period = self._phase_periods[0] if self._phase_periods else 1
        return original + (_PhaseResidualState("context_ar", 1, 8, "point_ar8", ()),
                           _PhaseResidualState("context_ar", phase_period, 8, "additive_phase_ar8", self._phase_periods))

    def _phase_decomposition(self, history, observed, horizon, periods):
        n = len(history)
        times = np.arange(-n + 1, 1)
        leads = np.arange(1, horizon + 1)
        phase_indices = {period: times % period for period in periods}
        templates = {period: np.zeros(period) for period in periods}
        counts = {period: np.bincount(phase_indices[period][observed], minlength=period) for period in periods}
        center = float(history[observed].mean()) if observed.any() else 0.0
        fitted = np.full(n, center)
        for _ in range(self.backfitting_sweeps):
            for period in periods:
                old_contribution = templates[period][phase_indices[period]]
                residual = history - fitted + old_contribution
                sums = np.bincount(phase_indices[period][observed], weights=residual[observed], minlength=period)
                template = sums / (counts[period] + self.phase_shrinkage)
                template -= template.mean()
                fitted += template[phase_indices[period]] - old_contribution
                templates[period] = template
            if observed.any():
                shift = float((history[observed] - fitted[observed]).mean())
                center += shift
                fitted += shift
        future = np.full(horizon, center)
        for period in periods:
            future += templates[period][leads % period]
        support = {str(period): {"phase_entries": period,
                                "phases_with_two_observations": int((counts[period] >= 2).sum()),
                                "minimum_observed_phase_count": int(counts[period].min())} for period in periods}
        return fitted, future, sum(len(t) for t in templates.values()), support

    def _forecast_extra(self, history, observed, horizon, spec):
        diagnostic = {"history_length": int(len(history)), "variant": spec.variant,
                      "periods": list(spec.periods), "context_only": True,
                      "unobserved_regression_targets": 0, "phase_template_values": 0}
        if not history.size:
            return np.zeros(horizon), 0, {**diagnostic, "fallback": "empty_history"}
        if spec.variant == "point_ar8":
            tail = history[-128:]
            valid = observed[-128:]
            center = float(tail[valid].mean()) if valid.any() else 0.0
            residual, count, rows, reason = self._short_ar(history - center, observed, horizon)
            prediction = center + residual
            coefficients = 1 + count
            diagnostic.update(ar_coefficients=count, fit_rows=rows, fallback=reason)
        else:
            fitted, prediction, entries, support = self._phase_decomposition(history, observed, horizon, spec.periods)
            residual, count, rows, reason = self._short_ar(history - fitted, observed, horizon)
            prediction += residual
            coefficients = 1 + entries + count
            diagnostic.update(ar_coefficients=count, phase_template_values=entries,
                              phase_observation_support=support, fit_rows=rows, fallback=reason)
        clip_period = min(max((1, *spec.periods)), history.size)
        return self._clip(prediction, history, clip_period), coefficients, diagnostic

    def _forecast_states(self, history, horizon, specs):
        result = np.empty((horizon, len(specs)))
        old = [i for i, spec in enumerate(specs) if not isinstance(spec, _PhaseResidualState)]
        if old:
            result[:, old] = super()._forecast_states(history, horizon, [specs[i] for i in old])
        observed = self._session["observed"][:len(history)] if self._session is not None else np.ones(len(history), bool)
        total = peak = 0
        diagnostics = []
        for index, spec in enumerate(specs):
            if isinstance(spec, _PhaseResidualState):
                result[:, index], count, diagnostic = self._forecast_extra(history, observed, horizon, spec)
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


__all__ = ["PhaseResidualCycleStateBank"]
