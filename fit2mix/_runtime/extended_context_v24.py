"""Reuse one frozen 2430-weight TinyCycle portfolio at larger history caps.

The statistical/model state construction is unchanged. The extra observations
and their computation are an explicit inference-budget change, not training.
"""
import numpy as np

from .pole_expert_portfolio_v18 import PoleExpertPortfolioV18

CAPS = (3072, 8192, 16384)
VARIANTS = ('v18_control', 'context8192', 'context8192_blend25', 'context8192_blend50',
            'context16384', 'context16384_blend25', 'context16384_blend50')
DESIGN = dict(format='tinycycle_extended_context_v24', history_caps=list(CAPS),
              global_parameters=2430, pretrained_weights_unchanged=True,
              local_parameter_slots_peak_upper_bound=3238,
              sum_of_three_per_bank_active_slot_bounds=9714,
              cumulative_fits_note='Historical pseudo-prefix refits are extra; measure actual cumulative fitted coefficients separately',
              history='Float32 tail at each cap; shorter histories preserved, no padding or extrapolation',
              readout='Unchanged pole-repair bank and learned 3-expert readout',
              blends='Fixed 25%/50% larger-context forecast plus remaining original3072 forecast',
              period='Frequency metadata only; discovery and all fitting use their own observed prefixes',
              comparison='Same forecast origins, horizons and metrics; extra input observations and computation explicitly differ',
              zero_history='Original v18 finite fallback', no_forecast_labels=True)


class ExtendedContextPortfolioV24:
    parameter_count = 2430
    variants = VARIANTS

    def __init__(self, portfolio_json):
        self.parent = PoleExpertPortfolioV18(portfolio_json)
        self.last_details = {}

    @staticmethod
    def _history(history, horizon, seasonality):
        x = np.asarray(history, dtype=np.float32)
        if x.ndim != 1:
            raise ValueError('One-dimensional history required')
        for name, value in [('horizon', horizon), ('seasonality', seasonality)]:
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
                raise ValueError(name + ' must be a positive integer')
        return x

    def predict_all(self, history, horizon, seasonality=1):
        x = self._history(history, horizon, seasonality)
        points, computed, details = {}, {}, {}
        for cap in CAPS:
            size = min(cap, len(x))
            if size not in computed:
                result = self.parent.predict_with_details(x[-size:] if size else x[:0], horizon, seasonality)
                computed[size] = result
            result = computed[size]
            points[cap] = result.prediction
            details[str(cap)] = dict(actual_context=size, periods=list(result.output.periods),
                                     state_names=list(result.output.state_names),
                                     discovery_cutoff=result.output.discovery_cutoff,
                                     full_context_coefficients=result.output.full_context_coefficients,
                                     peak_live_context_coefficients=result.output.peak_live_context_coefficients,
                                     cumulative_context_coefficients=result.output.cumulative_context_coefficients)
        output = {'v18_control': points[3072].copy()}
        for cap in CAPS[1:]:
            output[f'context{cap}'] = points[cap].copy()
            for percentage in (25, 50):
                alpha = percentage / 100.
                output[f'context{cap}_blend{percentage}'] = (
                    (1 - alpha) * points[3072].astype(np.float64) + alpha * points[cap].astype(np.float64)).astype(np.float32)
        if tuple(output) != VARIANTS or any(a.shape != (horizon,) or not np.isfinite(a).all() for a in output.values()):
            raise FloatingPointError('Invalid extended-context forecast')
        self.last_details = dict(banks=details, distinct_bank_calls=len(computed))
        return output

    def predict(self, history, horizon, seasonality=1, variant='context8192'):
        if variant not in VARIANTS:
            raise ValueError('Unknown frozen context recipe')
        x = self._history(history, horizon, seasonality)
        cap = 3072 if variant == 'v18_control' else int(variant.split('_')[0].removeprefix('context'))
        point = self.parent.predict(x[-cap:], horizon, seasonality)
        if '_blend' not in variant or len(x) <= 3072:
            return point
        alpha = int(variant.rsplit('blend', 1)[1]) / 100.
        base = self.parent.predict(x[-3072:], horizon, seasonality)
        return ((1 - alpha) * base.astype(np.float64) + alpha * point.astype(np.float64)).astype(np.float32)


__all__ = ['ExtendedContextPortfolioV24', 'CAPS', 'VARIANTS', 'DESIGN']
