"""Fixed history-only bounds on the correction from a longer-context forecast.

No global training or additional context-fitted coefficients are introduced.
The immutable v18 portfolio is evaluated at cap3072 and at a declared long cap;
this wrapper bounds only the difference between the two point forecasts.
"""
from __future__ import annotations

import numpy as np

from .extended_context_v24 import ExtendedContextPortfolioV24

CAPS = (8192, 16384)
COEFFICIENTS = (0.5, 1.0, 2.0)
SPECS = {f'context{cap}_guard{label}': (cap, coefficient)
         for cap in CAPS for label, coefficient in (('05', 0.5), ('1', 1.0), ('2', 2.0))}
VARIANTS = ('v18_control', *SPECS)
DESIGN = dict(
    format='tinycycle_guarded_context_v25', variants=list(VARIANTS), long_context_caps=list(CAPS),
    fixed_coefficients=list(COEFFICIENTS), shared_global_parameters=2430, new_global_parameters=0,
    new_context_fitted_coefficients=0, per_bank_active_coefficients_upper_bound=3238,
    single_variant_maximum_distinct_bank_calls=2, group_maximum_distinct_bank_calls=3,
    correction='float64(base) + clip(float64(long)-float64(base), -c*s_recent, c*s_recent), then float32',
    recent_window='Last3072 supplied observations, independently of long cap; no padding',
    scale='max(float64 population std of finite values, mean abs differences of original adjacent finite pairs, abs(float64 finite mean)*1e-5, 1e-5)',
    constant_rule='At least16 finite recent values and exact finite max==min: return original float32 base byte-for-byte',
    all_missing_rule='No constant override; std/diff/mean components zero, s_recent=1e-5; same clipped correction formula',
    missing_rule='Only original time-adjacent pairs with two finite endpoints contribute to meanabsdiff; gaps are not compressed',
    forecast_inputs='Visible history/H/seasonality only, no source/task name, target, metric, or learned threshold',
    candidate_selection='All six fixed guards plus base retained; no source/GIFT choice of c or context cap',
    source_scoring='Original cached normalization retained, including existing float32 constant-window scale behavior',
    input_budget='Long variants use additional observations, unlike the3072 control',
    parameter_note='2430 shared pretrained weights are not duplicated for two banks; buffers and process RSS are separate',
    coefficient_note='3238 is per-bank active bound; multiple banks and historical pseudo-prefix fits are separate work')


def recent_guard_statistics(history):
    """Stable float64 evidence using only the visible recent cap."""
    values = np.asarray(history, dtype=np.float32)
    if values.ndim != 1:
        raise ValueError('One-dimensional visible history required')
    recent = values[-3072:].astype(np.float64)
    observed = np.isfinite(recent)
    finite = recent[observed]
    count = int(observed.sum())
    if count:
        mean = float(finite.mean())
        std = float(finite.std())
        exact_constant = count >= 16 and float(finite.max()) == float(finite.min())
    else:
        mean = std = 0.
        exact_constant = False
    pairs = observed[:-1] & observed[1:]
    mean_absolute_difference = float(np.abs(recent[1:][pairs] - recent[:-1][pairs]).mean()) if pairs.any() else 0.
    scale = max(std, mean_absolute_difference, abs(mean) * 1e-5, 1e-5)
    if not np.isfinite(scale) or scale <= 0:
        raise FloatingPointError('Invalid history-only correction scale')
    return dict(recent_length=len(recent), finite_count=count, adjacent_finite_pairs=int(pairs.sum()),
                finite_mean=mean, population_std=std, mean_absolute_difference=mean_absolute_difference,
                recent_scale=scale, exact_constant=bool(exact_constant))


def guard_from_cached(history, base, long, coefficient):
    """Pure postfilter; inputs contain forecasts, never actual future labels."""
    if coefficient not in COEFFICIENTS or isinstance(coefficient, (bool, np.bool_)):
        raise ValueError('Coefficient is not one of the six predeclared recipes')
    base, long = np.asarray(base), np.asarray(long)
    if (base.dtype != np.float32 or long.dtype != np.float32 or base.ndim != 1
            or base.size < 1 or long.shape != base.shape or not np.isfinite(base).all()
            or not np.isfinite(long).all()):
        raise ValueError('Expected two equal-shape finite float32 forecasts')
    stats = recent_guard_statistics(history)
    if stats['exact_constant'] or np.array_equal(base, long):
        return base.copy()
    delta = long.astype(np.float64) - base.astype(np.float64)
    bound = coefficient * stats['recent_scale']
    point = (base.astype(np.float64) + np.clip(delta, -bound, bound)).astype(np.float32)
    # Preserve zero correction (including the sign of a float32 zero).
    point[delta == 0] = base[delta == 0]
    if not np.isfinite(point).all():
        raise FloatingPointError('Nonfinite guarded forecast')
    return point


def guarded_from_cached(history, base, long8192, long16384):
    """All seven fixed outputs from the three already-frozen raw predictions."""
    long = {8192: long8192, 16384: long16384}
    output = {'v18_control': np.array(base, copy=True)}
    for name, (cap, coefficient) in SPECS.items():
        output[name] = guard_from_cached(history, base, long[cap], coefficient)
    return output


class GuardedContextPortfolioV25:
    parameter_count = 2430
    variants = VARIANTS

    def __init__(self, portfolio_json):
        self.unfiltered = ExtendedContextPortfolioV24(portfolio_json)
        self.last_details = {}

    def predict_all(self, history, horizon, seasonality=1):
        x = self.unfiltered._history(history, horizon, seasonality)
        raw = self.unfiltered.predict_all(x, horizon, seasonality)
        result = guarded_from_cached(x, raw['v18_control'], raw['context8192'], raw['context16384'])
        self.last_details = dict(guard=recent_guard_statistics(x), banks=self.unfiltered.last_details)
        return result

    def predict(self, history, horizon, seasonality=1, variant='context8192_guard1'):
        if variant not in VARIANTS:
            raise ValueError('Unknown fixed guard recipe')
        x = self.unfiltered._history(history, horizon, seasonality)
        base = self.unfiltered.predict(x, horizon, seasonality, 'v18_control')
        if variant == 'v18_control':
            return base
        cap, coefficient = SPECS[variant]
        long = base if len(x) <= 3072 else self.unfiltered.predict(x, horizon, seasonality, f'context{cap}')
        return guard_from_cached(x, base, long, coefficient)


__all__ = ['GuardedContextPortfolioV25', 'recent_guard_statistics', 'guard_from_cached',
           'guarded_from_cached', 'CAPS', 'COEFFICIENTS', 'SPECS', 'VARIANTS', 'DESIGN']
