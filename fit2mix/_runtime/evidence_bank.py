"""Stable, origin-wise evidence over an unchanged context-only state bank.

This is a composition wrapper, not a new pretrained model. It preserves state
forecasts, three pseudo origins, period discovery, coefficient accounting, and
23 feature positions. FEATURE_SEMANTICS documents changed meanings: old router
weights must not be treated as calibrated for this evidence without training.
Only observed context enters the API; pseudo labels never enter prefix fitting.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import numpy as np

from .cycle_adaptive import AdaptiveCycleStateBankOutput
from .cycle_adaptive_fast import FastAdaptiveCycleStateBank
from .state_bank import FEATURE_NAMES, _KINDS, _observations, _scale

SEMANTICS_VERSION = 'prefix-stable-origin-log-regret-v1'
FEATURE_SEMANTICS = {
    FEATURE_NAMES[0]: 'mean over origins of log1p(MAE / stable prefix-only scale)',
    FEATURE_NAMES[1]: 'mean over origins of log(error_s + eps) - log(best_error + eps)',
    FEATURE_NAMES[2]: 'standard deviation over origins of the same log regret',
    FEATURE_NAMES[7]: 'cycle stability using max(full filled-history std, stable full-context scale)',
    FEATURE_NAMES[12]: 'difference std divided by max(full filled-history std, stable full-context scale)',
    FEATURE_NAMES[11]: 'recent minus full level divided by stable full-context scale',
    FEATURE_NAMES[13]: 'forecast mean minus recent level divided by stable full-context scale',
    FEATURE_NAMES[14]: 'forecast standard deviation divided by stable full-context scale',
}


def stable_history_scale(values: np.ndarray, observed: np.ndarray | None = None) -> float:
    """History-only std scale; constants/missing contexts use scale one.

    The small relative level floor and absolute floor avoid amplifying tiny
    numerical fluctuations. No future values or pseudo labels set this scale.
    """
    x = np.asarray(values, dtype=np.float64)
    mask = np.isfinite(x)
    if observed is not None:
        mask &= np.asarray(observed, dtype=bool)
    finite = x[mask]
    if not finite.size:
        return 1.0
    spread = float(np.std(finite))
    if spread <= 1e-8:
        return 1.0
    scale = max(spread, 1e-5 * float(np.mean(np.abs(finite))), 1e-4)
    if not np.isfinite(scale):
        raise FloatingPointError('Nonfinite observed-prefix scale')
    return scale


@dataclass(frozen=True)
class EvidenceBankOutput(AdaptiveCycleStateBankOutput):
    evidence_semantics_version: str
    evidence_scale: float
    relative_log_evidence: np.ndarray
    origin_mae: np.ndarray
    origin_scales: np.ndarray
    evidence_origins: tuple[int, ...]
    feature_semantics: dict[str, str]


class EvidenceCycleStateBank:
    """Compose the v4 fast bank or residual bank with stable prefix evidence.

    ``pseudo_mae`` retains its MAE meaning, now using stable prefix scales.
    The prior uses ``relative_log_evidence``; it never takes a logarithm after
    averaging raw origin errors. ``scale`` intentionally remains the old bank's
    difference scale, for unchanged reporting of historical normalized MAE.
    ``evidence_scale`` exposes the new full-context scale explicitly.

    The prior is an untrained initialization, not an improvement claim. It mixes
    5% uniform mass by default so candidates are not numerically eliminated.
    Composition owns the inner bank; concurrent calls are rejected as before.
    """
    feature_names = FEATURE_NAMES
    evidence_semantics_version = SEMANTICS_VERSION
    pretrained_parameter_count = 0
    context_adaptation_enabled = True

    def __init__(self, *, inner_kind: str = 'adaptive_fast', bank_config: dict | None = None,
                 error_epsilon: float = .05, prior_temperature: float = 1.,
                 prior_floor_mass: float = .05,
                 evidence_semantics_version: str = SEMANTICS_VERSION) -> None:
        if evidence_semantics_version != SEMANTICS_VERSION:
            raise ValueError('Unsupported evidence feature semantics version')
        config = dict(bank_config or {})
        if config.get('validation_origins', 3) != 3:
            raise ValueError('Evidence wrapper fixes validation_origins=3')
        if not np.isfinite(error_epsilon) or error_epsilon <= 0:
            raise ValueError('error_epsilon must be positive and finite')
        if not np.isfinite(prior_temperature) or prior_temperature <= 0:
            raise ValueError('prior_temperature must be positive and finite')
        if not np.isfinite(prior_floor_mass) or not 0 <= prior_floor_mass <= 1:
            raise ValueError('prior_floor_mass must lie in [0,1]')
        if inner_kind == 'adaptive_fast':
            self.inner = FastAdaptiveCycleStateBank(**config)
        elif inner_kind == 'residual':
            from .cycle_residual import ResidualCycleStateBank
            self.inner = ResidualCycleStateBank(**config)
        else:
            raise ValueError('inner_kind must be adaptive_fast or residual')
        self._active = False
        self.inner_kind = inner_kind
        self.bank_config = config
        self.error_epsilon = float(error_epsilon)
        self.prior_temperature = float(prior_temperature)
        self.prior_floor_mass = float(prior_floor_mass)

    @property
    def context_coefficients_upper_bound(self) -> int:
        return self.inner.context_coefficients_upper_bound

    @property
    def total_states_upper_bound(self) -> int:
        return getattr(self.inner, 'total_states_upper_bound', self.inner.max_states)

    def config_dict(self) -> dict[str, Any]:
        return dict(inner_kind=self.inner_kind, bank_config=dict(self.bank_config),
                    error_epsilon=self.error_epsilon, prior_temperature=self.prior_temperature,
                    prior_floor_mass=self.prior_floor_mass,
                    evidence_semantics_version=SEMANTICS_VERSION)

    def generate(self, history: np.ndarray, horizon: int, seasonality: int = 1,
                 observed_mask: np.ndarray | None = None) -> EvidenceBankOutput:
        if self._active:
            raise RuntimeError('Concurrent/reentrant evidence generation is unsupported')
        self._active = True
        try:
            return self._generate(history, horizon, seasonality, observed_mask)
        finally:
            self._active = False

    def _generate(self, history: np.ndarray, horizon: int, seasonality: int = 1,
                  observed_mask: np.ndarray | None = None) -> EvidenceBankOutput:
        if not isinstance(horizon, (int, np.integer)) or isinstance(horizon, (bool, np.bool_)) or horizon < 1:
            raise ValueError('horizon must be a positive integer')
        if not isinstance(seasonality, (int, np.integer)) or isinstance(seasonality, (bool, np.bool_)) or seasonality < 1:
            raise ValueError('seasonality must be a positive integer')
        if self.inner._session is not None or self.inner._prefix_work is not None:
            raise RuntimeError('Concurrent/reentrant evidence generation is unsupported')
        values, observed = _observations(history, observed_mask)
        n = values.size
        vh = min(horizon, 128, max(1, n // 5))
        origins = tuple(sorted(n-k*vh for k in range(1, 4) if n-k*vh >= 8))
        cutoff = origins[0] if origins else n
        periods = self.inner._discover_periods(values[:cutoff], int(seasonality))
        specs = self.inner._specifications(periods)
        session = {'observed': observed, 'full_length': n, 'peak': 0, 'full': 0,
                   'cumulative': 0, 'diagnostics': []}
        errors, scales, used_origins = [], [], []
        evidence = 0
        self.inner._session = session
        try:
            states = self.inner._forecast_states(values, horizon, specs)
            if not np.isfinite(states).all():
                raise FloatingPointError('Nonfinite state forecast')
            for origin in origins:
                stop = min(n, origin+vh)
                label_mask = observed[origin:stop]
                if not label_mask.any():
                    continue
                # Compute scale before accessing this origin's pseudo labels.
                prefix_scale = stable_history_scale(values[:origin], observed[:origin])
                predicted = self.inner._forecast_states(values[:origin], stop-origin, specs)
                error = np.abs(predicted[label_mask]-values[origin:stop][label_mask, None]).mean(0)/prefix_scale
                if not np.isfinite(error).all():
                    raise FloatingPointError('Nonfinite prefix forecast evidence')
                errors.append(error)
                scales.append(prefix_scale)
                used_origins.append(origin)
                evidence += int(label_mask.sum())
        finally:
            self.inner._session = None
            # FastAdaptive clears its cache in its own finally; explicitly clear
            # here as well if a custom/instrumented prefix method raised early.
            self.inner._prefix_work = None
        count = len(specs)
        if errors:
            origin_mae = np.stack(errors)
            log_error = np.log(origin_mae+self.error_epsilon)
            log_regret = log_error-log_error.min(axis=1, keepdims=True)
            relative = log_regret.mean(0)
            pseudo_mae = origin_mae.mean(0)
            error_feature = np.log1p(origin_mae).mean(0)
            error_std = log_regret.std(0)
            logits = -(relative-relative.min())/self.prior_temperature
            prior = np.exp(np.maximum(logits, -700))
            prior /= prior.sum()
            weights = (1-self.prior_floor_mass)*prior+self.prior_floor_mass/count
        else:
            origin_mae = np.empty((0, count), dtype=np.float64)
            relative = pseudo_mae = error_feature = error_std = np.zeros(count)
            weights = np.zeros(count)
            weights[0] = 1.
        evidence_scale = stable_history_scale(values, observed)
        features = np.zeros((count, len(FEATURE_NAMES)), dtype=np.float64)
        mean = float(values.mean()) if n else 0.
        recent = float(values[-32:].mean()) if n else 0.
        spread = float(values.std()) if n else 0.
        noise = float(np.std(np.diff(values))) if n > 1 else 0.
        missing_fraction = 1-float(observed.mean()) if n else 1.
        stability = {}
        for index, spec in enumerate(specs):
            p = spec.period
            if p not in stability:
                difference = float(np.mean(np.abs(values[p:]-values[:-p]))) if n > p else evidence_scale
                stability[p] = float(np.exp(-min(difference/max(spread, evidence_scale), 50.)))
            features[index, :15] = (
                error_feature[index], relative[index], error_std[index],
                evidence/max(1, len(origins)*vh), np.log1p(p)/np.log(2049.),
                np.log1p(spec.memory)/np.log(65.), min(n/max(1, p*spec.memory), 1.),
                stability[p], np.log1p(horizon/p)/np.log(2049.), missing_fraction,
                np.log1p(n)/np.log(16385.), (recent-mean)/evidence_scale,
                noise/max(spread, evidence_scale),
                (float(states[:, index].mean())-recent)/evidence_scale,
                float(states[:, index].std())/evidence_scale,
            )
            features[index, 15+_KINDS.index(spec.kind)] = 1.
        if not np.isfinite(features).all() or not np.isfinite(weights).all():
            raise FloatingPointError('Nonfinite evidence feature or prior')
        features = np.clip(features, -50., 50.)
        prediction = np.einsum('hs,s->h', states, weights, optimize=False)
        if not np.isfinite(prediction).all():
            raise FloatingPointError('Nonfinite mixture forecast')
        return EvidenceBankOutput(
            states=states, features=features, state_names=tuple(s.name for s in specs),
            feature_names=FEATURE_NAMES, weights=weights, prediction=prediction,
            pseudo_mae=pseudo_mae, pseudo_origins=origins, validation_horizon=vh,
            periods=periods, discovery_cutoff=cutoff, scale=_scale(values),
            context_adaptation=True, pretrained_parameter_count=0,
            independent_context_coefficients_upper_bound=self.context_coefficients_upper_bound,
            peak_live_context_coefficients=session['peak'], full_context_coefficients=session['full'],
            cumulative_context_coefficients=session['cumulative'], fit_diagnostics=tuple(session['diagnostics']),
            evidence_semantics_version=SEMANTICS_VERSION, evidence_scale=evidence_scale,
            relative_log_evidence=relative, origin_mae=origin_mae,
            origin_scales=np.asarray(scales), evidence_origins=tuple(used_origins),
            feature_semantics=dict(FEATURE_SEMANTICS),
        )

    def predict(self, history: np.ndarray, horizon: int, seasonality: int = 1,
                observed_mask: np.ndarray | None = None) -> np.ndarray:
        return self.generate(history, horizon, seasonality, observed_mask).prediction


def main() -> None:
    """Run finite/state-parity checks on artificial and optional source windows."""
    import argparse
    import hashlib
    import json
    from pathlib import Path
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inner-kind', choices=['adaptive_fast', 'residual'], default='adaptive_fast')
    parser.add_argument('--source', type=Path, action='append', default=[])
    parser.add_argument('--windows-per-source', type=int, default=8)
    parser.add_argument('--seed', type=int, default=8107)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    bank = EvidenceCycleStateBank(inner_kind=args.inner_kind)
    rng = np.random.default_rng(args.seed)
    cases = [('constant_zero', np.zeros(128), 24, 24),
             ('constant_nonzero', np.full(128, 17.), 48, 24),
             ('constant_prefix_then_change', np.r_[np.zeros(64), np.arange(64.)], 24, 24),
             ('near_constant_prefix_then_change', np.r_[1e-9*rng.normal(size=64), np.arange(64.)], 24, 24),
             ('missing', np.where(np.arange(128)%3==0, np.nan, np.sin(np.arange(128)/4)), 24, 24),
             ('all_missing', np.full(32, np.nan), 8, 1), ('short', np.arange(8.), 8, 1),
             ('empty', np.array([]), 8, 1)]
    accounting = []
    for path in args.source:
        from .train import Source
        from datasets import load_from_disk
        from gluonts.time_feature import get_seasonality
        source = Source(path)
        seasonality = int(get_seasonality(load_from_disk(str(path))[0]['freq']))
        for i in range(args.windows_per_source):
            n = int(rng.choice([128, 256, 512, 1024]))
            h = int(rng.choice([24, 96, 192]))
            x, _ = source.sample(rng, n, h, 'validation', 'evidence_only')
            cases.append((source.name+':'+str(i), x, h, seasonality))
        accounting.append(source.accounting())
    results = []
    for name, x, h, p in cases:
        reference = bank.inner.generate(x, h, p)
        out = bank.generate(x, h, p)
        assert np.array_equal(out.states, reference.states)
        assert out.fit_diagnostics == reference.fit_diagnostics
        assert (out.peak_live_context_coefficients, out.full_context_coefficients, out.cumulative_context_coefficients) == (reference.peak_live_context_coefficients, reference.full_context_coefficients, reference.cumulative_context_coefficients)
        assert out.features.shape[1] == 23 and np.isfinite(out.features).all()
        assert bank.inner._session is None and bank.inner._prefix_work is None
        if len(out.origin_mae):
            log = np.log(out.origin_mae+bank.error_epsilon)
            assert np.allclose(out.relative_log_evidence, (log-log.min(1, keepdims=True)).mean(0), rtol=0, atol=0)
        results.append({'case': name, 'finite': True, 'state_and_accounting_parity': True,
                        'origins': list(out.evidence_origins), 'origin_scales': out.origin_scales.tolist(),
                        'max_relative_log_evidence': float(out.relative_log_evidence.max()),
                        'max_pseudo_mae': float(out.pseudo_mae.max())})
    report = {'semantics_version': SEMANTICS_VERSION, 'config': bank.config_dict(),
              'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'future_labels_used': False, 'source_accounting': accounting, 'checks': results,
              'limitation': 'Finite and state/accounting equivalence checks only; no accuracy superiority claim. New evidence requires separately trained gate.'}
    text = json.dumps(report, indent=2, allow_nan=False)+'\n'
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('x') as handle:
            handle.write(text)
    print(text)


__all__ = ['EvidenceCycleStateBank', 'EvidenceBankOutput', 'stable_history_scale',
           'FEATURE_SEMANTICS', 'SEMANTICS_VERSION']

if __name__ == '__main__':
    main()
