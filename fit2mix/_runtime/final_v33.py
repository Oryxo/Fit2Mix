"""Single original v33 teacher readout: two banks, 2430 loaded global weights.

This NumPy-only adapter preserves the frozen composed-v33 prediction arithmetic.
It uses the pre-v51 teacher assets named by final_model.json, with no retraining.
Instances own mutable bank workspaces and are not reentrant.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from .adaptive_portfolio_v18 import AdaptivePortfolioEvidence
from .expert_portfolio_v18_numpy import NumpyExpertPortfolioV18
from .guarded_context_v25 import guard_from_cached
from .robust_phase_v25 import RobustPhaseEvidenceV25

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SELECTION = Path(__file__).resolve().parents[1] / 'weights/final_model.json'
VARIANT = 'reader_teacher__robust16384_guard2'
RUNTIME_FILES = (
    'final_v33.py', 'adaptive_portfolio_v18.py', 'expert_portfolio_v18_numpy.py',
    'guarded_context_v25.py', 'robust_phase_v25.py', 'pole_expert_portfolio_v18.py',
    'extended_context_v24.py', 'numpy_router_v2.py', 'phase_evidence_bank.py',
    'evidence_bank.py', 'cycle_phase_residual.py', 'cycle_residual.py',
    'cycle_adaptive_fast.py', 'cycle_adaptive.py', 'state_bank.py',
)


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class FinalV33:
    """Only one teacher portfolio is loaded; both banks share its 2430 weights.

    Optional portfolio_json may relocate the exact original portfolio bytes.
    Local fitted coefficient slots (<=3238 per bank) exclude forecast buffers;
    two banks and their historical pseudo-origin refits remain separate work.
    """
    variant = VARIANT
    parameter_count = 2430
    context_coefficients_upper_bound = 3238
    context_caps = (3072, 16384)

    def __init__(self, portfolio_json=None, *, selection_json=DEFAULT_SELECTION):
        selection_json = Path(selection_json).resolve()
        selection = json.loads(selection_json.read_text())
        if (selection.get('variant') != VARIANT
                or selection.get('direct_GIFT_test_label_gradient_training') is not False
                or selection.get('global_pretrained_parameters') != self.parameter_count):
            raise ValueError('Expected the original pre-v51 final v33 selection')
        entries = [entry for entry in selection['frozen_model_files']
                   if Path(entry['path']).name == 'portfolio.json']
        if len(entries) != 1:
            raise ValueError('Expected exactly one original teacher portfolio')
        entry = entries[0]
        self.portfolio_json = Path(portfolio_json or ROOT / entry['path']).resolve()
        if _sha(self.portfolio_json) != entry['sha256']:
            raise ValueError('Original teacher portfolio SHA mismatch')
        self.files_sha256 = {str(selection_json): _sha(selection_json),
                             str(self.portfolio_json): entry['sha256']}
        self.portfolio = NumpyExpertPortfolioV18(self.portfolio_json)
        provenance = self.portfolio.payload.get('provenance', {})
        if (provenance.get('arm') != 'teacher70_truth30'
                or provenance.get('gift_targets_used') is not False):
            raise ValueError('Expected original source-trained teacher readout')
        loaded = sum(expert.parameter_count for expert in self.portfolio.experts)
        loaded += self.portfolio.router_weight.size + self.portfolio.router_bias.size
        if loaded != self.parameter_count:
            raise ValueError('Expected exactly 2430 loaded global parameters')
        config = self.portfolio.experts[0].bank_config
        if any(expert.bank_kind != 'phase_evidence' or expert.bank_config != config
               for expert in self.portfolio.experts):
            raise ValueError('Expected a shared frozen phase-evidence configuration')
        for asset in self.portfolio.payload['experts'].values():
            path = self.portfolio_json.parent / asset['file']
            self.files_sha256[str(path)] = asset['sha256']
        self.original_bank = AdaptivePortfolioEvidence('pole_repair', **config)
        self.robust_bank = RobustPhaseEvidenceV25(**config)
        self.runtime_sha256 = {name: _sha(Path(__file__).parent / name) for name in RUNTIME_FILES}
        self.last_details = {}
        self.verify_assets()

    def verify_assets(self):
        for path, digest in self.files_sha256.items():
            if _sha(path) != digest:
                raise ValueError('Frozen selection or readout asset changed: ' + path)
        for name, digest in self.runtime_sha256.items():
            if _sha(Path(__file__).parent / name) != digest:
                raise ValueError('Prediction runtime changed: ' + name)

    def _point(self, bank, history, horizon, seasonality, cap):
        served = history[-cap:]
        output = bank.generate(served, horizon, seasonality)
        if max(output.full_context_coefficients, output.peak_live_context_coefficients) > 3238:
            raise ValueError('Frozen context coefficient bound exceeded')
        weights = self.portfolio.weights_numpy(output, mode='learned')
        point = np.einsum('hs,s->h', output.states, weights, optimize=False).astype(np.float32)
        if point.shape != (horizon,) or not np.isfinite(point).all():
            raise FloatingPointError('Expected a finite H-vector')
        detail = dict(requested_cap=cap, actual_context=len(served),
                      empty_context=not bool(np.isfinite(served).any()),
                      state_count=len(output.state_names),
                      full_context_coefficients=output.full_context_coefficients,
                      peak_live_context_coefficients=output.peak_live_context_coefficients,
                      cumulative_context_coefficients=output.cumulative_context_coefficients)
        return point, detail

    def predict_numpy(self, history, horizon, seasonality=1):
        original = np.asarray(history)
        if original.ndim != 1 or original.dtype.kind not in 'fiub':
            raise ValueError('One-dimensional real visible history required')
        for name, value in [('horizon', horizon), ('seasonality', seasonality)]:
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
                raise ValueError(name + ' must be a positive integer')
        x = np.array(original, dtype=np.float32, copy=True)
        x.flags.writeable = False
        self.last_details = {}
        base, short_detail = self._point(self.original_bank, x, horizon, seasonality, 3072)
        long, long_detail = self._point(self.robust_bank, x, horizon, seasonality, 16384)
        point = guard_from_cached(x, base, long, 2.)
        banks = [short_detail, long_detail]
        self.last_details = dict(variant=VARIANT, loaded_global_parameters=2430,
                                 active_global_parameters=2430, distinct_bank_calls=2, banks=banks,
                                 sequential_peak_context_coefficients=max(b['peak_live_context_coefficients'] for b in banks),
                                 cumulative_context_coefficients=sum(b['cumulative_context_coefficients'] for b in banks))
        return point

    predict = predict_numpy


__all__ = ['FinalV33', 'VARIANT', 'DEFAULT_SELECTION', 'RUNTIME_FILES']
