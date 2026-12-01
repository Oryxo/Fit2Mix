"""NumPy-only stable evidence wrapper over the frozen phase-residual bank.

Only the inner context-state generator changes. Evidence scales, three pseudo
origins, feature semantics and prior initialization remain those of v8. Phase
patterns are discovered before the first pseudo label as in the frozen bank.
"""
from __future__ import annotations
from .evidence_bank import EvidenceCycleStateBank, SEMANTICS_VERSION
from .cycle_phase_residual import PhaseResidualCycleStateBank


class PhaseEvidenceCycleStateBank(EvidenceCycleStateBank):
    def __init__(self, *, inner_kind='phase', bank_config=None, error_epsilon=.05,
                 prior_temperature=1., prior_floor_mass=.05,
                 evidence_semantics_version=SEMANTICS_VERSION):
        if inner_kind != 'phase':
            raise ValueError('PhaseEvidenceCycleStateBank requires inner_kind=phase')
        super().__init__(inner_kind='adaptive_fast', bank_config=bank_config,
                         error_epsilon=error_epsilon, prior_temperature=prior_temperature,
                         prior_floor_mass=prior_floor_mass,
                         evidence_semantics_version=evidence_semantics_version)
        self.inner = PhaseResidualCycleStateBank(**self.bank_config)
        self.inner_kind = 'phase'


__all__ = ['PhaseEvidenceCycleStateBank']
