"""801-parameter v8 evidence gate over frozen phase-residual candidate states.

The global gate can load v8 evidence weights because the 23 evidence feature
semantics are unchanged. Phase tables/AR values remain context-fitted values,
not additional globally pretrained parameters. Further optimization is a new
experiment with explicit checkpoint lineage, not a fresh equal-budget ablation.
"""
from __future__ import annotations
from .evidence_router import EvidenceCycleRouter
from .phase_evidence_bank import PhaseEvidenceCycleStateBank


class PhaseEvidenceCycleRouter(EvidenceCycleRouter):
    def __init__(self, hidden=32, bank_config=None, bank_kind='phase_evidence'):
        if bank_kind != 'phase_evidence':
            raise ValueError('PhaseEvidenceCycleRouter requires bank_kind=phase_evidence')
        config = dict(bank_config or {})
        if config.get('inner_kind', 'phase') != 'phase':
            raise ValueError('Phase evidence requires the phase inner bank')
        super().__init__(hidden=hidden, bank_kind='evidence',
                         bank_config={**config, 'inner_kind': 'adaptive_fast'})
        self.bank = PhaseEvidenceCycleStateBank(**config)
        self.bank_kind = 'phase_evidence'
        self.bank_config = self.bank.config_dict()


__all__ = ['PhaseEvidenceCycleRouter']
