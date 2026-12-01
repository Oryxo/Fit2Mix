"""Frozen learned three-expert readout over the frozen pole-repair state bank."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np

from .adaptive_portfolio_v18 import AdaptivePortfolioEvidence
from .expert_portfolio_v18_numpy import NumpyExpertPortfolioV18

MODES=('pole_repair_learned',)
DESIGNS={'pole_repair_learned':dict(
    bank='Exact frozen AdaptivePortfolioEvidence(mode=pole_repair)',
    readout='Exact NumpyExpertPortfolioV18.weights_numpy(output,mode=learned)',
    expert_inputs='New bank features and prior for all three source-trained experts',
    outer_router='Original fixed 27 parameters on eight history-only summary features',
    global_parameters=2430,local_slots_upper_bound=3238,new_global_training=False)}


@dataclass(frozen=True)
class PoleExpertDetails:
    prediction: np.ndarray
    weights: np.ndarray
    output: object


class PoleExpertPortfolioV18:
    """2430 stored pretrained weights, unchanged by this composition experiment.

    Three 801-parameter experts plus the 27-parameter outer router. No old v12
    gate is loaded into this predictor. The extra original baseline is loaded
    by validation code only. Context coefficients remain bounded by 3238.
    """
    def __init__(self,portfolio_json,mode='pole_repair_learned'):
        if mode!='pole_repair_learned':
            raise ValueError('Only the predeclared learned pole composition is supported')
        self.portfolio=NumpyExpertPortfolioV18(portfolio_json)
        config=self.portfolio.experts[0].bank_config
        if any(expert.bank_kind!='phase_evidence' for expert in self.portfolio.experts):
            raise ValueError('Frozen phase-evidence experts are required')
        self.bank=AdaptivePortfolioEvidence('pole_repair',**config)
        self.mode=mode
        self.parameter_count=2430

    def weights_numpy(self,output):
        return self.portfolio.weights_numpy(output,mode='learned')

    def predict_with_details(self,history,horizon,seasonality=1,observed_mask=None):
        output=self.bank.generate(history,horizon,seasonality,observed_mask)
        weights=self.weights_numpy(output)
        point=np.einsum('hs,s->h',output.states,weights,optimize=False).astype(np.float32)
        if point.shape!=(horizon,) or not np.isfinite(point).all():
            raise FloatingPointError('Expected H finite predictions')
        return PoleExpertDetails(point,weights,output)

    def predict(self,history,horizon,seasonality=1):
        return self.predict_with_details(history,horizon,seasonality).prediction


__all__=['MODES','DESIGNS','PoleExpertPortfolioV18']
