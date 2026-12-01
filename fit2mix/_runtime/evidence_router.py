"""Freshly trained 801-parameter gate over stable origin-wise evidence.

The feature semantics differ from v4/v6; old gate checkpoints are not valid
warm starts. The new state bank remains context-only and untrained by itself.
"""
from __future__ import annotations
import numpy as np
import torch
from .router import CycleRouter
from .evidence_bank import EvidenceCycleStateBank


class EvidenceCycleRouter(CycleRouter):
    def __init__(self, hidden=32, bank_config=None, bank_kind='evidence'):
        if bank_kind != 'evidence':
            raise ValueError('EvidenceCycleRouter requires bank_kind=evidence')
        super().__init__(hidden=hidden, bank_config={}, bank_kind='adaptive_fast')
        self.bank = EvidenceCycleStateBank(**dict(bank_config or {}))
        self.bank_kind = 'evidence'
        self.bank_config = self.bank.config_dict()

    def forward(self, features, prior_weights, candidate_mask=None):
        features = torch.nan_to_num(features).clamp(-10, 10)
        adjustment = 3*torch.tanh(self.network(features).squeeze(-1))
        strength = self.log_prior_strength.clamp(-4.6, 2.3).exp()
        scores = strength*prior_weights.clamp_min(1e-12).log()+adjustment
        if candidate_mask is not None:
            scores = scores.masked_fill(~candidate_mask, -torch.inf)
        return torch.softmax(scores, dim=-1)

    def weights_numpy(self, output):
        features = np.clip(output.features, -10, 10)
        w1 = self.network[0].weight.detach().numpy()
        b1 = self.network[0].bias.detach().numpy()
        w2 = self.network[2].weight.detach().numpy()[0]
        hidden = np.tanh(np.einsum('sf,df->sd', features, w1, optimize=False)+b1)
        adjustment = 3*np.tanh(np.einsum('sd,d->s', hidden, w2, optimize=False))
        strength = np.exp(float(self.log_prior_strength.detach().clamp(-4.6, 2.3)))
        scores = strength*np.log(np.maximum(output.weights, 1e-12))+adjustment
        weights = np.exp(scores-scores.max())
        return weights/weights.sum()

    def predict_numpy(self, history, horizon, seasonality=1):
        output = self.bank.generate(history, horizon, seasonality)
        return np.einsum('hs,s->h', output.states, self.weights_numpy(output), optimize=False).astype(np.float32)


__all__ = ['EvidenceCycleRouter']
