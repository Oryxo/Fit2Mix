"""A shared pretrained gate over context-generated cycle and level states.

State construction uses the observable context. Only this small router is
pretrained; the optional local AR ablation is recorded separately in its config.
"""
from __future__ import annotations
import numpy as np
import torch
from torch import nn
from .state_bank import CycleStateBank, FEATURE_NAMES


class CycleRouter(nn.Module):
    def __init__(self, hidden=16, bank_config=None, bank_kind="fixed"):
        super().__init__()
        self.hidden = hidden
        self.bank_config = dict(bank_config or {})
        self.bank_kind = bank_kind
        if bank_kind == "fixed":
            self.bank = CycleStateBank(**self.bank_config)
        elif bank_kind == "adaptive":
            from .cycle_adaptive import AdaptiveCycleStateBank
            self.bank = AdaptiveCycleStateBank(**self.bank_config)
        elif bank_kind == "adaptive_fast":
            from .cycle_adaptive_fast import FastAdaptiveCycleStateBank
            self.bank = FastAdaptiveCycleStateBank(**self.bank_config)
        else:
            raise ValueError(f"Unknown bank kind: {bank_kind}")
        self.network = nn.Sequential(nn.Linear(len(FEATURE_NAMES), hidden), nn.Tanh(),
                                     nn.Linear(hidden, 1, bias=False))
        nn.init.zeros_(self.network[-1].weight)
        self.log_prior_strength = nn.Parameter(torch.zeros(()))

    @property
    def parameter_count(self):
        return sum(p.numel() for p in self.parameters())

    def forward(self, features, prior_weights, candidate_mask=None):
        features = torch.nan_to_num(features).clamp(-10, 10)
        adjustment = 3 * torch.tanh(self.network(features).squeeze(-1))
        strength = self.log_prior_strength.clamp(-2.3, 2.3).exp()
        scores = strength * prior_weights.clamp_min(1e-12).log() + adjustment
        if candidate_mask is not None:
            scores = scores.masked_fill(~candidate_mask, -torch.inf)
        return torch.softmax(scores, dim=-1)

    def predict_numpy(self, history, horizon, seasonality=1):
        output = self.bank.generate(history, horizon, seasonality)
        features = np.clip(output.features, -10, 10)
        w1 = self.network[0].weight.detach().numpy()
        b1 = self.network[0].bias.detach().numpy()
        w2 = self.network[2].weight.detach().numpy()[0]
        hidden = np.tanh(np.einsum("sf,df->sd", features, w1, optimize=False) + b1)
        adjustment = 3 * np.tanh(np.einsum("sd,d->s", hidden, w2, optimize=False))
        strength = np.exp(float(self.log_prior_strength.detach().clamp(-2.3, 2.3)))
        scores = strength * np.log(np.maximum(output.weights, 1e-12)) + adjustment
        weights = np.exp(scores - scores.max())
        weights /= weights.sum()
        return np.einsum("hs,s->h", output.states, weights, optimize=False).astype(np.float32)
