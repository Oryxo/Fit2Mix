"""Three801 gates plus a27-parameter history-only outer router."""
from __future__ import annotations
import numpy as np
import torch
from torch import nn
from .phase_evidence_router import PhaseEvidenceCycleRouter
from .expert_portfolio_v18_numpy import structure_summary


class ExpertPortfolioV18(nn.Module):
    def __init__(self,expert_config):
        super().__init__()
        self.experts=nn.ModuleList([PhaseEvidenceCycleRouter(**expert_config) for _ in range(3)])
        self.route=nn.Linear(8,3)
        nn.init.zeros_(self.route.weight);nn.init.zeros_(self.route.bias)
        self.expert_config=expert_config;self.mode='learned';self.bank=self.experts[0].bank

    @property
    def parameter_count(self):return sum(p.numel() for p in self.parameters())

    def route_weights(self,summary,mode=None):
        mode=self.mode if mode is None else mode
        if mode=='equal':return torch.ones_like(summary[:,:3])/3
        short,periodic=summary[:,7],summary[:,6]
        prior=.1+2*torch.stack((short,periodic,(1-short)*(1-periodic)),dim=-1)
        prior=prior/prior.sum(-1,keepdim=True)
        if mode=='prior':return prior
        if mode!='learned':raise ValueError('Unknown routing mode')
        return torch.softmax(prior.log()+2*torch.tanh(self.route(summary)),dim=-1)

    def forward(self,features,prior,candidate_mask=None,summary=None):
        if summary is None:
            if candidate_mask is None:candidate_mask=torch.ones(features.shape[:2],dtype=torch.bool)
            summaries=[structure_summary(f[m].detach().cpu().numpy()) for f,m in zip(features,candidate_mask)]
            summary=torch.from_numpy(np.stack(summaries))
        weights=torch.stack([expert(features,prior,candidate_mask) for expert in self.experts],dim=1)
        return (self.route_weights(summary)[:,:,None]*weights).sum(1)

    def freeze_experts(self):
        for expert in self.experts:expert.requires_grad_(False)


__all__=['ExpertPortfolioV18']
