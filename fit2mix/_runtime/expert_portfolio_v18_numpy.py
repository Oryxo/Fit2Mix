"""History-structure summaries and data-only inference for a tiny portfolio.

Only columns encoding visible-history statistics are read by structure_summary.
No target, task identity, source identity, pseudo-error or forecast output enters
the outer router. Candidate period discovery remains the frozen bank algorithm.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np
from .numpy_router_v2 import NumpyRouterV2,canonical_sha256

EXPERT_NAMES=('short','periodic','local')
SUMMARY_NAMES=('log_context_length','missing_fraction','recent_shift_div5','noise_div2',
               'best_period_log','best_period_stability','periodic_gain','shortness')


def structure_summary(features):
    features=np.asarray(features,dtype=np.float64)
    if features.ndim!=2 or features.shape[0]<1 or features.shape[1]!=23 or not np.isfinite(features).all():
        raise ValueError('Expected finite nonempty state-by23 history evidence')
    n=max(float(np.expm1(features[0,10]*np.log(16385.))),0.)
    periods=np.maximum(np.expm1(features[:,4]*np.log(2049.)),1.)
    lag1=features[periods<1.5,7]
    lag1_stability=float(lag1[0]) if lag1.size else 0.
    eligible=np.flatnonzero(periods>=1.5)
    best_period_log,best_stability,periodic_gain=0.,lag1_stability,0.
    if eligible.size:
        support=np.minimum(n/(4*periods[eligible]),1.)
        gain=np.clip((features[eligible,7]-lag1_stability)/.25,0.,1.)*support
        index=int(eligible[int(np.argmax(gain))])
        best_period_log=float(features[index,4]);best_stability=float(features[index,7])
        periodic_gain=float(gain.max())
    return np.asarray([features[0,10],features[0,9],np.clip(features[0,11]/5,-1,1),
        np.clip(features[0,12]/2,0,1),best_period_log,best_stability,periodic_gain,
        1/(1+n/128)],dtype=np.float32)


def structural_membership(summary):
    summary=np.asarray(summary,dtype=np.float32)
    if summary.shape[-1]!=8 or not np.isfinite(summary).all():raise ValueError('Expected finite8 history summary')
    short,periodic=summary[...,7],summary[...,6]
    raw=np.stack((short,periodic,(1-short)*(1-periodic)),axis=-1)
    raw=np.float32(.1)+np.float32(2.)*raw
    return raw/raw.sum(axis=-1,keepdims=True)


class NumpyExpertPortfolioV18:
    def __init__(self,path):
        path=Path(path);payload=json.loads(path.read_text())
        if payload.get('format')!='tinycycle_expert_portfolio_v18':raise ValueError('Unknown portfolio format')
        digest=payload.get('payload_sha256');body={k:v for k,v in payload.items() if k!='payload_sha256'}
        if canonical_sha256(body)!=digest:raise ValueError('Portfolio payload hash mismatch')
        if payload['feature_names']!=list(SUMMARY_NAMES) or payload['parameters']!=2430:raise ValueError('Invalid portfolio schema')
        if hashlib.sha256(Path(__file__).read_bytes()).hexdigest()!=payload['numpy_module_sha256']:raise ValueError('Portfolio runtime changed')
        self.payload=payload;self.experts=[]
        for name in EXPERT_NAMES:
            entry=payload['experts'][name];relative=Path(entry['file'])
            if relative.is_absolute() or '..' in relative.parts:raise ValueError('Unsafe expert path')
            file=path.parent/relative
            if hashlib.sha256(file.read_bytes()).hexdigest()!=entry['sha256']:raise ValueError('Expert JSON changed')
            self.experts.append(NumpyRouterV2.load(file))
        configs=[(r.hidden,r.bank_kind,r.bank_config) for r in self.experts]
        if any(config!=configs[0] for config in configs):raise ValueError('Experts must share one state bank')
        self.router_weight=np.asarray(payload['router_weight'],dtype=np.float32)
        self.router_bias=np.asarray(payload['router_bias'],dtype=np.float32)
        if self.router_weight.shape!=(3,8) or self.router_bias.shape!=(3,) or not np.isfinite(self.router_weight).all() or not np.isfinite(self.router_bias).all():raise ValueError('Invalid router arrays')
        self.bank=self.experts[0].bank

    def route_weights(self,features,mode='learned'):
        summary=structure_summary(features);prior=structural_membership(summary)
        if mode=='equal':return np.full(3,1/3,dtype=np.float64)
        if mode=='prior':return prior.astype(np.float64)
        if mode!='learned':raise ValueError('Unknown routing mode')
        adjustment=2*np.tanh(np.einsum('f,ef->e',summary,self.router_weight,optimize=False)+self.router_bias)
        scores=np.log(prior)+adjustment;scores-=scores.max()
        result=np.exp(scores);return (result/result.sum()).astype(np.float64)

    def weights_numpy(self,output,mode='learned'):
        expert_weights=np.stack([r._weights(output.features,output.weights) for r in self.experts])
        return np.einsum('e,es->s',self.route_weights(output.features,mode),expert_weights,optimize=False)

    def predict(self,history,horizon,seasonality=1,mode='learned'):
        output=self.bank.generate(history,horizon,seasonality)
        return np.einsum('hs,s->h',output.states,self.weights_numpy(output,mode),optimize=False).astype(np.float32)


__all__=['EXPERT_NAMES','SUMMARY_NAMES','structure_summary','structural_membership','NumpyExpertPortfolioV18']
