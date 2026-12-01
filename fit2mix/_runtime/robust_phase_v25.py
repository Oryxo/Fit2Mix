"""Fixed L1 phase templates over the unchanged pole bank and learned readout."""
import numpy as np

from .adaptive_portfolio_v18 import AdaptivePortfolioBank
from .phase_evidence_bank import PhaseEvidenceCycleStateBank
from .pole_expert_portfolio_v18 import PoleExpertPortfolioV18

CAPS=(3072,8192,16384)
VARIANTS=('v18_control',)+tuple(name for cap in CAPS for name in
    (f'robust{cap}',f'robust{cap}_blend25',f'robust{cap}_blend50'))
DESIGN=dict(format='tinycycle_robust_phase_v25',global_parameters=2430,
    local_parameter_slots_peak_upper_bound=3238,history_caps=list(CAPS),
    change='Only additive phase decomposition: observed median center/shift and median of observed residuals plus two zero pseudo-observations per phase',
    phase_identifiability='Subtract each template arithmetic mean after its L1 update',
    backfitting_sweeps=2,phase_pseudo_zeros=2,phase_periods='Unchanged metadata p/2p/7p, prefix support and2048 cap',
    preserved='All original state mechanisms, residual AR8, pole repair, masks, evidence,2430 learned weights',
    blends='Fixed25%/50% robust forecast plus remaining original3072 v18',
    cumulative_refits='Each full/pseudo origin is fitted independently; sum of fits is not peak/live parameter count',
    no_global_training=True,no_dataset_rules=True,no_future_inputs=True)


class RobustPhaseBankV25(AdaptivePortfolioBank):
    """No old module is changed; all methods except phase decomposition inherit."""
    def __init__(self,**config):
        super().__init__('pole_repair',**config)

    def _phase_decomposition(self,history,observed,horizon,periods):
        n=len(history)
        times=np.arange(-n+1,1)
        leads=np.arange(1,horizon+1)
        indices={p:times%p for p in periods}
        counts={p:np.bincount(indices[p][observed],minlength=p) for p in periods}
        templates={p:np.zeros(p) for p in periods}
        center=float(np.median(history[observed])) if observed.any() else 0.
        fitted=np.full(n,center)
        positions=np.flatnonzero(observed)
        for _ in range(self.backfitting_sweeps):
            for p in periods:
                old=templates[p][indices[p]]
                residual=history-fitted+old
                # Consecutive blocks have at most one entry for each phase.
                # Two always-finite zeros implement the fixed L1 shrinkage prior.
                matrix=np.full(((n+p-1)//p+2,p),np.nan)
                matrix[-2:]=0.
                matrix[positions//p,indices[p][positions]]=residual[positions]
                template=np.nanmedian(matrix,axis=0)
                template-=template.mean()
                fitted+=template[indices[p]]-old
                templates[p]=template
            if observed.any():
                shift=float(np.median((history-fitted)[observed]))
                center+=shift;fitted+=shift
        future=np.full(horizon,center)
        for p in periods:future+=templates[p][leads%p]
        support={str(p):dict(phase_entries=p,phases_with_two_observations=int((counts[p]>=2).sum()),minimum_observed_phase_count=int(counts[p].min())) for p in periods}
        return fitted,future,sum(len(t) for t in templates.values()),support


class RobustPhaseEvidenceV25(PhaseEvidenceCycleStateBank):
    def __init__(self,**config):
        super().__init__(**config)
        self.inner=RobustPhaseBankV25(**self.bank_config)


class RobustPhaseContextGroupV25:
    """One2430-weight readout, old3072 bank plus up to three robust banks."""
    variants=VARIANTS
    parameter_count=2430
    def __init__(self,portfolio_json):
        self.parent=PoleExpertPortfolioV18(portfolio_json)
        self.robust_bank=RobustPhaseEvidenceV25(**self.parent.portfolio.experts[0].bank_config)
        self.last_details={}

    def predict_all(self,history,horizon,seasonality=1):
        x=np.asarray(history,dtype=np.float32)
        if x.ndim!=1:raise ValueError('One-dimensional history required')
        for name,value in (('horizon',horizon),('seasonality',seasonality)):
            if isinstance(value,(bool,np.bool_)) or not isinstance(value,(int,np.integer)) or value<1:
                raise ValueError(name+' must be a positive integer')
        base=self.parent.predict_with_details(x[-3072:],horizon,seasonality)
        points={'v18_control':base.prediction.copy()};computed={};details={}
        for cap in CAPS:
            size=min(len(x),cap)
            if size not in computed:
                out=self.robust_bank.generate(x[-size:] if size else x[:0],horizon,seasonality)
                weights=self.parent.weights_numpy(out)
                point=np.einsum('hs,s->h',out.states,weights,optimize=False).astype(np.float32)
                computed[size]=(out,point)
            out,point=computed[size]
            points[f'robust{cap}']=point.copy()
            for percentage in (25,50):
                a=percentage/100.
                points[f'robust{cap}_blend{percentage}']=((1-a)*base.prediction.astype(float)+a*point.astype(float)).astype(np.float32)
            details[str(cap)]=dict(actual_context=size,periods=list(out.periods),state_names=list(out.state_names),
                discovery_cutoff=out.discovery_cutoff,full_context_coefficients=out.full_context_coefficients,
                peak_live_context_coefficients=out.peak_live_context_coefficients,
                cumulative_context_coefficients=out.cumulative_context_coefficients)
        if tuple(points)!=VARIANTS or any(p.shape!=(horizon,) or not np.isfinite(p).all() for p in points.values()):
            raise FloatingPointError('Invalid robust phase forecast')
        self.last_details=dict(robust_banks=details,distinct_bank_calls=1+len(computed),
            original3072_context=min(len(x),3072),original3072_full_context_coefficients=base.output.full_context_coefficients,
            original3072_peak_context_coefficients=base.output.peak_live_context_coefficients,
            original3072_cumulative_context_coefficients=base.output.cumulative_context_coefficients)
        return points

    def predict(self,history,horizon,seasonality=1,variant='robust3072'):
        if variant not in VARIANTS:raise ValueError('Unknown fixed robust phase variant')
        return self.predict_all(history,horizon,seasonality)[variant]


__all__=['RobustPhaseBankV25','RobustPhaseEvidenceV25','RobustPhaseContextGroupV25','CAPS','VARIANTS','DESIGN']
