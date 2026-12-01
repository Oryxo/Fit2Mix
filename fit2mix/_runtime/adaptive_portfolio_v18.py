"""Four fixed context-cycle AR variants; no frozen source file is modified."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np

from .cycle_phase_residual import PhaseResidualCycleStateBank
from .numpy_router_v2 import NumpyRouterV2
from .phase_evidence_bank import PhaseEvidenceCycleStateBank

MODES = ('ridge_0001','ridge_01','ridge_1','pole_repair')
RIDGES = {'ridge_0001':.001,'ridge_01':.1,'ridge_1':1.,'pole_repair':.01}
DESIGNS = {
    **{mode:dict(context_cycle_ridge=value,phase_residual_ar_ridge=.1,
                rule='Only context cycle-AR ridge changes; original root fallback retained')
       for mode,value in RIDGES.items() if mode!='pole_repair'},
    'pole_repair':dict(context_cycle_ridge=.01,phase_residual_ar_ridge=.1,
        trigger='Only original unstable_or_excessive_gain/nondecaying_transient fallback',
        accepted_original_weights='Returned bit-for-bit; even accepted radii above .995 are untouched',
        raw_gain_limit=30.,projection_radius=.995,real_polynomial_relative_tolerance=1e-8,
        division_remainder_relative_tolerance=1e-8,post_reconstruction_root_tolerance=1e-6,
        sum_one_rule='Synthetic division removes exactly one z-1; project all remaining roots, multiply z-1 back',
        free_rule='Radial projection of every root outside radius .995',
        failed_repair='Original lag1 prior; no repair for insufficient rows or singular original solve'),
}


def repair_poles(raw,constraint):
    """Return a validated repaired coefficient vector or None plus diagnostics.

    The caller, not this numerical helper, decides whether the original solver
    rejected a fit. Accepted original solutions must never call this function.
    """
    raw=np.asarray(raw,dtype=np.float64)
    info=dict(repair_accepted=False,repair_rejection=None,projected_root_count=0,
              preserved_unit_roots=0,division_remainder=0.,reconstructed_imaginary_max=0.)
    if raw.ndim!=1 or len(raw)<1 or not np.isfinite(raw).all() or np.abs(raw).sum()>30.:
        return None,{**info,'repair_rejection':'invalid_or_excessive_original_gain'}
    if constraint not in ('sum_one','free'):
        raise ValueError('Unknown AR constraint')
    polynomial=np.r_[1.,-raw]
    if constraint=='sum_one':
        quotient=np.empty(len(raw))
        quotient[0]=1.
        for i in range(1,len(raw)):
            quotient[i]=polynomial[i]+quotient[i-1]
        remainder=float(polynomial[-1]+quotient[-1])
        info['division_remainder']=remainder
        if abs(remainder)>1e-8*max(1.,float(np.abs(polynomial).sum())):
            return None,{**info,'repair_rejection':'unit_factor_remainder'}
        root_polynomial=quotient
        info['preserved_unit_roots']=1
    else:
        root_polynomial=polynomial
    try:
        roots=np.roots(root_polynomial)
        if not np.isfinite(roots).all():
            return None,{**info,'repair_rejection':'nonfinite_roots'}
        magnitude=np.abs(roots)
        project=magnitude>.995
        roots=roots.copy()
        roots[project]*=.995/magnitude[project]
        info['projected_root_count']=int(project.sum())
        restored=np.atleast_1d(np.poly(roots))
        if constraint=='sum_one':
            restored=np.convolve(restored,np.array([1.,-1.]))
        if not np.isfinite(restored).all():
            return None,{**info,'repair_rejection':'nonfinite_reconstruction'}
        imaginary=float(np.max(np.abs(np.imag(restored))))
        info['reconstructed_imaginary_max']=imaginary
        if imaginary>1e-8*max(1.,float(np.max(np.abs(np.real(restored))))):
            return None,{**info,'repair_rejection':'nonreal_reconstruction'}
        weights=-np.real(restored[1:]).astype(np.float64)
        if len(weights)!=len(raw) or not np.isfinite(weights).all() or np.abs(weights).sum()>30.:
            return None,{**info,'repair_rejection':'invalid_or_excessive_repaired_gain'}
        check=np.roots(np.r_[1.,-weights])
        if not np.isfinite(check).all():
            return None,{**info,'repair_rejection':'nonfinite_recomputed_roots'}
        info['repaired_spectral_radius']=float(np.max(np.abs(check)))
        if constraint=='sum_one':
            unit=int(np.argmin(np.abs(check-1.)))
            if abs(weights.sum()-1.)>1e-8 or abs(check[unit]-1.)>1e-6 or abs(check[unit])>1.+1e-8:
                return None,{**info,'repair_rejection':'unit_root_reconstruction_failed'}
            remaining=np.delete(check,unit)
        else:
            remaining=check
        radius=float(np.max(np.abs(remaining))) if len(remaining) else 0.
        info['repaired_nonunit_radius']=radius
        if radius>.995+1e-6:
            return None,{**info,'repair_rejection':'recomputed_root_bound_failed'}
        info.update(repair_accepted=True,repaired_gain=float(np.abs(weights).sum()))
        return weights,info
    except (np.linalg.LinAlgError,FloatingPointError,ValueError):
        return None,{**info,'repair_rejection':'numerical_reconstruction_failed'}


class AdaptivePortfolioBank(PhaseResidualCycleStateBank):
    def __init__(self,mode,**kwargs):
        if mode not in MODES:
            raise ValueError(f'Unknown fixed adaptive portfolio mode: {mode}')
        kwargs=dict(kwargs)
        kwargs['ridge']=RIDGES[mode]
        super().__init__(**kwargs)
        self.mode=mode

    def _raw_system(self,values,observed,period,order):
        work=self._prefix_work
        if work is not None:
            prior,matrix,target,_=work['prepared'][(period,order)]
            return prior,matrix,target
        # Direct _fit calls lack the normal per-prefix preparation cache.
        # Reconstruct exactly the original base gather/reduction, without labels
        # outside values. Runtime generate() uses the cached branch above.
        prior=np.r_[1.,np.zeros(order-1)]
        center=float(values[observed].mean()) if observed.any() else 0.
        spread=max(float(values[observed].std()) if observed.any() else 0.,1e-4)
        times=np.arange(order*period,len(values))
        available=observed[times].copy()
        if self.require_observed_lags:
            for lag in range(1,order+1):
                available &= observed[times-lag*period]
        times=times[available]
        if len(times)>2048:
            times=times[np.linspace(0,len(times)-1,2048).round().astype(int)]
        if len(times)<max(8,order+2):
            return prior,None,None
        x=np.stack([values[times-lag*period] for lag in range(1,order+1)],axis=1)
        x=(x-center)/spread
        y=(values[times]-center)/spread
        gram=np.einsum('ti,tj->ij',x,x,optimize=False)
        regularization=self.ridge*max(float(np.trace(gram))/order,1e-12)
        return prior,gram+regularization*np.eye(order),np.einsum('ti,t->i',x,y,optimize=False)+regularization*prior

    def _fit(self,values,observed,period,order,constraint):
        weights,center,diagnostic=super()._fit(values,observed,period,order,constraint)
        if self.mode!='pole_repair':
            return weights,center,diagnostic
        diagnostic={**diagnostic,'repair_attempted':False,'repair_accepted':False}
        original_fallback=diagnostic['fallback']
        if original_fallback not in ('unstable_or_excessive_gain','nondecaying_transient'):
            # Essential invariant: accepted original weights are not recomputed,
            # normalized, projected or otherwise numerically modified.
            return weights,center,diagnostic
        diagnostic.update(repair_attempted=True,original_fallback=original_fallback,
                          original_spectral_radius=diagnostic['spectral_radius'])
        prior,matrix,target=self._raw_system(values,observed,period,order)
        if matrix is None:
            return weights,center,{**diagnostic,'repair_rejection':'missing_original_system'}
        try:
            if constraint=='sum_one':
                kkt=np.empty((order+1,order+1))
                kkt[:order,:order]=matrix
                kkt[order,:order]=kkt[:order,order]=1.
                kkt[-1,-1]=0.
                raw=np.linalg.solve(kkt,np.r_[target,1.])[:-1]
            else:
                raw=np.linalg.solve(matrix,target)
        except np.linalg.LinAlgError:
            return prior,center,{**diagnostic,'repair_rejection':'repeat_solve_failed'}
        repaired,info=repair_poles(raw,constraint)
        diagnostic.update(info)
        if repaired is None:
            return prior,center,diagnostic
        diagnostic.update(fallback=None,spectral_radius=info['repaired_spectral_radius'])
        return repaired,center,diagnostic


class AdaptivePortfolioEvidence(PhaseEvidenceCycleStateBank):
    def __init__(self,mode,**config):
        super().__init__(**config)
        self.inner=AdaptivePortfolioBank(mode,**self.bank_config)


@dataclass(frozen=True)
class AdaptivePortfolioDetails:
    prediction: np.ndarray
    weights: np.ndarray
    output: object


class AdaptivePortfolioV18:
    """Same 801 frozen global parameters and <=3238 context coefficient slots."""
    def __init__(self,model_path: str|Path,mode: str):
        self.router=NumpyRouterV2.load(model_path)
        if self.router.model_kind!='PhaseEvidenceCycleRouter' or self.router.parameter_count!=801:
            raise ValueError('Requires the frozen 801-parameter v12 PhaseEvidence router')
        self.mode=mode
        self.bank=AdaptivePortfolioEvidence(mode,**self.router.bank_config)
        self.parameter_count=self.router.parameter_count

    def predict_with_details(self,history,horizon,seasonality=1,observed_mask=None):
        output=self.bank.generate(history,horizon,seasonality,observed_mask)
        weights=self.router._weights(output.features,output.weights)
        point=np.einsum('hs,s->h',output.states,weights,optimize=False).astype(np.float32)
        if point.shape!=(horizon,) or not np.isfinite(point).all():
            raise FloatingPointError('Expected H finite forecast values')
        return AdaptivePortfolioDetails(point,weights,output)

    def predict(self,history,horizon,seasonality=1):
        return self.predict_with_details(history,horizon,seasonality).prediction


__all__=['MODES','RIDGES','DESIGNS','repair_poles','AdaptivePortfolioBank','AdaptivePortfolioV18']
