"""Original readout objective, balancing and export, with portable imports.

Extracted from the research implementation; arithmetic is unchanged.
"""
from pathlib import Path
import hashlib
import json
import numpy as np
import torch
from ._runtime.pole_expert_portfolio_v18 import PoleExpertPortfolioV18
from ._runtime.expert_portfolio_v18_numpy import EXPERT_NAMES, SUMMARY_NAMES
from ._runtime.numpy_router_v2 import canonical_sha256

SOURCE_NAMES = ['BEIJING_SUBWAY_30MIN', 'm5', 'bdg-2_panther', 'ideal',
                'australian_electricity_demand', 'oikolab_weather', 'monash_m3_monthly',
                'monash_m3_quarterly', 'monash_m3_yearly', 'monash_m3_other', 'nn5_weekly']

def batch(records):
    b=len(records); h=max(len(r['target']) for r in records); s=max(len(r['prior']) for r in records)
    f=records[0]['features'].shape[1]
    features=np.zeros((b,s,f),np.float32); prior=np.zeros((b,s),np.float32)
    states=np.zeros((b,h,s),np.float32); target=np.zeros((b,h),np.float32)
    smask=np.zeros((b,s),bool); tmask=np.zeros((b,h),bool)
    for i,r in enumerate(records):
        ns=len(r['prior']); nh=len(r['target'])
        features[i,:ns]=r['features']; prior[i,:ns]=r['prior']; smask[i,:ns]=True
        states[i,:nh,:ns]=r['states']; target[i,:nh]=r['target']; tmask[i,:nh]=r['target_mask']
    return tuple(torch.from_numpy(x) for x in (features,prior,states,target,smask,tmask))

def balanced(values,records,expert=None):
    weights=torch.ones_like(values) if expert is None else torch.tensor([r['membership'][expert] for r in records],dtype=values.dtype)
    groups=[]
    for source in SOURCE_NAMES:
        indices=[i for i,r in enumerate(records) if r['source']==source]
        if not indices:raise ValueError('Missing source from balanced minibatch')
        groups.append((values[indices]*weights[indices]).sum()/weights[indices].sum())
    synthetic=[i for i,r in enumerate(records) if r['source'].startswith('synthetic_')]
    if not synthetic:raise ValueError('Missing synthetic pool')
    return .8*torch.stack(groups).mean()+.2*(values[synthetic]*weights[synthetic]).sum()/weights[synthetic].sum()

def indices(rng,pools):
    result=[]
    for source in SOURCE_NAMES:result.extend(rng.choice(pools[source],size=4,replace=True).tolist())
    result.extend(rng.choice(pools['synthetic'],size=11,replace=True).tolist())
    return np.asarray(result,dtype=np.int64)

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def make_torch_portfolio(parent_checkpoint):
    import torch
    from ._runtime.expert_portfolio_v18 import ExpertPortfolioV18
    checkpoint = torch.load(parent_checkpoint, map_location='cpu', weights_only=True)
    if checkpoint['model_kind'] != 'ExpertPortfolioV18':
        raise ValueError('Trusted parent portfolio checkpoint required')
    model = ExpertPortfolioV18(checkpoint['model_config']['expert_config'])
    model.load_state_dict(checkpoint['model_state'], strict=True)
    model.requires_grad_(True)
    if model.parameter_count != 2430:
        raise ValueError('Changed global capacity')
    return model

def statistics(model, records):
    import torch
    features, prior, states, target, state_mask, target_mask = batch(records)
    summaries = torch.from_numpy(np.stack([r['route_summary'] for r in records]))
    weights = model(features, prior, state_mask, summaries)
    point = (states * weights[:, None]).sum(-1)
    error = torch.where(target_mask, point - target, 0.)
    truth_mae = error.abs().sum(-1) / target_mask.sum(-1).clamp_min(1)
    return truth_mae, point, target, target_mask

def objective(model, records, teacher_weight):
    import torch
    if teacher_weight not in (0., .7):
        raise ValueError('Only the two predeclared arms are permitted')
    truth_mae, point, _, _ = statistics(model, records)
    reference = torch.tensor([r['reference_error'] for r in records])
    truth_logs = (truth_mae + .05).log() - (reference + .05).log()
    if not teacher_weight:
        return balanced(truth_logs, records)
    teacher = torch.zeros_like(point)
    teacher_mask = torch.zeros_like(point, dtype=torch.bool)
    for i, record in enumerate(records):
        h = len(record['target'])
        values = np.asarray(record['teacher'])
        if values.shape != (h,) or not np.isfinite(values).all():
            raise ValueError('Teacher must be a complete finite H-vector')
        teacher[i, :h] = torch.from_numpy(values)
        teacher_mask[i, :h] = True
    teacher_mae = torch.where(teacher_mask, point - teacher, 0.).abs().sum(-1) / teacher_mask.sum(-1)
    teacher_logs = (teacher_mae + .05).log() - (reference + .05).log()
    return balanced(.3 * truth_logs + .7 * teacher_logs, records)

def export_portfolio(model, destination, provenance):
    """Export all 2430 weights using existing hash-checked NumPy readers."""
    import torch
    from ._runtime.export_router_v2 import export_router_v2
    from ._runtime import expert_portfolio_v18_numpy
    destination = Path(destination)
    destination.mkdir(exist_ok=False)
    for name, expert in zip(EXPERT_NAMES, model.experts):
        folder = destination / ('expert_' + name)
        folder.mkdir()
        checkpoint = {'model_kind': 'PhaseEvidenceCycleRouter',
                      'model_config': model.expert_config,
                      'model_state': expert.state_dict(), 'training_metadata': provenance}
        torch.save(checkpoint, folder / 'best.pt')
        export_router_v2(folder / 'best.pt', folder / 'model.json')
    payload = {'format': 'tinycycle_expert_portfolio_v18', 'parameters': 2430,
               'feature_names': list(SUMMARY_NAMES),
               'experts': {name: {'file': 'expert_' + name + '/model.json',
                                  'sha256': sha(destination / ('expert_' + name) / 'model.json')}
                           for name in EXPERT_NAMES},
               'router_weight': model.route.weight.detach().numpy().tolist(),
               'router_bias': model.route.bias.detach().numpy().tolist(),
               'numpy_module_sha256': sha(expert_portfolio_v18_numpy.__file__),
               'inference_bank': 'AdaptivePortfolioEvidence(mode=pole_repair)',
               'provenance': provenance}
    payload['payload_sha256'] = canonical_sha256(payload)
    output = destination / 'portfolio.json'
    output.write_text(json.dumps(payload, indent=2, allow_nan=False) + '\n')
    PoleExpertPortfolioV18(output)
    return output
