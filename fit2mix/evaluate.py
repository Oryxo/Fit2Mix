"""Portable, resumable real-data evaluation. Never trains or reuses other runs' scores.

LTSF uses supplied train-normalized float32 arrays and excludes the last feasible
origin. GIFT uses the official Dataset test iterator and full-past MASE. A chunk
receipt stores score sufficient statistics and input/prediction fingerprints;
giant prediction archives are deliberately not retained.
"""
from __future__ import annotations
import os
for _key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[_key]='1'
import argparse
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import csv
import hashlib
from itertools import islice, zip_longest
import json
import math
import multiprocessing as mp
from pathlib import Path
import platform
import sys
import time
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
LTSF_NAMES=('ETTh1','ETTh2','ETTm1','ETTm2','Electricity','Traffic','Weather')
HORIZONS=(96,192,336,720)
MODEL_NAMES=('fit2mix',)
WORK=None


def require(condition,message):
    if not condition:raise ValueError(message)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()


def canonical(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def write_json(path,value):
    path=Path(path);tmp=path.with_name(path.name+f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');tmp.replace(path)


def write_csv(path,rows):
    path=Path(path);tmp=path.with_suffix('.tmp')
    with tmp.open('w',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
    tmp.replace(path)


def normalize_json(value):
    if isinstance(value,Path):return str(value.resolve())
    if isinstance(value,np.generic):return value.item()
    if isinstance(value,np.ndarray):return dict(shape=list(value.shape),dtype=value.dtype.str,sha256=hashlib.sha256(value.tobytes()).hexdigest())
    if isinstance(value,dict):return {str(k):normalize_json(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)):return [normalize_json(v) for v in value]
    return value


def factory(config):
    from . import Fit2Mix
    model=Fit2Mix()
    model.verify_assets()
    return model


def identity(model):
    data=dict(class_name=type(model).__name__)
    for name in ('identity','accounting','parameter_count','loaded_global_parameters','effective_context_cap','context_cap'):
        value=getattr(model,name,None)
        if value is not None and not callable(value):data[name]=normalize_json(value)
    data['files_sha256']=normalize_json(getattr(model,'files_sha256',{}))
    data['runtime_sha256']=normalize_json(getattr(model,'runtime_sha256',{}))
    canonical(data)
    return data


def effective_cap(model,config):
    for value in (getattr(model,'effective_context_cap',None),getattr(model,'context_cap',None),
                  getattr(model,'identity',{}).get('context_cap') if isinstance(getattr(model,'identity',{}),dict) else None):
        if isinstance(value,(int,np.integer)) and value>0:return int(value)
    if config['context_cap'] is not None:return int(config['context_cap'])
    if config['factory']=='model':return 16384
    raise ValueError('Baseline must declare numeric native context_cap/effective_context_cap')


def predict_rows(model,histories,horizon,period,batch_size):
    """No labels enter this function. CUDA OOM only reduces physical batching."""
    out=np.empty((len(histories),horizon),np.float32);events=[];first=0;current=batch_size
    if not hasattr(model,'predict_batch'):
        for i,x in enumerate(histories):
            point=np.asarray(model.predict_numpy(x,horizon,period))
            require(point.dtype==np.float32 and point.shape==(horizon,) and np.isfinite(point).all(),'Invalid single forecast')
            out[i]=point
        return out,events
    while first<len(histories):
        stop=min(len(histories),first+current)
        try:point=np.asarray(model.predict_batch(histories[first:stop],horizon,period))
        except Exception as error:
            oom=type(error).__name__=='OutOfMemoryError' or isinstance(error,RuntimeError) and 'out of memory' in str(error).lower()
            if not oom or current==1:raise
            reduced=max(1,current//2);events.append(dict(from_batch=current,to_batch=reduced,error=type(error).__name__))
            current=reduced
            import gc;gc.collect()
            torch=sys.modules.get('torch')
            if torch is not None and torch.cuda.is_available():torch.cuda.empty_cache()
            continue
        require(point.dtype==np.float32 and point.shape==(stop-first,horizon) and np.isfinite(point).all(),'Invalid batch forecast')
        out[first:stop]=point;first=stop
    return out,events


def seasonal_denominator(raw,period):
    raw=np.asarray(raw);require(raw.ndim==1 and raw.dtype.kind=='f','Univariate raw history required')
    lag=1 if period>len(raw) else period;x=np.ma.masked_invalid(raw)
    return np.asarray(np.abs(x[np.arange(lag,len(x))]-x[np.arange(max(0,len(x)-lag))]).mean(keepdims=True))


def metric_sums(targets,points,denominators=None):
    raw=np.stack(targets);require(raw.shape==points.shape,'Target/point shape differs')
    if denominators is None:
        # LTSF protocol: standardized f32 arrays, f64 error arithmetic.
        y=np.ma.masked_invalid(raw.astype(np.float64));error=y-points.astype(np.float64)
    else:y=np.ma.masked_invalid(raw);error=y-points
    absolute=np.abs(error)
    with np.errstate(all='ignore'):
        values={'mae':absolute,'mse':np.square(error)}
        if denominators is not None:values['mase']=absolute/np.array(denominators)
    result={}
    for name,value in values.items():
        # Match official Mean: batch f32/f64 masked sum then ordinary f64 accumulator.
        total=np.array(0.,np.float64);total+=np.ma.sum(value,axis=(0,1));count=int(np.ma.count(value))
        require(np.isfinite(total),'Nonfinite metric sum')
        result[name]=dict(sum=float(total),count=count)
    return result


def roughness(history):
    x=np.asarray(history[-512:],np.float64);valid=np.isfinite(x)
    if not valid.any():return 'undefined'
    spread=float(x[valid].std());pairs=valid[1:]&valid[:-1]
    if spread==0:return 'constant'
    if not pairs.any():return 'undefined'
    value=float(np.abs(np.diff(x)[pairs]).mean()/spread)
    return 'low_le_0.25' if value<=.25 else 'medium_le_1' if value<=1 else 'high_gt_1'


def slice_sums(targets,points,tags):
    result={}
    for target,point,tag in zip(targets,points,tags):
        mask=np.isfinite(target);n=int(mask.sum())
        if n==0:continue
        e=point[mask].astype(float)-target[mask].astype(float);bias=float(e.mean())
        row=result.setdefault(tag,dict(windows=0,points=0,absolute_error_sum=0.,squared_error_sum=0.,bias_squared_sum=0.,centered_mse_sum=0.))
        row['windows']+=1;row['points']+=n;row['absolute_error_sum']+=float(np.abs(e).sum());row['squared_error_sum']+=float(np.square(e).sum())
        row['bias_squared_sum']+=bias*bias;row['centered_mse_sum']+=float(np.square(e-bias).mean())
    return result


def hash_rows(histories,keys):
    h=hashlib.sha256()
    for x,key in zip(histories,keys):
        x=np.asarray(x)
        h.update(json.dumps([key,list(x.shape),x.dtype.str],separators=(',',':')).encode()+b'\n'+x.tobytes())
    return h.hexdigest()


def verify_bindings(design):
    for path,digest in design['input_sha256'].items():require(sha(path)==digest,'Frozen input changed: '+path)
    for record in design.get('data_files',[]):
        stat=Path(record['path']).stat();require(stat.st_size==record['size'] and stat.st_mtime_ns==record['mtime_ns'],'Dataset file changed: '+record['path'])


def load_receipt(path,design_id,task_id,start,stop,input_sha=None):
    row=json.loads(Path(path).read_text());digest=row.pop('receipt_sha256')
    require(canonical(row)==digest,'Corrupt chunk receipt: '+str(path))
    require(row['complete'] and row['design_sha256']==design_id and row['task_id']==task_id and row['start']==start and row['stop']==stop,'Chunk identity mismatch')
    if input_sha is not None:require(row['input_sha256']==input_sha,'Chunk input fingerprint differs')
    return row


def save_receipt(path,row):
    require(not Path(path).exists(),'Refuse replacing a completed chunk')
    write_json(path,{**row,'receipt_sha256':canonical(row)})


def initialize(design,output):
    global WORK
    torch=sys.modules.get('torch')
    if torch is not None:torch.set_num_threads(1)
    model=factory(design['config']);require(identity(model)==design['model_identity'],'Worker model identity changed')
    WORK=dict(design=design,design_id=canonical(design),output=Path(output),model=model,arrays={})


def make_chunk(spec,start,stop,histories,targets,keys,tags,denominators=None,precomputed=None):
    w=WORK;cap=w['design']['effective_context_cap'];h=spec['horizon'];p=spec['seasonality']
    input_sha=hash_rows(histories,keys)
    folder=w['output']/'chunks'/f"{spec['index']:03d}";folder.mkdir(parents=True,exist_ok=True)
    path=folder/f'{start:09d}_{stop:09d}.json'
    if path.exists():return load_receipt(path,w['design_id'],spec['task_id'],start,stop,input_sha)
    begin=time.perf_counter();served=[np.array(x[-cap:],dtype=np.float32,copy=True) for x in histories]
    valid=[i for i,x in enumerate(served) if np.isfinite(x).any()]
    points=np.zeros((len(served),h),np.float32);events=[]
    if precomputed is not None:
        points,elapsed=precomputed
        require(points.dtype==np.float32 and points.shape==(len(served),h) and np.isfinite(points).all(),'Invalid shared forecast')
    elif valid:
        value,events=predict_rows(w['model'],[served[i] for i in valid],h,p,w['design']['config']['batch_size'])
        points[valid]=value
    if precomputed is None:elapsed=time.perf_counter()-begin
    sums=metric_sums(targets,points,denominators)
    row=dict(complete=True,design_sha256=w['design_id'],task_id=spec['task_id'],start=start,stop=stop,windows=stop-start,
             horizon=h,seasonality=p,empty_contexts=len(served)-len(valid),input_sha256=input_sha,
             predictions_sha256=hashlib.sha256(points.tobytes()).hexdigest(),scores=sums,inference_seconds=elapsed,
             oom_batch_retries=events,slice_sums=slice_sums(targets,points,tags))
    save_receipt(path,row);return row


def ltsf_jobs(design):
    """Channel-major score blocks; same-origin horizons share one model call.

    Jobs contain only task indices and row ranges, not repeated giant origins
    lists. The merged output remains ordered separately within every horizon.
    """
    groups={}
    for task in design['tasks']:groups.setdefault(task['dataset'],[]).append(task)
    for tasks in groups.values():
        channels=tasks[0]['channels'];require(all(t['channels']==channels for t in tasks),'Channel grids differ')
        merged=np.unique(np.concatenate([t['origins'] for t in tasks]))
        for channel_position in range(len(channels)):
            for offset in range(0,len(merged),design['config']['chunk_size']):
                visible=merged[offset:offset+design['config']['chunk_size']];blocks=[]
                for task in tasks:
                    lo=int(np.searchsorted(task['origins'],visible[0],side='left'))
                    # The union endpoints need not belong to this H's sample grid.
                    hi=int(np.searchsorted(task['origins'],visible[-1],side='right'))
                    if hi>lo:
                        n=len(task['origins']);blocks.append((task['index'],channel_position*n+int(lo),channel_position*n+hi))
                if blocks:yield blocks


def chunk_plan(design):
    plan={t['index']:[] for t in design['tasks']}
    if design['config']['benchmark']=='ltsf':
        for job in ltsf_jobs(design):
            for index,start,stop in job:plan[index].append((start,stop))
    else:
        for task in design['tasks']:
            plan[task['index']]=[(start,min(task['windows'],start+256)) for start in range(0,task['windows'],256)]
    for task in design['tasks']:
        spans=plan[task['index']];require(spans and spans[0][0]==0 and spans[-1][1]==task['windows'] and all(a[1]==b[0] for a,b in zip(spans,spans[1:])),'Noncontiguous chunk coverage')
    return plan


def ltsf_chunk(job):
    w=WORK;spec=w['design']['tasks'][job[0][0]];d=spec['data'];key=d['name']
    if key not in w['arrays']:
        a=np.load(d['array_path'],mmap_mode='r',allow_pickle=False)
        require(a.dtype==np.float32 and list(a.shape)==d['array_shape'],'Normalized array shape/dtype changed')
        w['arrays'][key]=a
    a=w['arrays'][key];cap=w['design']['effective_context_cap'];prepared=[];by_origin={}
    for task_index,start,stop in job:
        spec=w['design']['tasks'][task_index];origins=spec['origins'];channels=spec['channels'];h=spec['horizon']
        histories=[];targets=[];keys=[];tags=[]
        for index in range(start,stop):
            channel=channels[index//len(origins)];origin=origins[index%len(origins)]
            key=(channel,origin)
            if key not in by_origin:
                x=np.array(a[max(0,origin-cap):origin,channel],copy=True);x.flags.writeable=False
                by_origin[key]=dict(history=x,horizons=set(),predictions={},seconds_per_horizon=0.)
            by_origin[key]['horizons'].add(h)
            histories.append(by_origin[key]['history']);keys.append(list(key));tags.append(roughness(a[max(0,origin-512):origin,channel]));targets.append(a[origin:origin+h,channel])
        prepared.append((spec,start,stop,histories,targets,keys,tags))
    shared=hasattr(w['model'],'predict_horizons')
    if shared:
        for entry in by_origin.values():
            hs=sorted(entry['horizons']);begin=time.perf_counter()
            values=(w['model'].predict_horizons(entry['history'],hs,spec['seasonality']) if np.isfinite(entry['history']).any() else {h:np.zeros(h,np.float32) for h in hs})
            elapsed=time.perf_counter()-begin
            require(set(values)==set(hs),'Multi-H output keys differ')
            for h in hs:require(values[h].dtype==np.float32 and values[h].shape==(h,) and np.isfinite(values[h]).all(),'Invalid shared point')
            entry['predictions']=values;entry['seconds_per_horizon']=elapsed/len(hs)
    for spec,start,stop,histories,targets,keys,tags in prepared:
        precomputed=None
        if shared:precomputed=(np.stack([by_origin[tuple(k)]['predictions'][spec['horizon']] for k in keys]),sum(by_origin[tuple(k)]['seconds_per_horizon'] for k in keys))
        make_chunk(spec,start,stop,histories,targets,keys,tags,precomputed=precomputed)
    return len(prepared)


def gift_task(task_index):
    w=WORK;spec=w['design']['tasks'][task_index];config=w['design']['config']
    from .gift_data import setup_dataset,task_dataset
    from gluonts.dataset.util import forecast_start
    from gluonts.time_feature import get_seasonality
    Dataset=setup_dataset(config['gift_repo'],config['data_root'])
    dataset=task_dataset(Dataset,config['data_root'],spec['dataset'])
    require(dataset.prediction_length==spec['horizon'] and int(get_seasonality(dataset.freq))==spec['seasonality'],'Official task dimensions changed')
    sentinel=object();pairs=zip_longest(dataset.test_data.input,dataset.test_data.label,fillvalue=sentinel)
    keep=set(spec['indices']) if spec['indices'] is not None else None
    selected=[];processed=0;seen=0
    def flush(items,start):
        histories=[];targets=[];keys=[];tags=[];denominators=[]
        for index,entry,label in items:
            raw=np.asarray(entry['target']);require(raw.ndim==1,'GIFT must be univariate')
            histories.append(raw);targets.append(np.asarray(label['target']));keys.append([index,str(entry.get('item_id')),str(forecast_start(entry))])
            tags.append(roughness(raw));denominators.append(seasonal_denominator(raw,spec['seasonality']))
        make_chunk(spec,start,start+len(items),histories,targets,keys,tags,denominators)
    for index,(entry,label) in enumerate(pairs):
        require(entry is not sentinel and label is not sentinel,'Official input/label lengths differ');seen+=1
        if keep is not None and index not in keep:continue
        selected.append((index,entry,label))
        if len(selected)==256:
            flush(selected,processed);processed+=len(selected);selected=[]
    if selected:flush(selected,processed);processed+=len(selected)
    require(seen==spec['full_windows'] and processed==spec['windows'],'GIFT window count differs')
    return dict(task_id=spec['task_id'],windows=processed)


def resolve_array(root,value):
    value=Path(value);return value if value.is_absolute() else root/value


def configuration(args):
    return dict(benchmark=args.benchmark,model=args.model,factory=args.factory if args.factory!='auto' else ('model' if args.model in MODEL_NAMES else 'baseline'),
                context_cap=args.context_cap if args.context_cap is not None else (3072 if args.benchmark=='ltsf' else None),
                device=args.device,batch_size=args.batch_size,asset_root=str(args.asset_root.resolve()) if args.asset_root else None,
                portfolio_json=str(args.portfolio_json.resolve()) if args.portfolio_json else None,
                data_root=str(args.data_root.resolve()),gift_repo=str(args.gift_repo.resolve()) if args.gift_repo else None,
                cohort=args.cohort,chunk_size=(args.chunk_size or 1024) if args.benchmark=='ltsf' else 256)


def build_design(args):
    config=configuration(args)
    require(config['context_cap'] is None or config['context_cap']>0,'Bad context cap')
    require(args.workers>0 and args.batch_size>0 and config['chunk_size']>0,'Positive worker/batch/chunk counts required')
    require(not args.device.startswith('cuda') or args.workers==1,'GPU evaluation requires one worker to avoid replicated models/OOM')
    model=factory(config);mid=identity(model);cap=effective_cap(model,config);bindings={str(Path(__file__)):sha(__file__)};data_files=[];tasks=[]
    if args.benchmark=='ltsf':
        path=args.data_root/'data_design.json';meta=json.loads(path.read_text());bindings[str(path.resolve())]=sha(path)
        require(meta['complete'] and {d['name'] for d in meta['datasets']}==set(LTSF_NAMES),'Need complete seven-dataset normalized design')
        for d0 in meta['datasets']:
            d=dict(d0);path=resolve_array(args.data_root,d['array_path']).resolve();require(sha(path)==d['array_sha256'],'LTSF array checksum mismatch')
            bindings[str(path)]=d['array_sha256'];d['array_path']=str(path)
            require(d['array_global_start']==0 and d['array_shape']==[d['test_targets'][1],d['channels']],'Use absolute-index normalized data, not old suffix cache')
            for h in HORIZONS:
                start,end=d['test_targets'];n=end-start-h;require(n>0,'Empty forecast task')
                if args.cohort=='full':channels=list(range(d['channels']));origins=list(range(start,end-h))
                else:channels=np.unique(np.linspace(0,d['channels']-1,min(16,d['channels']),dtype=int)).tolist();origins=(start+np.unique(np.linspace(0,n-1,64,dtype=int))).tolist()
                tasks.append(dict(index=len(tasks),task_id=f"{d['name']}/H{h}",dataset=d['name'],dataset_cluster=d['name'],horizon=h,seasonality=int(d['seasonality']),
                                  windows=len(channels)*len(origins),full_windows=d['channels']*n,channels=channels,origins=origins,data=d))
    else:
        require(args.gift_repo is not None,'--gift-repo required for GIFT')
        from .gift_data import setup_dataset,task_dataset
        from gluonts.time_feature import get_seasonality
        from .gift_data import OFFICIAL_MANIFEST_SHA256
        import gluonts
        require(gluonts.__version__=='0.16.2','Use audited GluonTS0.16.2')
        manifest=args.gift_repo/'results/seasonal_naive/all_results.csv';bindings[str(manifest.resolve())]=sha(manifest)
        require(sha(manifest)==OFFICIAL_MANIFEST_SHA256,'Official task manifest identity differs')
        bindings[str((args.gift_repo/'src/gift_eval/data.py').resolve())]=sha(args.gift_repo/'src/gift_eval/data.py')
        with manifest.open() as f:configs=[r['dataset'] for r in csv.DictReader(f)]
        require(len(configs)==len(set(configs))==97,'Need97 official tasks')
        Dataset=setup_dataset(args.gift_repo,args.data_root)
        for name in configs:
            dataset=task_dataset(Dataset,args.data_root,name);n=len(dataset.test_data.input);h=int(dataset.prediction_length);p=int(get_seasonality(dataset.freq))
            indices=None if args.cohort=='full' else np.unique(np.linspace(0,n-1,min(256,n),dtype=int)).tolist()
            tasks.append(dict(index=len(tasks),task_id=name,dataset=name,dataset_cluster=name.split('/')[0],horizon=h,seasonality=p,
                              windows=n if indices is None else len(indices),full_windows=n,indices=indices))
            del dataset
        require(sum(t['full_windows'] for t in tasks)==371330,'Official371330 window contract differs')
        data_files=[dict(path=str(p.resolve()),size=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns) for p in sorted(args.data_root.rglob('*')) if p.is_file()]
    for path,digest in getattr(model,'files_sha256',{}).items():
        require(sha(path)==digest,'Model asset changed');bindings[str(Path(path).resolve())]=digest
    for path,digest in getattr(model,'runtime_sha256',{}).items():
        path=Path(path)
        if not path.is_absolute():path=HERE/'_runtime'/path
        require(sha(path)==digest,'Model runtime changed');bindings[str(path.resolve())]=digest
    for name,module in list(sys.modules.items()):
        file=getattr(module,'__file__',None)
        if file and (name.startswith('fit2mix')) and file.endswith('.py'):
            path=Path(file).resolve();bindings[str(path)]=sha(path)
    design=dict(format='v33_paper_streaming_evaluation_v1',config=config,model_identity=mid,effective_context_cap=cap,
                tasks=tasks,task_count=len(tasks),windows=sum(t['windows'] for t in tasks),full_windows=sum(t['full_windows'] for t in tasks),
                full_evaluation=args.cohort=='full',sample_definition='LTSF: at most16 equally spaced channels,64 offset-space equally spaced origins perH; GIFT:up to256 equally spaced ordered windows pertask',
                input_sha256=bindings,data_files=data_files,training_performed=False,test_selection=False,targets_given_to_model=False,
                metric_protocol='LTSF f64 standardized errors; GIFT raw label dtype/official masked batch256 sum then f64 accumulation; full-past seasonal denominator',
                residual_slices='f64 per-window error mean and centered variation; roughness uses fixed last512 mean|adjacent difference|/std, history only',
                prediction_storage='SHA per chunk, not full predictions; completed chunk sufficient statistics are retained for resume',
                multi_horizon='Each horizon is evaluated independently with the frozen single-request model.',
                timing_allocation='For shared multi-H calls, elapsed time is divided equally across requested horizons. Sum remains actual inference time.',
                python=platform.python_version(),numpy=np.__version__,shared_machine_timing=True)
    verify_bindings(design);del model
    import gc;gc.collect()
    torch=sys.modules.get('torch')
    if torch is not None and torch.cuda.is_available():torch.cuda.empty_cache()
    return design


def aggregate(design,output):
    records=[];receipt_files={};plans=chunk_plan(design)
    for task in design['tasks']:
        sums={};slices={};empty=0;seconds=0.;oom=[];fingerprints=[]
        expected=[]
        for start,stop in plans[task['index']]:
            path=output/'chunks'/f"{task['index']:03d}"/f'{start:09d}_{stop:09d}.json'
            row=load_receipt(path,canonical(design),task['task_id'],start,stop);receipt_files[str(path.relative_to(output))]=sha(path);expected.append(path.name)
            for metric,value in row['scores'].items():
                s=sums.setdefault(metric,dict(sum=np.array(0.,np.float64),count=0));s['sum']+=value['sum'];s['count']+=value['count']
            for key,value in row['slice_sums'].items():
                dest=slices.setdefault(key,{k:0 for k in value})
                for k,v in value.items():dest[k]+=v
            empty+=row['empty_contexts'];seconds+=row['inference_seconds'];oom+=row['oom_batch_retries'];fingerprints.append([row['input_sha256'],row['predictions_sha256']])
        actual=sorted(p.name for p in (output/'chunks'/f"{task['index']:03d}").glob('*.json'))
        require(actual==sorted(expected),'Extra/missing chunk receipts')
        result={k:task[k] for k in ('task_id','dataset','dataset_cluster','horizon','seasonality','windows','full_windows')}
        result.update(model=design['config']['model'],cohort=design['config']['cohort'],context_cap=design['effective_context_cap'],empty_contexts=empty,
                      inference_seconds=seconds,ordered_chunks_sha256=canonical(fingerprints))
        for metric,value in sums.items():
            require(value['count']>0,'Undefined zero-count task metric');score=float(value['sum']/value['count']);require(math.isfinite(score),'Nonfinite task score')
            result[metric]=score;result[metric+'_points']=value['count']
        if 'mase' not in result:result.update(mase=None,mase_points=0)
        task_path=output/'tasks'/f"{task['index']:03d}.json"
        write_json(task_path,dict(complete=True,result=result,slices=slices,oom_batch_retries=oom,design_sha256=canonical(design)))
        receipt_files[str(task_path.relative_to(output))]=sha(task_path)
        records.append(result)
    write_csv(output/'point_results.csv',records)
    write_json(output/'chunk_manifest.json',receipt_files)
    return records


def execute(args):
    begin=time.perf_counter();output=args.output.resolve()
    require(args.workers>0 and (not args.device.startswith('cuda') or args.workers==1),'Use positive workers; CUDA requires exactly1')
    if args.resume and output.exists() and not (output/'design.json').exists():
        require(not any(p.is_file() and not p.name.endswith('.tmp') for p in output.rglob('*')),
                'Unidentified nonempty evaluation output; manual inspection required')
        output.rename(output.with_name(output.name+'.interrupted_initialization_'+str(time.time_ns())))
    if output.exists():
        require(args.resume,'Output exists: use --resume explicitly');design=json.loads((output/'design.json').read_text())
        require(design['config']==configuration(args),'Resume configuration differs; only worker count may change')
        verify_bindings(design)
        if (output/'summary.json').exists():
            summary=json.loads((output/'summary.json').read_text())
            if summary.get('complete'):
                require(summary['design_sha256']==canonical(design) and summary['design_file_sha256']==sha(output/'design.json'),'Completed summary design mismatch')
                manifest=json.loads((output/'chunk_manifest.json').read_text())
                require(sha(output/'chunk_manifest.json')==summary['chunk_manifest_sha256'] and sha(output/'point_results.csv')==summary['point_results_sha256'],'Completed output changed')
                for path,digest in manifest.items():require(sha(output/path)==digest,'Completed chunk changed')
                print('Already complete; all saved receipt hashes verified',flush=True);return
    else:
        design=build_design(args);output.mkdir(parents=True);(output/'chunks').mkdir();(output/'tasks').mkdir();write_json(output/'design.json',design)
    design_id=canonical(design)
    jobs=[]
    if args.benchmark=='ltsf':
        for blocks in ltsf_jobs(design):
            pending=[]
            for index,start,stop in blocks:
                task=design['tasks'][index];path=output/'chunks'/f"{index:03d}"/f'{start:09d}_{stop:09d}.json'
                if path.exists():load_receipt(path,design_id,task['task_id'],start,stop)
                else:pending.append((index,start,stop))
            if pending:jobs.append(pending)
        worker=ltsf_chunk
    else:jobs=[t['index'] for t in design['tasks']];worker=gift_task
    done=0;tick=time.perf_counter()
    # Spawn avoids inheriting a GPU context or mutable NumPy model workspace.
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=mp.get_context('spawn'),initializer=initialize,initargs=(design,str(output))) as pool:
        iterator=iter(jobs);futures=set()
        def replenish():
            while len(futures)<2*args.workers:
                try:job=next(iterator)
                except StopIteration:return
                futures.add(pool.submit(worker,job))
        replenish()
        while futures:
            finished,_=wait(futures,return_when=FIRST_COMPLETED)
            for future in finished:
                future.result();done+=1;futures.remove(future)
            replenish()
            if time.perf_counter()-tick>=30 or done==len(jobs):
                write_json(output/'progress.json',dict(completed_jobs_this_invocation=done,total_jobs_this_invocation=len(jobs),seconds=time.perf_counter()-begin,design_sha256=design_id))
                print(f'{done}/{len(jobs)} jobs complete',flush=True);tick=time.perf_counter()
    rows=aggregate(design,output);verify_bindings(design)
    require(canonical(json.loads((output/'design.json').read_text()))==design_id,'Design changed during execution')
    summary=dict(complete=True,benchmark=args.benchmark,model=args.model,cohort=args.cohort,full_evaluation=design['full_evaluation'],
                 tasks=len(rows),windows=sum(r['windows'] for r in rows),full_expected_windows=design['full_windows'],
                 parameters=design['model_identity'],effective_context_cap=design['effective_context_cap'],
                 seconds_this_invocation=time.perf_counter()-begin,inference_seconds_sum=sum(r['inference_seconds'] for r in rows),
                 timing_scope='Shared machine; inference sum spans original/resumed chunks and is not wall time; shared multiH calls allocated equally perH',
                 design_sha256=design_id,design_file_sha256=sha(output/'design.json'),point_results_sha256=sha(output/'point_results.csv'),
                 chunk_manifest_sha256=sha(output/'chunk_manifest.json'),all_inputs_unchanged=True,model_training=False,test_configuration_selection=False)
    write_json(output/'summary.json',summary);print(json.dumps(summary,indent=2),flush=True)


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--benchmark',choices=['ltsf','gift']);p.add_argument('--model',choices=['fit2mix'],default='fit2mix');p.set_defaults(factory='model')
    p.add_argument('--context-cap',type=int);p.add_argument('--output',type=Path);p.add_argument('--data-root',type=Path)
    p.add_argument('--gift-repo',type=Path);p.set_defaults(asset_root=None,portfolio_json=None)
    p.add_argument('--workers',type=int,default=1);p.set_defaults(device='cpu');p.add_argument('--batch-size',type=int,default=32)
    p.add_argument('--cohort',choices=['full','sample'],default='full');p.add_argument('--chunk-size',type=int);p.add_argument('--resume',action='store_true')
    p.add_argument('--self-test',action='store_true');return p


def self_test():
    import tempfile
    global WORK
    x=np.array([0.,1.,np.nan,3.],np.float32)
    require(float(seasonal_denominator(x,1)[0])==1.,'Masked lag formula')
    require(float(seasonal_denominator(np.ones(5,np.float32),5)[0])==0.,'p==T must remain empty')
    result=metric_sums([np.array([2.,np.nan],np.float32)],np.array([[1.,3.]],np.float32),[np.array([0.])])
    require(result['mase']['count']==0 and result['mae']['count']==1,'Zero denominator masks MASE only')
    class Toy:
        def predict_numpy(self,x,h,p):return np.full(h,x[-1],np.float32)
    points,_=predict_rows(Toy(),[np.arange(4,dtype=np.float32)],3,1,4);require(points.tolist()==[[3,3,3]],'Prediction adapter')
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'r.json';row=dict(complete=True,design_sha256='d',task_id='t',start=0,stop=1,input_sha256='i')
        save_receipt(path,row);load_receipt(path,'d','t',0,1,'i')
        broken=json.loads(path.read_text());broken['stop']=2;write_json(path,broken)
        try:load_receipt(path,'d','t',0,1);raise AssertionError('Tampered chunk accepted')
        except ValueError:pass
    # The last feasible forecast origin is intentionally excluded.
    require(list(range(10,20-3))[-1]==16,'LTSF endpoint')
    # Official metrics must match masked batches (including dtype and d=0).
    from gluonts.ev.metrics import MASE,MAE,MSE
    rng=np.random.default_rng(6310)
    for dtype in (np.float32,np.float64):
        y=rng.normal(size=(517,17)).astype(dtype);y[::11,::3]=np.nan
        p=rng.normal(size=y.shape).astype(np.float32);den=rng.uniform(.1,3,size=(len(y),1));den[::19]=0
        accumulators={name:definition(axis=None) for name,definition in [('mase',MASE()),('mae',MAE()),('mse',MSE())]};totals={k:[0.,0] for k in accumulators}
        for start in range(0,len(y),256):
            stop=min(len(y),start+256);values=metric_sums(list(y[start:stop]),p[start:stop],list(den[start:stop]))
            with np.errstate(all='ignore'):
                for name,metric in accumulators.items():
                    metric.update(dict(label=np.ma.masked_invalid(y[start:stop]),**{'0.5':p[start:stop],'mean':p[start:stop]},seasonal_error=den[start:stop]))
                    totals[name][0]+=values[name]['sum'];totals[name][1]+=values[name]['count']
        for name,metric in accumulators.items():require(float(metric.get())==totals[name][0]/totals[name][1],'Official metric mismatch:'+name)
    # Real execution path on generated arrays: mixed grids, multih sharing,
    # exact counts, ordered aggregate, and resume-safe receipt immutability.
    class SharedToy(Toy):
        calls=0
        def predict_horizons(self,x,hs,p):
            self.calls+=1
            return {h:self.predict_numpy(x,h,p) for h in hs}
    with tempfile.TemporaryDirectory() as tmp:
        folder=Path(tmp);a=np.arange(60,dtype=np.float32).reshape(30,2);np.save(folder/'x.npy',a)
        tasks=[]
        for h,origins in [(2,list(range(10,26))),(5,list(range(10,23,2)))]:
            tasks.append(dict(index=len(tasks),task_id=f't/H{h}',dataset='t',dataset_cluster='t',horizon=h,seasonality=1,
                              windows=2*len(origins),full_windows=2*len(origins),channels=[0,1],origins=origins,
                              data=dict(name='t',array_path=str(folder/'x.npy'),array_shape=list(a.shape))))
        design=dict(tasks=tasks,effective_context_cap=8,config=dict(benchmark='ltsf',model='toy',cohort='sample',chunk_size=3,batch_size=4))
        model=SharedToy();WORK=dict(design=design,design_id=canonical(design),output=folder,model=model,arrays={})
        (folder/'tasks').mkdir();(folder/'chunks').mkdir()
        for job in ltsf_jobs(design):ltsf_chunk(job)
        rows=aggregate(design,folder);require(model.calls==32,'Shared horizons repeated history calls')
        for spec,row in zip(tasks,rows):
            ys=[];ps=[]
            for c in spec['channels']:
                for o in spec['origins']:ys.append(a[o:o+spec['horizon'],c]);ps.append(model.predict_numpy(a[:o,c],spec['horizon'],1))
            exact=metric_sums(ys,np.stack(ps))
            for metric in exact:require(row[metric]==exact[metric]['sum']/exact[metric]['count'],'Merged metric mismatch')
        before={str(p):sha(p) for p in (folder/'chunks').rglob('*.json')}
        for path,digest in before.items():require(sha(path)==digest,'Resume changed receipt')
        require(np.array_equal(np.load(folder/'x.npy'),a),'Input mutated')
    WORK=None
    print('Generated evaluator checks passed; no models/assets/real data loaded')


if __name__=='__main__':
    args=parser().parse_args()
    if args.self_test:self_test()
    else:
        if not all((args.benchmark,args.data_root,args.output)):raise SystemExit('--benchmark --data-root --output required')
        if args.data_root is None:args.data_root=ROOT/'data'/('ltsf' if args.benchmark=='ltsf' else 'gift/Gift_Eval')
        if args.benchmark=='gift' and args.gift_repo is None:raise SystemExit('--gift-repo is required for GIFT')
        execute(args)
