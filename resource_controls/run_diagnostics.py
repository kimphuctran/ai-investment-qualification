"""Frozen revision diagnostics for review scarcity and rollout path counts."""
from __future__ import annotations
import os
for variable in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[variable]='1'
from concurrent.futures import ProcessPoolExecutor,as_completed
from dataclasses import asdict,replace
from datetime import datetime,timezone
from pathlib import Path
import argparse
import hashlib
import json
import sys
import time
import numpy as np
import diagnostic_model as dm

HERE=Path(__file__).resolve().parent
N=1024
CHUNK=64
SCENARIOS=('nominal','more_resets','joint_adverse')

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def programmes():
    result=[]
    for K in (3,9):
        for capital in ('direct','match'):
            label='D' if capital=='direct' else 'M'
            settlement='locked' if capital=='direct' else 'immediate'
            result.append(dm.model.Programme(f'{label}_K{K}_base',capital,settlement,0,0,K,54.))
            for ticks in (0,1,2,3,6):
                result.append(dm.model.Programme(f'{label}_K{K}_extra_c{ticks}',capital,settlement,ticks,3,K,54.))
    return result

def tasks():
    output=[]
    for scenario in SCENARIOS:
        for p in programmes():
            output.append(('capacity',scenario,asdict(p),8,False,False,N))
    for p in programmes():
        if p.shared_slots==9 and p.id.endswith('_base'):
            output.append(('capacity','no_resets',asdict(p),8,False,False,N))
    for scenario in ('more_resets','joint_adverse'):
        for p in programmes():
            if p.shared_slots!=9 or not p.id.endswith('_base'):continue
            for paths in (8,32,64):
                for informed in (False,True):
                    output.append(('rollout',scenario,asdict(p),paths,informed,True,N))
    return output

def condition_id(task):
    stage,scenario,p,paths,informed,nested,n=task
    return f'{scenario}__{p["id"]}__p{paths}__'+('informed' if informed else 'nominal')

def protocol():
    base=dm.model.load_config()
    return {'created_utc':datetime.now(timezone.utc).isoformat(),
      'purpose':'Targeted revision diagnostics; original programme selection is retained unchanged',
      'sample_size_per_cell':N,'chunk_size':CHUNK,'terminal_weight':0,
      'base_configuration':asdict(base),
      'capacity_programmes':[asdict(p) for p in programmes()],
      'capacity_scenarios':list(SCENARIOS),'capacity_paths':8,
      'no_reset_controls':'Two no-purchase K9 programmes with actual pZ=0 and nominal planner, paired to nominal-capacity actual and planning draws. Uniform per-period service must be nondecreasing on every path.',
      'rollout_scenarios':['more_resets','joint_adverse'],
      'rollout_paths':[8,32,64],
      'rollout_programmes':['D_K9_base','M_K9_base'],
      'planning_models':['nominal','actual informed'],
      'nested_randomness':'The rollout panel generates 64 paths at every decision and takes the first L. All counts consume identical-sized banks; first eight paths are a literal subset of32/64 and first32 of64.',
      'capacity_randomness':'Reference eight-path layout, independent revision seeds, paired actual and planning draws across designs within each environment',
      'seeds':{'actual':'913600000 + 100000*stage + 1000*scenario_index','planning':'914600000 + 100000*stage + 1000*scenario_index + chunk_index','stage':'capacity=0, rollout=1; scenario_index follows nominal,more_resets,joint_adverse'},
      'diagnostic_definitions':{
       'slot_filled':'All total intervention slots used; does not by itself establish marginal capacity value',
       'review_capacity_blocked':'An eligible unserved review remains, all slots are used, and residual free reserve after maximum portfolio reservation can pay another review',
       'review_budget_blocked':'An eligible unserved review remains but residual free reserve after maximum reservation cannot pay another review; capacity can also be tight',
       'shared_capital_blocked':'Shared capital limit reached with an unserved unsaturated cohort and enough residual reserve for its permitted capital award',
       'pre_saturation':'Fraction of cohorts at x=2 before decision',
       'post_saturation':'Fraction of cohorts at x=2 after delivery'},
      'inference':'Paired mean differences with Monte Carlo standard errors; targeted diagnostic panels do not redefine the original finite-policy certificate',
      'source_sha256':{str(p.relative_to(HERE)):sha(p) for p in [HERE/'diagnostic_model.py',HERE/'run_diagnostics.py',HERE/'reference/contract_model.py',HERE/'reference/fund_core.py',HERE/'reference/inputs/eu27_exposure_inputs.json']},
      'python':sys.version,'numpy':np.__version__}

def run_condition(task):
    stage,scenario,pdict,paths,informed,nested,n=task
    base=dm.model.load_config()
    actual=replace(base,reset_probability=0.,name='no_resets') if scenario=='no_resets' else dm.model.environments(base)[scenario]
    p=dm.model.Programme(**pdict)
    si=0 if scenario=='no_resets' else SCENARIOS.index(scenario)
    stage_index=0 if stage=='capacity' else 1
    world=dm.model.core.worlds(np.random.default_rng(913600000+100000*stage_index+1000*si),n,base)
    result={};runtime=0.;ledger=0.
    for k,start in enumerate(range(0,n,CHUNK)):
        part=dm.simulate(actual,p,world.subset(slice(start,start+CHUNK)),
                         914600000+100000*stage_index+1000*si+k,
                         paths=paths,planner_cfg=actual if informed else base,nested=nested)
        runtime+=part.pop('runtime_seconds');ledger=max(ledger,part.pop('max_ledger_error'))
        for key,value in part.items():result.setdefault(key,[]).append(value)
    result={k:np.concatenate(v,axis=1 if k=='trajectory' or k.startswith('diag_') else 0) for k,v in result.items()}
    dest=HERE/'results'/stage;dest.mkdir(parents=True,exist_ok=True)
    ident=condition_id(task)
    np.savez_compressed(dest/(ident+'.npz'),**result)
    summary={'id':ident,'stage':stage,'scenario':scenario,'programme':pdict,'paths':paths,
             'informed':informed,'nested':nested,'n':n,'runtime_seconds':runtime,'max_ledger_error':ledger,
             **{k:float(v.mean()) for k,v in result.items() if v.ndim==1}}
    (dest/(ident+'.json')).write_text(json.dumps(summary,indent=2)+'\n')
    return summary

def main():
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--run',action='store_true');p.add_argument('--resume',action='store_true');p.add_argument('--workers',type=int,default=4);p.add_argument('--stage',choices=['all','capacity','rollout'],default='all');args=p.parse_args()
    dest=HERE/'protocol.json'
    if args.prepare:
        assert not dest.exists(),'Retain existing protocol'
        dest.write_text(json.dumps(protocol(),indent=2)+'\n')
    if args.run or args.resume:
        spec=json.loads(dest.read_text())
        for name,digest in spec['source_sha256'].items():assert sha(HERE/name)==digest,name
        items=[t for t in tasks() if args.stage=='all' or t[0]==args.stage]
        if args.resume:
            items=[t for t in items if not all((HERE/'results'/t[0]/(condition_id(t)+ext)).exists() for ext in ('.npz','.json'))]
        begin=time.perf_counter()
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            fs=[pool.submit(run_condition,t) for t in items]
            for completed,future in enumerate(as_completed(fs),1):
                item=future.result()
                print(json.dumps({'completed':completed,'total':len(items),'id':item['id'],'stage':item['stage'],'objective':item['objective'],'elapsed_seconds':time.perf_counter()-begin}),flush=True)

if __name__=='__main__':main()
