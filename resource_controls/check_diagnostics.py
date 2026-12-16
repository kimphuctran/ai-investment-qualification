"""Check instrumented dynamics against the retained immutable reference panel."""
from __future__ import annotations
import os
for variable in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[variable]='1'
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
import argparse
import json
import numpy as np
import diagnostic_model as dm

HERE=Path(__file__).resolve().parent

def one(task):
    original,scenario,j,pid=task
    base=dm.model.load_config();actual=dm.model.environments(base)[scenario]
    p=next(x for x in dm.model.programmes() if x.id==pid)
    bank=dm.model.core.worlds(np.random.default_rng(863100000+100000+1000*j),4096,base)
    result=dm.simulate(actual,p,bank.subset(slice(0,64)),864100000+100000+1000*j,
                       paths=8,planner_cfg=base,nested=False)
    target=Path(original)/'results/validation'/f'{scenario}__{pid}__eta0__nominal__rollout.npz'
    max_error=0.
    with np.load(target) as old:
        for key in old.files:
            b=old[key][:,:64] if key=='trajectory' else old[key][:64]
            error=float(np.max(np.abs(result[key]-b)))
            max_error=max(max_error,error)
            assert np.array_equal(result[key],b),(scenario,pid,key,error)
    return {'scenario':scenario,'programme':pid,'max_output_error':max_error,
            'max_account_error':result['max_ledger_error']}

def main():
    p=argparse.ArgumentParser();p.add_argument('--original-panel',type=Path,required=True);p.add_argument('--workers',type=int,default=4);args=p.parse_args()
    base=dm.model.load_config()
    tasks=[(str(args.original_panel),scenario,j,programme.id)
           for j,scenario in enumerate(dm.model.environments(base)) for programme in dm.model.programmes()]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:checks=list(pool.map(one,tasks))
    # At64 paths the nested implementation has the exact reference RNG layout.
    actual=dm.model.environments(base)['joint_adverse']
    bank=dm.model.core.worlds(np.random.default_rng(945617),8,base)
    p=next(x for x in dm.model.programmes() if x.id=='M_immediate_c0')
    reference=dm.model.simulate(actual,p,0.,bank,945618,paths=64,planner_cfg=actual)
    nested=dm.simulate(actual,p,bank,945618,paths=64,planner_cfg=actual,nested=True)
    error=0.
    for key in reference:
        if key=='runtime_seconds':continue
        error=max(error,float(np.max(np.abs(reference[key]-nested[key]))))
        assert np.array_equal(reference[key],nested[key]),key
    out={'baseline_cells':len(checks),'baseline_trajectories':64*len(checks),
         'baseline_max_output_error':max(x['max_output_error'] for x in checks),
         'baseline_max_account_error':max(x['max_account_error'] for x in checks),
         'nested64_reference_max_output_error':error,'cells':checks,'status':'passed'}
    (HERE/'implementation_checks.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps({k:v for k,v in out.items() if k!='cells'},indent=2))

if __name__=='__main__':main()
