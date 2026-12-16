"""Finite-state sensitivity to engineering-stock headroom.

Run --prepare once before --run. The protocol is immutable for a retained run.
All stock configurations share the original contribution and financial law.
"""
from __future__ import annotations

import os
for _name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_name] = '1'
from dataclasses import asdict, replace
from datetime import datetime, timezone
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import platform
import sys
from time import perf_counter
import numpy as np
import pandas as pd
import stock_model as m

HERE=Path(__file__).resolve().parent
RESULTS=HERE/'results'
DELIVERY=(.45,.8,1.2)
HAZARDS=(0.,.08,.15,.22,.35)
ETAS=(0.,.5,2.)
CONFIGURATIONS={'cap2_start1': (2,1), 'cap3_start1': (3,1), 'cap2_start0': (2,0)}

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def save_json(path, data):
    path.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')

def save_csv(path, rows):
    pd.DataFrame(rows).to_csv(path,index=False,float_format='%.15g')

def prepare():
    dest=HERE/'protocol.json'
    if dest.exists():raise RuntimeError('Existing protocol is retained; use --run')
    spec={'created_utc':datetime.now(timezone.utc).isoformat(),
          'purpose':'Check whether settlement-induced instrument reversals survive additional engineering headroom',
          'base_configuration':asdict(m.Config()),
          'configurations':{k:{'stock_cap':a,'initial_engineering_and_qualification':b} for k,(a,b) in CONFIGURATIONS.items()},
          'grid':{'delivery':DELIVERY,'invalidation':HAZARDS,'terminal_weight':ETAS},
          'families':['direct_only','matching_only'],
          'settlement':['locked','prompt'],
          'cash_mesh_coarse':.04,'cash_mesh_fine':.01,
          'service_normalisation':'qualified stock / stock cap',
          'terminal_normalisation':'eta * sum(reference_weight * final engineering stock / stock cap)',
          'financial_law':'B=2.4, one intervention each period, six periods; actual cash retained separately from upward-rounded charge',
          'refinement':'All45 combinations for each stockconfiguration; matching prompt lower at B, upper at B+(T-1)*.01; direct and locked values exact in finance',
          'comparison':'Within each stockconfiguration and eta; cross-configuration value levels are not treatment effects because initial normalised service changes',
          'saturation_diagnostic':'Exact expected saturated cohort fraction at each period under nominal and higher-invalidation laws, eta=0, both instruments and settlement rules',
          'source_hashes':{n:sha(HERE/n) for n in ('stock_model.py','run_stock_extension.py','reference/settlement_reference.py')},
          'software':{'python':sys.version,'platform':platform.platform(),'numpy':np.__version__,'pandas':pd.__version__}}
    save_json(dest,spec)
    print('Protocol saved',flush=True)

def baseline_check():
    file=HERE/'reference/settlement_reference.py'
    spec=importlib.util.spec_from_file_location('reference_settlement',file)
    old=importlib.util.module_from_spec(spec);sys.modules[spec.name]=old;spec.loader.exec_module(old)
    before=old.build_kernel();after=m.build_kernel()
    assert np.array_equal(old.X,after.space.x)
    assert np.array_equal(old.V,after.space.v)
    assert np.array_equal(old.DEMAND,after.space.demand)
    assert np.array_equal(old.INITIAL,after.space.initial)
    err={'reward':float(np.max(np.abs(before.reward-after.reward))),
         'effort':float(np.max(np.abs(before.effort-after.effort))),
         'cash':float(np.max(np.abs(before.actual_payment-after.actual_payment)))}
    delta=0.
    for a in range(10):
        z=before.transition[a]-after.transition[a]
        if z.nnz:delta=max(delta,float(np.abs(z.data).max()))
    err['transition']=delta
    losses=[]
    for rule in ('locked','prompt'):
        for family in ('unrestricted','direct_only','matching_only'):
            for eta in (0.,.5,2.):
                original=old.solve(before,rule,family=family,terminal_weight=eta)
                current=m.solve(after,rule,family=family,terminal_weight=eta)
                losses.append(abs(original.initial_value-current.initial_value))
                assert np.array_equal(original.policy,current.policy)
    err['optimised_value']=max(losses)
    assert max(err.values())<1e-12
    err['state_count']=after.space.size;err['compared_optimal_policies']=len(losses)
    err['status']='passed'
    save_json(RESULTS/'baseline_checks.json',err)
    return err

def run():
    spec=json.loads((HERE/'protocol.json').read_text())
    for name,digest in spec['source_hashes'].items():assert sha(HERE/name)==digest,name
    RESULTS.mkdir(exist_ok=True)
    baseline=baseline_check()
    all_grid=[];all_regions=[];all_traces=[];started=perf_counter()
    for name,(cap,start_stock) in CONFIGURATIONS.items():
        cfg_base=replace(m.Config(),stock_cap=cap,initial_stock=start_stock)
        for delivery in DELIVERY:
            for hazard in HAZARDS:
                cfg=replace(cfg_base,delivery=delivery,reset_probability=hazard)
                kernel=m.build_kernel(cfg)
                for eta in ETAS:
                    coarse={}
                    for family in ('direct_only','matching_only'):
                        for settlement in ('locked','prompt'):
                            sol=m.solve(kernel,settlement,.04,family,eta)
                            want_trace=eta==0 and delivery==.8 and hazard in (.08,.22)
                            out=m.evaluate(sol,detailed=want_trace)
                            if want_trace:
                                all_traces.extend({'configuration':name,'stock_cap':cap,'initial_stock':start_stock,
                                                   'invalidation':hazard,'family':family,'settlement':settlement,
                                                   **p} for p in out.pop('periods'))
                            row={'configuration':name,'stock_cap':cap,'initial_stock':start_stock,
                                 'delivery':delivery,'invalidation':hazard,'terminal_weight':eta,
                                 'family':family,'settlement':settlement,'mesh':.04,
                                 'state_count':kernel.space.size,'bellman_value':sol.initial_value,
                                 'solve_seconds':sol.solve_seconds,**out}
                            all_grid.append(row);coarse[family,settlement]=sol.initial_value
                    assert abs(coarse['direct_only','locked']-coarse['direct_only','prompt'])<1e-11
                    assert coarse['matching_only','prompt']>=coarse['matching_only','locked']-1e-11
                    # Locked and direct-only budgets do not change with the cash mesh.
                    lower=m.solve(kernel,'prompt',.01,'matching_only',eta)
                    upper=m.solve(kernel,'prompt',.01,'matching_only',eta,extra_budget_units=cfg.horizon-1)
                    lower_eval=m.evaluate(lower)
                    assert lower.initial_value>=coarse['matching_only','prompt']-1e-11
                    assert upper.initial_value>=lower.initial_value-1e-11
                    direct=coarse['direct_only','locked'];locked=coarse['matching_only','locked']
                    dl=lower.initial_value-direct;du=upper.initial_value-direct
                    all_regions.append({'configuration':name,'stock_cap':cap,'initial_stock':start_stock,
                                        'delivery':delivery,'invalidation':hazard,'terminal_weight':eta,
                                        'direct_value':direct,'locked_matching_value':locked,
                                        'locked_matching_minus_direct':locked-direct,
                                        'prompt_matching_lower':lower.initial_value,
                                        'prompt_matching_upper':upper.initial_value,
                                        'prompt_matching_minus_direct_lower':dl,
                                        'prompt_matching_minus_direct_upper':du,
                                        'prompt_bracket_width':upper.initial_value-lower.initial_value,
                                        'matching_reversal_confirmed':locked<direct-1e-10 and dl>1e-10,
                                        'prompt_sign_resolved':dl>1e-10 or du<-1e-10,
                                        'finest_mesh':.01,'augmentation':(cfg.horizon-1)*.01,
                                        'fine_bellman_forward_error':abs(lower_eval['objective']-lower.initial_value),
                                        'fine_mass_error':lower_eval['max_mass_error'],
                                        'fine_account_error':lower_eval['max_account_error']})
                save_csv(RESULTS/'mechanism_grid.csv',all_grid)
                save_csv(RESULTS/'instrument_regions.csv',all_regions)
                save_csv(RESULTS/'saturation_paths.csv',all_traces)
                print(json.dumps({'configuration':name,'delivery':delivery,'hazard':hazard,
                                  'grid_cells':len(all_grid),'refined_regions':len(all_regions),
                                  'elapsed_seconds':perf_counter()-started}),flush=True)
    grid=pd.DataFrame(all_grid);regions=pd.DataFrame(all_regions)
    summary={'configurations':{},'grid_cells':len(grid),'refined_regions':len(regions),
             'maximum_bellman_forward_error':float(np.max(np.abs(grid.bellman_value-grid.objective))),
             'maximum_probability_mass_error':float(max(grid.max_mass_error.max(),regions.fine_mass_error.max())),
             'maximum_account_error':float(max(grid.max_account_error.max(),regions.fine_account_error.max())),
             'elapsed_seconds':perf_counter()-started,'baseline_checks':baseline,
             'source_hashes':spec['source_hashes']}
    for name,g in regions.groupby('configuration',sort=False):
        summary['configurations'][name]={'combinations':len(g),
                'confirmed_locked_to_prompt_reversals':int(g.matching_reversal_confirmed.sum()),
                'prompt_signs_unresolved':int((~g.prompt_sign_resolved).sum()),
                'largest_prompt_matching_bracket_width':float(g.prompt_bracket_width.max())}
    save_json(RESULTS/'completion.json',summary)
    print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--prepare',action='store_true');parser.add_argument('--run',action='store_true')
    args=parser.parse_args()
    if args.prepare:prepare()
    if args.run:run()
