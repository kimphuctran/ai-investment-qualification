"""Refine only instrument contrasts whose retained cash brackets cross zero.

This changes numerical precision, not the experimental parameter grid. The
addendum protocol records all unresolved input cells before solving them.
"""
import os
for _key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[_key]='1'
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
from time import perf_counter
import numpy as np
import pandas as pd
import stock_model as m

HERE=Path(__file__).parent

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def main():
    assert (HERE/'results/completion.json').exists(), 'The full grid must finish first'
    frame=pd.read_csv(HERE/'results/instrument_regions.csv')
    needed=frame.loc[~frame.prompt_sign_resolved].copy()
    schedule=(.005,.0025)
    protocol={'created_utc':datetime.now(timezone.utc).isoformat(),
              'selection':'All cells whose original .01 prompt difference bracket contains zero',
              'input_sha256':sha(HERE/'results/instrument_regions.csv'),
              'source_sha256':sha(HERE/'refine_unresolved.py'),
              'stock_model_sha256':sha(HERE/'stock_model.py'),
              'meshes':schedule,'stop_rule':'Stop at first resolved sign or after .0025; retain all unresolved signs honestly',
              'selected_cells':needed[['configuration','delivery','invalidation','terminal_weight']].to_dict(orient='records')}
    path=HERE/'refinement_protocol.json'
    if path.exists():
        old=json.loads(path.read_text())
        assert old['input_sha256']==protocol['input_sha256']
        assert old['source_sha256']==protocol['source_sha256']
    else:path.write_text(json.dumps(protocol,indent=2)+'\n')
    records=[];start=perf_counter()
    for idx,row in needed.iterrows():
        k=m.build_kernel(replace(m.Config(),stock_cap=int(row.stock_cap),
                         initial_stock=int(row.initial_stock),delivery=float(row.delivery),
                         reset_probability=float(row.invalidation)))
        direct=float(row.direct_value)
        lower_old=float(row.prompt_matching_lower);upper_old=float(row.prompt_matching_upper)
        for mesh in schedule:
            sol=m.solve(k,'prompt',mesh,'matching_only',float(row.terminal_weight))
            high=m.solve(k,'prompt',mesh,'matching_only',float(row.terminal_weight),extra_budget_units=k.config.horizon-1)
            metrics=m.evaluate(sol)
            assert sol.initial_value>=lower_old-1e-10
            lower=max(lower_old,sol.initial_value)
            upper=min(upper_old,high.initial_value)
            assert lower<=upper+1e-10
            dl,du=lower-direct,upper-direct
            resolved=bool(dl>1e-10 or du<-1e-10)
            records.append({'configuration':row.configuration,'delivery':row.delivery,
                            'invalidation':row.invalidation,'terminal_weight':row.terminal_weight,
                            'mesh':mesh,'computed_lower':sol.initial_value,'computed_upper':high.initial_value,
                            'intersected_lower':lower,'intersected_upper':upper,'difference_lower':dl,
                            'difference_upper':du,'resolved':resolved,
                            'bellman_forward_error':abs(metrics['objective']-sol.initial_value),
                            'mass_error':metrics['max_mass_error'],'account_error':metrics['max_account_error']})
            for key,val in {'prompt_matching_lower':lower,'prompt_matching_upper':upper,
                            'prompt_matching_minus_direct_lower':dl,'prompt_matching_minus_direct_upper':du,
                            'prompt_bracket_width':upper-lower,'finest_mesh':mesh,
                            'augmentation':(k.config.horizon-1)*mesh,'prompt_sign_resolved':resolved,
                            'matching_reversal_confirmed':bool(row.locked_matching_minus_direct<-1e-10 and dl>1e-10),
                            'fine_bellman_forward_error':abs(metrics['objective']-sol.initial_value),
                            'fine_mass_error':metrics['max_mass_error'],'fine_account_error':metrics['max_account_error']}.items():
                frame.loc[idx,key]=val
            print(json.dumps(records[-1]),flush=True)
            if resolved:break
            lower_old,upper_old=lower,upper
    pd.DataFrame(records).to_csv(HERE/'results/adaptive_cash_refinements.csv',index=False,float_format='%.15g')
    frame.to_csv(HERE/'results/final_instrument_regions.csv',index=False,float_format='%.15g')
    summary={'selected_cells':len(needed),'refinement_solves':2*len(records),
             'unresolved_cells_remaining':int((~frame.prompt_sign_resolved).sum()),
             'elapsed_seconds':perf_counter()-start,'method':'intersection of analytic continuous-finance brackets'}
    (HERE/'results/refinement_completion.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary),flush=True)

if __name__=='__main__':main()
