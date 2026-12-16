"""Create tables, simultaneous paired bands, figures, and a strict ledger audit.

This script never selects or changes a programme. The selected programme is read
from the selection record frozen before independent validation was run.
"""
from pathlib import Path
import csv
import itertools
import json
import math
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import run_panel as run

HERE = Path(__file__).parent
DEST = HERE/'reports'
ALPHA = .05
SCENARIOS = list(run.model.environments(run.model.load_config()))
ENV_NAMES = {'nominal':'Nominal','more_resets':'More invalidation',
             'lower_delivery':'Slower delivery','joint_adverse':'Joint adverse'}
PROGRAMMES = [p.id for p in run.model.programmes()]
ZERO_IDS = ['D_locked_c0','M_locked_c0','M_lag1_c0','M_immediate_c0']
NAMES = {'D_locked_c0':'Direct','M_locked_c0':'Matching, locked',
         'M_lag1_c0':'Matching, delayed','M_immediate_c0':'Matching, prompt'}

def load(stage, scenario, programme, eta=0., informed=False, mode='rollout'):
    ident=f'{scenario}__{programme}__eta{eta:g}__'+('informed' if informed else 'nominal')+f'__{mode}'
    return dict(np.load(HERE/'results'/stage/(ident+'.npz')))

def write_csv(path, rows):
    assert rows
    with path.open('w', newline='') as f:
        w=csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)

def mean_se(a):
    return float(np.mean(a)),float(np.std(a,ddof=1)/np.sqrt(len(a)))

def audit_files():
    residual=0.; minimum=math.inf; max_service=-math.inf; files=worlds=0
    for f in sorted((HERE/'results').rglob('*.npz')):
        with np.load(f) as a:
            r=a['paid']+a['free_budget']+a['blocked']-21.6
            residual=max(residual,float(np.max(np.abs(r))))
            minimum=min(minimum,*(float(np.min(a[k])) for k in ('paid','free_budget','blocked')))
            max_service=max(max_service,float(a['qualified_service'].max()))
            assert np.all(np.abs(r)<1e-10), str(f)
            assert all(np.all(a[k]>=-1e-10) for k in ('paid','free_budget','blocked')),str(f)
            assert np.all(a['qualified_service']>=.5-1e-12) and np.all(a['qualified_service']<=8.5+1e-12)
            files+=1;worlds+=len(a['paid'])
    return {'files':files,'worlds':worlds,'max_absolute_resource_ledger_residual':residual,
            'minimum_financial_component':minimum,'maximum_qualified_service':max_service,
            'absolute_assertion_tolerance':1e-10,'status':'passed'}

def main():
    DEST.mkdir(exist_ok=True)
    selected=json.loads((HERE/'results/selection_decision.json').read_text())['selected_programme']
    data={(env,p):load('validation',env,p) for env in SCENARIOS for p in PROGRAMMES}
    assert all(len(a['objective'])==4096 for a in data.values())
    means=np.array([[data[env,p]['objective'].mean() for env in SCENARIOS] for p in PROGRAMMES])
    n=4096; K=len(SCENARIOS)*len(PROGRAMMES)*(len(PROGRAMMES)-1)//2
    gamma=math.log(4*K/ALPHA); W=8.
    lo=np.zeros((len(PROGRAMMES),len(PROGRAMMES),len(SCENARIOS)))
    hi=lo.copy();pairrows=[]
    for r,env in enumerate(SCENARIOS):
        for j,m in itertools.combinations(range(len(PROGRAMMES)),2):
            d=data[env,PROGRAMMES[j]]['objective']-data[env,PROGRAMMES[m]]['objective']
            avg,se=mean_se(d)
            rad=math.sqrt(2*float(d.var(ddof=1))*gamma/n)+14*W*gamma/(3*(n-1))
            l,u=max(-W,avg-rad),min(W,avg+rad)
            lo[j,m,r]=l;hi[j,m,r]=u
            lo[m,j,r]=-u;hi[m,j,r]=-l
            pairrows.append({'scenario':env,'programme_a':PROGRAMMES[j],'programme_b':PROGRAMMES[m],
                             'a_minus_b':avg,'paired_mc_se':se,'simultaneous_lower':l,
                             'simultaneous_upper':u,'bernstein_radius':rad})
    regret=(means.max(axis=0)[None,:]-means).max(axis=1)
    rlo=lo.max(axis=(0,2));rhi=hi.max(axis=(0,2))
    ix=PROGRAMMES.index(selected)
    summary={'selected_programme':selected,'validation_point_regret':float(regret[ix]),
             'selected_regret_lower':float(rlo[ix]),'selected_regret_upper':float(rhi[ix]),
             'finite_family_optimal_regret_lower':float(rlo.min()),
             'finite_family_optimal_regret_upper':float(rhi.min()),
             'selected_excess_regret_upper':float(rhi[ix]-rlo.min()),
             'validation_smallest_point_regret_programme':PROGRAMMES[int(np.argmin(regret))],
             'scenario_point_winners':{env:PROGRAMMES[int(np.argmax(means[:,r]))] for r,env in enumerate(SCENARIOS)},
             'scope':'Fixed sixteen-programme family and four specified environments; no re-selection',
             'n':n,'K_unordered':K,'alpha':ALPHA,'return_support':[.5,8.5],
             'empirical_Bernstein_log_factor':gamma,'Bernstein_additive_term':14*W*gamma/(3*(n-1))}
    (DEST/'regret_certificate.json').write_text(json.dumps(summary,indent=2)+'\n')
    write_csv(DEST/'paired_contrasts.csv',pairrows)
    rows=[]
    for j,p in enumerate(PROGRAMMES):
        rows.append({'programme':p,**{env:float(means[j,r]) for r,env in enumerate(SCENARIOS)},
                     'point_max_regret':float(regret[j]),'simultaneous_regret_lower':float(rlo[j]),
                     'simultaneous_regret_upper':float(rhi[j]),'selected_before_validation':p==selected})
    write_csv(DEST/'programme_values_regret.csv',rows)
    accounts=[]
    for (env,p),a in data.items():
        row={'scenario':env,'programme':p}
        for key in ('objective','qualified_service','uniform_service','paid','free_budget','blocked','effort','released'):
            row[key],row[key+'_mc_se']=mean_se(a[key])
        for k,key in enumerate(('direct_awards','matched_awards','reviews')):
            row[key]=float(a['actions'][:,k].mean())
        accounts.append(row)
    write_csv(DEST/'programme_accounts.csv',accounts)
    country=[];cfg=run.model.load_config()
    for (env,p),a in data.items():
        for k,code in enumerate(cfg.countries):
            avg,se=mean_se(a['country_service'][:,k])
            country.append({'scenario':env,'programme':p,'country':code,'mean_service':avg,'mc_se':se,
                            'reference_weight':cfg.weights[k]})
    write_csv(DEST/'country_service.csv',country)
    pathrows=[]
    for (env,p),a in data.items():
        for t,values in enumerate(a['trajectory']):
            avg,se=mean_se(values)
            pathrows.append({'scenario':env,'programme':p,'period':t+1,'mean_service':avg,'mc_se':se})
    write_csv(DEST/'service_paths.csv',pathrows)
    capacity=[]
    for env in SCENARIOS:
        for prefix in ('D_locked','M_locked','M_lag1','M_immediate'):
            for cost in (6,11,16):
                a=data[env,f'{prefix}_c{cost}']['objective']-data[env,f'{prefix}_c0']['objective']
                avg,se=mean_se(a)
                capacity.append({'scenario':env,'programme_prefix':prefix,'capacity_price':cost*.4,
                                 'service_difference':avg,'paired_mc_se':se})
    write_csv(DEST/'capacity_cost_effects.csv',capacity)
    # Ordinary paired 95% intervals are displayed descriptively; the complete
    # multiplicity-adjusted finite-sample comparison is saved separately above.
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,
                         'axes.spines.right':False,'pdf.fonttype':42,'ps.fonttype':42})
    fig,axs=plt.subplots(1,2,figsize=(9.1,3.5),layout='constrained')
    colors=['#747474','#d95f02','#1b9e77']
    for z,p in enumerate(ZERO_IDS[1:]):
        ds=[data[e,p]['objective']-data[e,ZERO_IDS[0]]['objective'] for e in SCENARIOS]
        vals=[mean_se(a) for a in ds]
        x=np.arange(4)+(z-1)*.21
        axs[0].errorbar(x,[a for a,b in vals],yerr=[1.96*b for a,b in vals],fmt='o',ms=4,
                        capsize=2,color=colors[z],label=NAMES[p].replace('Matching, ',''))
    axs[0].axhline(0,color='black',lw=.7)
    axs[0].set_xticks(range(4),['Nominal','More\ninvalidation','Slower\ndelivery','Joint\nadverse'])
    axs[0].set_ylabel('Qualified-service difference from direct grants')
    axs[0].set_title('(a) Matching contracts without capacity purchase')
    axs[0].legend(frameon=False,fontsize=8)
    for j,e in enumerate(SCENARIOS):
        rows=[r for r in capacity if r['scenario']==e and r['programme_prefix']=='M_immediate']
        axs[1].errorbar([r['capacity_price'] for r in rows],[r['service_difference'] for r in rows],
                         yerr=[1.96*r['paired_mc_se'] for r in rows],fmt='o-',ms=3,lw=1,label=ENV_NAMES[e])
    axs[1].axhline(0,color='black',lw=.7)
    axs[1].set_xlabel('Upfront price for three additional review slots')
    axs[1].set_ylabel('Service difference from no capacity purchase')
    axs[1].set_title('(b) Price of review capacity, prompt matching')
    axs[1].legend(frameon=False,fontsize=8)
    fig.savefig(DEST/'CMS_Programme_Comparisons.pdf');fig.savefig(DEST/'CMS_Programme_Comparisons.png',dpi=180)
    plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(9.1,3.35),layout='constrained',sharey=True)
    plot_ids=['D_locked_c0','M_locked_c0','M_immediate_c0','M_immediate_c6']
    for ax,env in zip(axs,('nominal','joint_adverse')):
        for p,col in zip(plot_ids,('#355c7d','#d95f02','#1b9e77','#8f5da2')):
            a=data[env,p]['trajectory'];avg=a.mean(axis=1);se=a.std(axis=1,ddof=1)/np.sqrt(a.shape[1])
            label=NAMES.get(p,'Prompt matching + review capacity')
            ax.plot(np.arange(1,10),avg,label=label,lw=1.5,color=col)
            ax.fill_between(np.arange(1,10),avg-1.96*se,avg+1.96*se,color=col,alpha=.15,lw=0)
        ax.set_title(ENV_NAMES[env]);ax.set_xlabel('Decision period');ax.set_xticks(range(1,10))
    axs[0].set_ylabel('Mean exposure-weighted qualified service')
    axs[1].legend(frameon=False,fontsize=7.5,loc='lower right')
    fig.savefig(DEST/'CMS_Prospective_Paths.pdf');fig.savefig(DEST/'CMS_Prospective_Paths.png',dpi=180)
    plt.close(fig)
    # Diagnostic panels are evaluated on separate worlds and do not change the
    # already frozen programme choice.
    control=[]
    for env in ('nominal','more_resets','joint_adverse'):
        for p in ZERO_IDS:
            a=load('specification_controls',env,p,mode='index')
            b=load('specification_controls',env,p)
            c=load('specification_controls',env,p,informed=True)
            d,se=mean_se(b['objective']-a['objective'])
            inf,ise=mean_se(c['objective']-b['objective'])
            control.append({'scenario':env,'programme':p,'index_value':float(a['objective'].mean()),
                            'nominal_rollout_value':float(b['objective'].mean()),
                            'informed_rollout_value':float(c['objective'].mean()),
                            'rollout_minus_index':d,'paired_mc_se':se,'informed_minus_nominal':inf,
                            'informed_paired_mc_se':ise})
    write_csv(DEST/'specification_controls.csv',control)
    terminal=[]
    for env in ('nominal','joint_adverse'):
        for p in ('D_locked_c0','M_immediate_c0','D_locked_c6','M_immediate_c6'):
            for eta in (0.,.5,2.):
                a=load('terminal_values',env,p,eta=eta)
                terminal.append({'scenario':env,'programme':p,'terminal_weight':eta,
                                 **{k:float(a[k].mean()) for k in ('objective','qualified_service','salvage','paid')},
                                 'capital_awards':float(a['actions'][:,:2].sum(axis=1).mean()),
                                 'reviews':float(a['actions'][:,2].mean())})
    write_csv(DEST/'terminal_values.csv',terminal)
    audit=audit_files();(DEST/'strict_account_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    # Compact LaTeX fragments used verbatim in the manuscript/supplement.
    header='\\begin{tabular}{@{}lrrrr@{}}\n\\toprule\nProgramme & Nominal & More invalidation & Slower delivery & Joint adverse\\\\\n\\midrule\n'
    body=''
    for p in ZERO_IDS:
        body+=NAMES[p]+' & '+' & '.join(f'{data[e,p]["objective"].mean():.4f}' for e in SCENARIOS)+'\\\\\n'
    (DEST/'main_programme_table.tex').write_text(header+body+'\\bottomrule\n\\end{tabular}\n')
    (DEST/'summary.json').write_text(json.dumps({'certificate':summary,'strict_account_audit':audit},indent=2)+'\n')
    print(json.dumps(summary,indent=2));print(json.dumps(audit,indent=2))

if __name__=='__main__':
    main()
