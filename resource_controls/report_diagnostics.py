"""Summarise the frozen capacity and nested-rollout diagnostic panels."""
from __future__ import annotations
from pathlib import Path
import argparse
import csv
import json
import math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import run_diagnostics as run

HERE=Path(__file__).resolve().parent
REPORT=HERE/'reports'
ENAMES={'nominal':'Nominal','more_resets':'More invalidation','joint_adverse':'Joint adverse','no_resets':'No invalidation'}

def mean_se(a):return float(np.mean(a)),float(np.std(a,ddof=1)/math.sqrt(len(a)))

def write_rows(name,rows):
    with (REPORT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def load(task):
    path=HERE/'results'/task[0]/(run.condition_id(task)+'.npz')
    return dict(np.load(path))

def ident(stage,scenario,pid,paths=8,informed=False):
    return (stage,scenario,pid,paths,informed)

def main(capacity_only=False):
    REPORT.mkdir(exist_ok=True)
    data={};meta={}
    for task in run.tasks():
        if capacity_only and task[0]!='capacity':continue
        key=ident(task[0],task[1],task[2]['id'],task[3],task[4])
        data[key]=load(task)
        meta[key]=json.loads((HERE/'results'/task[0]/(run.condition_id(task)+'.json')).read_text())
    n=run.N
    all_means=[];periods=[];max_error=0.;no_reset_violation=0.;max_service_error=0.
    for key,a in data.items():
        stage,env,pid,paths,informed=key;p=meta[key]['programme']
        row={'stage':stage,'environment':env,'programme':pid,'shared_slots':p['shared_slots'],
             'extra_review_slots':p['extra_review_slots'],'capacity_price':.4*p['capacity_cost'],
             'paths':paths,'informed':informed,'n':n,'runtime_seconds':meta[key]['runtime_seconds']}
        for k in ('objective','uniform_service','paid','free_budget','blocked','effort'):
            row[k],row[k+'_mc_se']=mean_se(a[k])
        for j,k in enumerate(('direct_awards','matched_awards','reviews')):
            row[k]=float(a['actions'][:,j].mean())
        for k in ('diag_review_capacity_blocked','diag_review_budget_blocked','diag_slot_filled'):
            row[k.replace('diag_','')+'_fraction']=float(a[k].mean())
        total_slots=p['shared_slots']+p['extra_review_slots']
        row['slot_utilisation_fraction'],row['slot_utilisation_mc_se']=mean_se(a['diag_used_slots'].mean(axis=0)/total_slots)
        all_means.append(row)
        for t in range(a['trajectory'].shape[0]):
            r={'stage':stage,'environment':env,'programme':pid,'paths':paths,'informed':informed,'period':t+1}
            r['qualified_service'],r['qualified_service_mc_se']=mean_se(a['trajectory'][t])
            for k,v in a.items():
                if k.startswith('diag_'):
                    r[k[5:]],r[k[5:]+'_mc_se']=mean_se(v[t])
            r['slot_utilisation_fraction'],r['slot_utilisation_mc_se']=mean_se(a['diag_used_slots'][t]/total_slots)
            periods.append(r)
        residual=a['paid']+a['free_budget']+a['blocked']-21.6
        max_error=max(max_error,float(np.max(np.abs(residual))),meta[key]['max_ledger_error'])
        assert np.all(np.abs(residual)<1e-10)
        objective_error=float(np.max(np.abs(a['trajectory'].sum(axis=0)-a['objective'])))
        uniform_error=float(np.max(np.abs(a['diag_period_uniform_service'].sum(axis=0)-a['uniform_service'])))
        max_service_error=max(max_service_error,objective_error,uniform_error)
        assert max(objective_error,uniform_error)<1e-10
        if env=='no_resets':
            violation=float(np.maximum(-np.diff(a['diag_period_uniform_service'],axis=0),0).max())
            no_reset_violation=max(no_reset_violation,violation)
    write_rows('programme_means.csv',all_means)
    write_rows('period_diagnostics.csv',periods)
    #60 purchased/free-expansion contrasts across the three original environments.
    capacity=[];gamma=math.log(4*60/.05)
    for env in run.SCENARIOS:
        for K in (3,9):
            for capital in ('D','M'):
                base=data[ident('capacity',env,f'{capital}_K{K}_base')]
                for ticks in (0,1,2,3,6):
                    new=data[ident('capacity',env,f'{capital}_K{K}_extra_c{ticks}')]
                    diff=new['objective']-base['objective'];avg,se=mean_se(diff)
                    radius=math.sqrt(2*float(diff.var(ddof=1))*gamma/n)+14*8*gamma/(3*(n-1))
                    capacity.append({'environment':env,'capital':capital,'shared_slots':K,
                        'extra_review_slots':3,'capacity_price':ticks*.4,'baseline_value':float(base['objective'].mean()),
                        'expanded_value':float(new['objective'].mean()),'service_difference':avg,'paired_mc_se':se,
                        'pointwise95_lower':avg-1.96*se,'pointwise95_upper':avg+1.96*se,
                        'simultaneous_bernstein_lower':max(-8,avg-radius),
                        'simultaneous_bernstein_upper':min(8,avg+radius),
                        'baseline_review_capacity_blocked_fraction':float(base['diag_review_capacity_blocked'].mean()),
                        'expanded_review_capacity_blocked_fraction':float(new['diag_review_capacity_blocked'].mean()),
                        'baseline_review_budget_blocked_fraction':float(base['diag_review_budget_blocked'].mean()),
                        'expanded_review_budget_blocked_fraction':float(new['diag_review_budget_blocked'].mean())})
    write_rows('capacity_differences.csv',capacity)
    endpoints=[r for r in capacity if np.isclose(r['capacity_price'],0) or np.isclose(r['capacity_price'],2.4)]
    write_rows('capacity_endpoint_contrasts.csv',endpoints)
    binding=[];terminal=[]
    for env in run.SCENARIOS:
        for K in (3,9):
            for capital in ('D','M'):
                a=data[ident('capacity',env,f'{capital}_K{K}_base')]
                row={'environment':env,'capital':capital,'shared_slots':K,
                     'n_worlds':n,'n_period_worlds':9*n}
                for k in ('review_capacity_blocked','review_budget_blocked','slot_filled'):
                    row[k+'_fraction']=float(a['diag_'+k].mean())
                    # Sampling units are independent worlds, not correlated periods.
                    row[k+'_mc_se']=mean_se(a['diag_'+k].mean(axis=0))[1]
                binding.append(row)
                if env=='joint_adverse' and K==9:
                    row={'environment':env,'capital':capital,'shared_slots':K,'period':9,'n':n}
                    for k in ('pre_budget','pre_review_backlog','pre_saturation',
                              'unfunded_review_backlog','review_capacity_blocked',
                              'review_budget_blocked','period_uniform_service'):
                        row[k],row[k+'_mc_se']=mean_se(a['diag_'+k][-1])
                    for k,v in (
                        ('pre_budget_cannot_pay_one_review_fraction',a['diag_pre_budget'][-1]<.4-1e-10),
                        ('pre_budget_cannot_pay_all_eligible_reviews_fraction',
                         a['diag_pre_budget'][-1]<.4*a['diag_pre_review_backlog'][-1]-1e-10)):
                        row[k],row[k+'_mc_se']=mean_se(v)
                    terminal.append(row)
    write_rows('binding_fractions.csv',binding)
    write_rows('terminal_joint_adverse.csv',terminal)
    if capacity_only:
        print(json.dumps({'status':'capacity tables only','capacity_cells':len(data),
                          'contrasts':len(capacity),'endpoint_contrasts':len(endpoints),
                          'max_absolute_financial_residual':max_error,
                          'max_absolute_service_aggregation_error':max_service_error},indent=2))
        return
    infos=[];pathdiff=[]
    for env in ('more_resets','joint_adverse'):
        for capital in ('D','M'):
            pid=f'{capital}_K9_base'
            for L in (8,32,64):
                nominal=data[ident('rollout',env,pid,L,False)]
                informed=data[ident('rollout',env,pid,L,True)]
                diff=informed['objective']-nominal['objective'];avg,se=mean_se(diff)
                infos.append({'environment':env,'capital':capital,'paths':L,
                              'nominal_planner_mean':float(nominal['objective'].mean()),
                              'informed_planner_mean':float(informed['objective'].mean()),
                              'informed_minus_nominal':avg,'paired_mc_se':se,
                              'pointwise95_lower':avg-1.96*se,'pointwise95_upper':avg+1.96*se})
            for informed in (False,True):
                for low,high in ((8,32),(8,64),(32,64)):
                    a=data[ident('rollout',env,pid,high,informed)]['objective']
                    b=data[ident('rollout',env,pid,low,informed)]['objective']
                    avg,se=mean_se(a-b)
                    pathdiff.append({'environment':env,'capital':capital,'informed':informed,
                                     'low_paths':low,'high_paths':high,'high_minus_low':avg,
                                     'paired_mc_se':se,'pointwise95_lower':avg-1.96*se,'pointwise95_upper':avg+1.96*se})
    write_rows('planning_information_contrasts.csv',infos)
    write_rows('planning_path_contrasts.csv',pathdiff)
    noreset=[]
    for capital in ('D','M'):
        pid=f'{capital}_K9_base'
        a=data[ident('capacity','no_resets',pid)];b=data[ident('capacity','nominal',pid)]
        avg,se=mean_se(a['objective']-b['objective'])
        noreset.append({'capital':capital,'no_reset_mean_service':float(a['objective'].mean()),
                        'nominal_reset_mean_service':float(b['objective'].mean()),
                        'no_reset_minus_nominal':avg,'paired_mc_se':se,
                        'no_reset_uniform_service_decreases':int(np.sum(np.diff(a['diag_period_uniform_service'],axis=0)<-1e-14)),
                        'nominal_uniform_service_decreases':int(np.sum(np.diff(b['diag_period_uniform_service'],axis=0)<-1e-14)),
                        'no_reset_final_saturation_fraction':float(a['diag_post_saturation'][-1].mean()),
                        'nominal_final_saturation_fraction':float(b['diag_post_saturation'][-1].mean()),
                        'no_reset_final_uniform_service':float(a['diag_period_uniform_service'][-1].mean()),
                        'nominal_final_uniform_service':float(b['diag_period_uniform_service'][-1].mean())})
    write_rows('no_reset_controls.csv',noreset)
    summary={'cells':len(data),'paired_worlds_per_cell':n,'evaluated_trajectories':n*len(data),
             'distinct_actual_world_banks':5,'capacity_contrasts':len(capacity),'rollout_information_contrasts':len(infos),
             'positive_capacity_point_estimates':sum(r['service_difference']>0 for r in capacity),
             'positive_capacity_approx95_lower':sum(r['pointwise95_lower']>0 for r in capacity),
             'positive_capacity_simultaneous_Bernstein_lower':sum(r['simultaneous_bernstein_lower']>0 for r in capacity),
             'max_absolute_financial_residual':max_error,'max_absolute_service_aggregation_error':max_service_error,
             'no_reset_max_uniform_service_decrease':no_reset_violation,
             'scope':'Targeted revision diagnostics under stated mechanisms, fixed rollout controller, and independent revision seeds; no update to original selected programme/certificate'}
    (REPORT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10.5,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    fig,axs=plt.subplots(2,2,figsize=(6.6,5.1),layout='constrained',sharey=True,sharex=True)
    for r,env in enumerate(('nominal','more_resets')):
        for c,K in enumerate((3,9)):
            ax=axs[r,c]
            for capital,col,marker in (('D','#355c7d','o'),('M','#b65d19','s')):
                lines=[x for x in capacity if x['environment']==env and x['shared_slots']==K and x['capital']==capital]
                ax.errorbar([x['capacity_price'] for x in lines],[x['service_difference'] for x in lines],
                            yerr=[1.96*x['paired_mc_se'] for x in lines],color=col,fmt=marker+'-',lw=1,ms=3,capsize=2,
                            label='Direct' if capital=='D' else 'Prompt matching')
            ax.axhline(0,color='black',lw=.7);ax.set_title(f'{ENAMES[env]}, K={K}',fontsize=10)
            ax.set_xticks([0,.4,.8,1.2,2.4]);ax.grid(axis='y',alpha=.15)
            if c==0:ax.set_ylabel('Service gain')
            if r==1:ax.set_xlabel('Upfront capacity price')
    axs[0,0].legend(frameon=False,fontsize=9)
    fig.savefig(REPORT/'CMS_Capacity_Scarcity.pdf');fig.savefig(REPORT/'CMS_Capacity_Scarcity.png',dpi=180);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(6.6,3.0),layout='constrained',sharey=True)
    for ax,env in zip(axs,('more_resets','joint_adverse')):
        for capital,col,marker,off in (('D','#355c7d','o',-.05),('M','#b65d19','s',.05)):
            lines=[x for x in infos if x['environment']==env and x['capital']==capital]
            ax.errorbar(np.arange(3)+off,[x['informed_minus_nominal'] for x in lines],
                        yerr=[1.96*x['paired_mc_se'] for x in lines],fmt=marker+'-',lw=1,ms=4,capsize=3,color=col,
                        label='Direct' if capital=='D' else 'Prompt matching')
        ax.axhline(0,color='black',lw=.7);ax.set_xticks(range(3),['8','32','64']);ax.set_xlabel('Planning paths');ax.set_title(ENAMES[env])
    axs[0].set_ylabel('Informed-minus-nominal service');axs[1].legend(frameon=False,fontsize=9)
    fig.savefig(REPORT/'CMS_Rollout_Path_Controls.pdf');fig.savefig(REPORT/'CMS_Rollout_Path_Controls.png',dpi=180);plt.close(fig)
    # Tables use four decimals for Monte Carlo summaries, independent of raw precision.
    def tex_table(header,rows,caption,label,align):
        return ('\\begin{table}[htbp]\n\\centering\\small\n\\begin{tabular}{@{}'+align+'@{}}\n\\toprule\n'
                +header+'\\\\\n\\midrule\n'+'\n'.join(' & '.join(x)+'\\\\' for x in rows)
                +'\n\\bottomrule\n\\end{tabular}\n\\caption{'+caption+'}\n\\label{'+label+'}\n\\end{table}\n')
    body=[]
    for env in ('nominal','more_resets','joint_adverse'):
        for K in (3,9):
            for capital in ('D','M'):
                lines=[x for x in endpoints if x['environment']==env and x['shared_slots']==K and x['capital']==capital]
                body.append([ENAMES[env],str(K),'Direct' if capital=='D' else 'Matching',
                             *[f'{x["service_difference"]:.4f} ({x["paired_mc_se"]:.4f})' for x in lines]])
    tex=r'''\subsection{Review scarcity and the price of extra capacity}
\label{supp:revision-capacity}

The resource-sensitivity panel fixes the gross budget at 21.6 and the horizon at nine
periods. It compares three or nine shared intervention slots, direct or
promptly settled matching grants, and no expansion against three additional
review-only slots at prices 0, 0.4, 0.8, 1.2 and 2.4. The capital limit
remains at the original shared-slot level when review capacity expands.
Nominal, increased-invalidation and joint-adverse environments use 1,024
paired worlds per cell. All controllers retain the nominal planning law
and eight planning paths. This separate evaluation sample does not alter the
original programme selection or its independent validation certificate.

'''
    tex+=tex_table(r'Environment & $K$ & Capital & $c_P=0$ & $c_P=2.4$',body,
       'Mean service difference between the expanded and unexpanded programme, with paired Monte Carlo standard errors in parentheses. Each value compares the same capital instrument, shared capacity, environment and gross budget. These are differences between fixed rollout programmes, not differences between unrestricted dynamic optima. The complete price grid is retained in Online Resource~2.',
       'tab:supp-capacity-revision','lrlll')
    tex+=r'''Per-period resource diagnostics distinguish a filled slot limit from a
currently binding review-capacity constraint. The latter requires an
eligible unserved review, all slots occupied, and sufficient reserve after
the announced portfolio's maximum reservation to pay for another review.
Budget blocking requires an eligible unserved review and insufficient
remaining reserve for that review; it can coexist with a filled slot limit.
The full per-world observations and per-period summaries are retained in
Online Resource~2. Mean paired differences, their Monte Carlo standard
errors and approximate pointwise 95\% intervals appear in
\texttt{capacity\_differences.csv}. That file additionally provides
simultaneous empirical Bernstein bounds across all 60 expansion contrasts,
using the same bounded-return argument as the main study.

'''
    body=[]
    for x in binding:
        body.append([ENAMES[x['environment']],str(x['shared_slots']),
                     'Direct' if x['capital']=='D' else 'Matching',
                     f'{x["review_capacity_blocked_fraction"]:.4f}',
                     f'{x["review_budget_blocked_fraction"]:.4f}',f'{x["slot_filled_fraction"]:.4f}'])
    tex+=tex_table(r'Environment & $K$ & Capital & Capacity blocked & Budget blocked & Slots filled',body,
       'Resource conditions for unexpanded programmes, expressed as fractions of all nine periods in 1,024 worlds. Blocking indicators are assessed after maximum reservations for the chosen portfolio and before refunds from that portfolio. They are operational diagnostics, not shadow prices. Online Resource~2 reports world-clustered Monte Carlo standard errors.',
       'tab:supp-binding-revision','lrlrrr')
    body=[]
    for x in terminal:
        body.append(['Direct' if x['capital']=='D' else 'Matching',
                     f'{x["pre_budget"]:.4f}',f'{x["pre_review_backlog"]:.4f}',
                     f'{x["pre_saturation"]:.4f}',f'{x["unfunded_review_backlog"]:.4f}',
                     f'{x["period_uniform_service"]:.4f}'])
    tex+=tex_table(r'Capital & Free reserve & Review backlog & Saturation & Unassigned & Service',body,
       'Terminal-period diagnostics for unexpanded programmes with nine shared slots in the joint-adverse environment. Free reserve, eligible review backlog and engineering saturation refer to the state before period-nine portfolio choice. Unassigned counts eligible cohorts receiving no intervention in that portfolio. Service is uniformly weighted period-nine service after review and before invalidation. All entries are means over 1,024 worlds; free reserve is in resource units, backlog and unassigned values are cohort counts, and saturation and service are fractions.',
       'tab:supp-terminal-revision','lrrrrr')
    tex+=r'''\subsection{Planning-path sensitivity}
\label{supp:revision-rollout}

The path-count experiment compares 8, 32 and 64 planning paths for direct
and promptly settled matching programmes with nine shared slots and no
capacity purchase. Each policy is evaluated under nominal or informed
planning in the increased-invalidation and joint-adverse environments.
The 24 cells each contain 1,024 new paired evaluation worlds. At each
decision, a 64-path planning bank is generated and its first $L$ paths
are used. All path counts consume the same random-bank dimensions,
so the smaller banks are nested prefixes throughout adaptive execution.
Planning draws are common across root candidates. Separately generated
evaluation disturbances are common across controllers; planning and
evaluation use independent random banks.
The same five portfolio-construction rules and continuation rule are used.
Generated portfolios and continuation decisions can vary with the planning
law and visited state.

'''
    body=[]
    for x in infos:
        body.append([ENAMES[x['environment']],'Direct' if x['capital']=='D' else 'Matching',str(x['paths']),
                     f'{x["nominal_planner_mean"]:.4f}',f'{x["informed_planner_mean"]:.4f}',
                     f'{x["informed_minus_nominal"]:.4f}',f'{x["paired_mc_se"]:.4f}'])
    tex+=tex_table(r'Environment & Capital & Paths & Nominal & Informed & Difference & MCSE',body,
       'Planning-specification comparison at each path count. Difference is informed minus nominal planning, with a paired Monte Carlo standard error. Approximate pointwise intervals and within-planner path-count differences are in Online Resource~2.',
       'tab:supp-path-revision','llrrrrr')
    tex+=r'''The instrumented implementation reproduces all retained numerical outcome
arrays exactly for the first 64 worlds in each of the 64 original
programme--environment cells. At 64 paths, the nested implementation also
matches the reference rollout's random layout and outcomes exactly in an
eight-world joint-adverse matching check.
Financial identities are checked with absolute tolerance $10^{-10}$ at
each realised transition and at the horizon. Increasing the path count
changes estimation noise and candidate choices; it leaves the restricted
portfolio-construction rules and approximate continuation rule unchanged.

\subsection{No-invalidation control and saturation}
\label{supp:no-invalidation}

Two additional controls set actual invalidation to zero for the unexpanded
direct and promptly settled matching programmes with nine shared slots.
Their planners remain nominal, and the actual and planning draws are
paired with the nominal-capacity experiment. Without invalidation,
qualification is pathwise nondecreasing: a review can only replace
$v_{it}$ by $x_{it}\geq v_{it}$, and otherwise qualification persists.
Engineering saturation can stop further growth but cannot by itself
reduce uniformly weighted service. The exposure-weighted reward can
still change when its regime changes.

'''
    body=[]
    for x in noreset:
        body.append(['Direct' if x['capital']=='D' else 'Matching',f'{x["no_reset_mean_service"]:.4f}',
                     f'{x["no_reset_final_saturation_fraction"]:.4f}',str(x['no_reset_uniform_service_decreases']),
                     f'{x["nominal_final_saturation_fraction"]:.4f}'])
    tex+=tex_table(r'Capital & Service & Saturation & Decreases & Nominal saturation',body,
       'No-invalidation controls. Service is exposure-weighted cumulative service over nine periods. Saturation is the fraction of cohorts at the engineering ceiling after the final delivery. Decreases counts negative consecutive changes in uniformly weighted period service across all 1,024 paths. The zero count verifies the monotonicity property on these simulated paths.',
       'tab:supp-no-reset','lrrrr')
    (REPORT/'CMS_Revision_Diagnostics.tex').write_text(tex)
    def cfind(env,K,capital,price):
        return next(x for x in capacity if x['environment']==env and x['shared_slots']==K
                    and x['capital']==capital and np.isclose(x['capacity_price'],price))
    def ifind(env,capital,L):
        return next(x for x in infos if x['environment']==env and x['capital']==capital and x['paths']==L)
    cd=cfind('nominal',3,'D',2.4);cm=cfind('nominal',3,'M',2.4)
    id64=ifind('joint_adverse','D',64);im64=ifind('joint_adverse','M',64)
    rd64=ifind('more_resets','D',64);rm64=ifind('more_resets','M',64)
    td,tm=terminal;nd,nm=noreset
    main_text=rf'''\subsection{{Resource scarcity and planning sensitivity}}

A separate diagnostic panel evaluates 98 conditions on 1,024 new paired
worlds per condition. It preserves the original selected programme and
validation certificate. The capacity experiment holds the gross budget at
21.6 and the horizon at nine periods, varies shared capacity between three
and nine slots, and compares no expansion with three additional review-only
slots at five prices from zero to 2.4. The capital-award limit is unchanged.
All capacity comparisons use the same eight-path controller and nominal
planning law.

Under nominal mechanisms and three shared slots, a capacity price of 2.4
increases service by {cd['service_difference']:.4f} (paired MCSE
{cd['paired_mc_se']:.4f}) with direct grants and {cm['service_difference']:.4f}
(MCSE {cm['paired_mc_se']:.4f}) with prompt matching. Every one of the 30
expansion contrasts at three shared slots has a positive simultaneous
Bernstein lower bound within the separate family of 60 capacity contrasts.
The smallest lower bound is {min(x['simultaneous_bernstein_lower'] for x in capacity if x['shared_slots']==3):.4f}.
At nine shared slots, the price-2.4 contrasts are negative in all six
instrument--environment combinations. These are differences between fixed
rollout programmes, not differences between unrestricted optimal values.
In particular, free capacity can worsen a heuristic controller's outcome
when its candidate portfolios and subsequent spending change; free-capacity
monotonicity applies to reoptimised value, not automatically to this controller.

The period diagnostics also rule out interpreting the average budget per
period as evidence of universally slack capacity. In the nominal unexpanded
programmes with nine shared slots, eligible unassigned reviews coexist with
full slots and sufficient residual reserve in
{next(x['review_capacity_blocked_fraction'] for x in binding if x['environment']=='nominal' and x['shared_slots']==9 and x['capital']=='D'):.4f}
of period--world observations for direct grants and
{next(x['review_capacity_blocked_fraction'] for x in binding if x['environment']=='nominal' and x['shared_slots']==9 and x['capital']=='M'):.4f}
for matching. These local feasible-append indicators are not shadow values.

A second panel couples 8, 32 and 64 planning paths through nested prefixes
of common 64-path banks. The portfolio-construction rules and continuation rule remain
fixed. With 64 paths, informed-minus-nominal service is
{rd64['informed_minus_nominal']:.4f} (MCSE {rd64['paired_mc_se']:.4f}) for direct
grants and {rm64['informed_minus_nominal']:.4f} (MCSE {rm64['paired_mc_se']:.4f})
for matching under increased invalidation. The corresponding joint-adverse
differences are {id64['informed_minus_nominal']:.4f} (MCSE
{id64['paired_mc_se']:.4f}) and {im64['informed_minus_nominal']:.4f}
(MCSE {im64['paired_mc_se']:.4f}). Increasing the sample count therefore
does not supply a value-of-information or global-optimality guarantee.
These controls separate planning-sample sensitivity from the unchanged
portfolio-construction rules and continuation approximation, without attributing every
observed gap to a single approximation component.

Finally, setting actual invalidation to zero yields no negative consecutive
change in uniform service on any of the 2,048 evaluation paths. Final
engineering saturation is {nd['no_reset_final_saturation_fraction']:.4f}
for direct grants and {nm['no_reset_final_saturation_fraction']:.4f} for matching.
Saturation can stop growth but cannot itself reduce persistent qualification.
Under joint adverse, matching instead combines higher saturation before
period-nine portfolio choice ({tm['pre_saturation']:.4f} versus {td['pre_saturation']:.4f}) with
lower uniform terminal service ({tm['period_uniform_service']:.4f} versus
{td['period_uniform_service']:.4f}). Its lower mean free reserve and larger
unassigned review backlog are consistent with a finance and requalification
trade-off. The diagnostics describe this mechanism under the stated model;
they do not identify calibrated national investment effects.
'''
    (REPORT/'CMS_Resource_Main_Results.tex').write_text(main_text)
    print(json.dumps(summary,indent=2))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--capacity-only',action='store_true',help='Produce completed capacity CSV tables before the rollout panel finishes')
    main(capacity_only=parser.parse_args().capacity_only)
