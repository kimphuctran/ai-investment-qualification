"""Generate the stock-headroom tables and figure from retained computations."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE=Path(__file__).parent
LABELS={'cap2_start1':r'$\bar x=2,\ x_0=1$',
        'cap3_start1':r'$\bar x=3,\ x_0=1$',
        'cap2_start0':r'$\bar x=2,\ x_0=0$'}
ORDER=list(LABELS)

def tex_sci(value):
    coefficient, exponent=f'{value:.2e}'.split('e')
    return '$'+coefficient+r'\times10^{'+str(int(exponent))+'}$'

def main():
    original_regions=pd.read_csv(HERE/'results/instrument_regions.csv')
    refined=HERE/'results/final_instrument_regions.csv'
    regions=pd.read_csv(refined) if refined.exists() else original_regions
    grid=pd.read_csv(HERE/'results/mechanism_grid.csv')
    traces=pd.read_csv(HERE/'results/saturation_paths.csv')
    completion=json.loads((HERE/'results/completion.json').read_text())
    overall_bellman_error=max(completion['maximum_bellman_forward_error'],
                             float(original_regions.fine_bellman_forward_error.max()),
                             float(regions.fine_bellman_forward_error.max()))
    assert len(regions)==135 and len(grid)==540
    counts=[]
    for name in ORDER:
        g=regions.query('configuration==@name')
        counts.append({'configuration':name,'stock_cap':int(g.stock_cap.iloc[0]),
                       'initial_stock':int(g.initial_stock.iloc[0]),
                       'states':int(grid.query('configuration==@name').state_count.iloc[0]),
                       'combinations':len(g),'confirmed_reversals':int(g.matching_reversal_confirmed.sum()),
                       'unresolved_signs':int((~g.prompt_sign_resolved).sum()),
                       'largest_bracket_width':float(g.prompt_bracket_width.max())})
    pd.DataFrame(counts).to_csv(HERE/'results/stock_summary.csv',index=False,float_format='%.15g')
    examples=regions.query('delivery==.8 and invalidation==.22 and terminal_weight==0').copy()
    examples['configuration']=pd.Categorical(examples.configuration,categories=ORDER,ordered=True)
    examples=examples.sort_values('configuration')
    examples.to_csv(HERE/'results/representative_comparisons.csv',index=False,float_format='%.15g')
    selected=traces.query('invalidation==.08 and family=="matching_only" and settlement=="prompt"')
    selected.to_csv(HERE/'results/nominal_saturation_summary.csv',index=False,float_format='%.15g')
    # One common scale across the enlarged-ceiling panels.
    enlarged=regions.query('configuration=="cap3_start1"')
    bound=max(abs(enlarged.locked_matching_minus_direct).max(),
              abs(enlarged.prompt_matching_minus_direct_lower).max())
    bound=float(np.ceil(bound*100)/100)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,
                         'axes.spines.top':False,'axes.spines.right':False,
                         'pdf.fonttype':42,'ps.fonttype':42})
    fig,axes=plt.subplots(2,3,figsize=(8.3,5.4),layout='constrained',sharex=True,sharey=True)
    for i,rule in enumerate(('locked','prompt')):
        col='locked_matching_minus_direct' if rule=='locked' else 'prompt_matching_minus_direct_lower'
        for j,eta in enumerate((0.,.5,2.)):
            g=enlarged.query('terminal_weight==@eta')
            matrix=g.pivot(index='invalidation',columns='delivery',values=col).sort_index()
            ax=axes[i,j];im=ax.imshow(matrix.to_numpy(),vmin=-bound,vmax=bound,cmap='RdBu',aspect='auto')
            ax.set_xticks(np.arange(len(matrix.columns)),[f'{x:g}' for x in matrix.columns])
            ax.set_yticks(np.arange(len(matrix.index)),[f'{x:g}' for x in matrix.index])
            for yi in range(len(matrix.index)):
                for xi in range(len(matrix.columns)):
                    value=matrix.iloc[yi,xi]
                    ax.text(xi,yi,f'{value:+.3f}',ha='center',va='center',fontsize=8.5,
                            color='white' if abs(value)>.55*bound else 'black')
            if i==0:ax.set_title(r'$\eta='+f'{eta:g}'+r'$')
            if j==0:ax.set_ylabel(('Locked' if rule=='locked' else 'Prompt lower bound')+'\nInvalidation probability')
            if i==1:ax.set_xlabel('Delivery coefficient')
    cbar=fig.colorbar(im,ax=axes,shrink=.88,pad=.02)
    cbar.set_label('Matching minus direct objective')
    fig.savefig(HERE/'CMS_Stock_Headroom.pdf')
    fig.savefig(HERE/'CMS_Stock_Headroom.png',dpi=180)
    plt.close(fig)
    rows='\n'.join(f'{LABELS[a["configuration"]]} & {a["states"]} & {a["confirmed_reversals"]}/45 & {a["unresolved_signs"]}\\\\' for a in counts)
    exrows='\n'.join(f'{LABELS[a.configuration]} & {a.locked_matching_minus_direct:.6f} & [{a.prompt_matching_minus_direct_lower:.6f}, {a.prompt_matching_minus_direct_upper:.6f}]\\\\' for a in examples.itertuples())
    cap3=counts[1];zero=counts[2]
    # Fixed-period diagnostics make headroom visible instead of inferring it
    # from the number of intervention slots.
    sat={name:{int(r.period):float(r.mean_saturated_fraction_after) for r in selected.query('configuration==@name').itertuples()} for name in ORDER}
    text=r'''\subsection{Engineering headroom and instrument reversals}
\label{sec:stock-headroom}

The baseline initial condition permits one successful engineering increment
per cohort. A sensitivity model increases the ceiling to $\bar x=3$ while
retaining $x_{i0}=v_{i0}=1$, allowing two successful increments. A separate
check keeps $\bar x=2$ and starts both stocks at zero. The contribution
function $\theta_i=0.45/(1+0.5x_i)$, six-period horizon, one intervention
per period, budget 2.4 and grant terms remain fixed. Service and terminal
engineering stock are divided by $\bar x$; this common positive scaling
cannot change policy rankings within a configuration. Absolute objective
levels across configurations have different initial normalised service.

\begin{table}[htbp]
\centering
\begin{tabular}{@{}lrrr@{}}
\toprule
Stock configuration & Physical states & Reversals & Unresolved signs\\
\midrule
'''+rows+r'''
\bottomrule
\end{tabular}
\caption{Settlement-induced instrument reversals across the same 45 delivery,
invalidation and terminal-value combinations. A reversal requires locked
matching to be inferior to direct grants and the prompt matching lower
bound to exceed direct grants. Signs use continuous-finance brackets at
cash mesh 0.01, with finer meshes for initially unresolved contrasts.}
\label{tab:stock-headroom}
\end{table}

'''+f'''The enlarged-ceiling design contains {cap3['states']:,} physical and exposure
states and retains {cap3['confirmed_reversals']} confirmed reversals. The zero-stock
check retains {zero['confirmed_reversals']}. The corresponding unresolved-sign
counts are {cap3['unresolved_signs']} and {zero['unresolved_signs']}.
These are counts within the experimental grid, rather than probabilities.
The reversals therefore persist when each cohort can receive two successful
deliveries, although their parameter region changes.

'''+r'''\begin{table}[htbp]
\centering
\begin{tabular}{@{}lrr@{}}
\toprule
Stock configuration & Locked difference & Prompt difference bracket\\
\midrule
'''+exrows+r'''
\bottomrule
\end{tabular}
\caption{Matching-minus-direct value at the fixed comparison point
$\lambda=0.8$, $p_Z=0.22$ and $\eta=0$. Each difference compares instruments
within a common stock configuration and objective.}
\label{tab:stock-example}
\end{table}

'''+f'''Exact occupancy propagation also measures saturation directly. Under nominal
mechanics, prompt matching and $\\eta=0$, using the policy optimised on the
0.04 cash mesh, the expected fraction of cohorts at
the ceiling after period three is {sat['cap2_start1'][3]:.4f} in the baseline,
{sat['cap3_start1'][3]:.4f} with the larger ceiling, and {sat['cap2_start0'][3]:.4f}
with zero initial stock. Their period-six fractions are
{sat['cap2_start1'][6]:.4f}, {sat['cap3_start1'][6]:.4f} and {sat['cap2_start0'][6]:.4f}.
Saturation limits further capital opportunities but does not itself revoke
qualification. Late service also depends on invalidation, review allocation
and available resources. Moreover, a single successful increment can require
several unsuccessful funded attempts, so comparing the maximum number of
deliveries with total intervention slots does not establish saturation.

The generalised implementation reproduces all baseline transition and payoff
arrays and 18 complete policies exactly. Independent forward propagation
checks every coarse optimisation and each refined lower value. Across this
extension, the largest Bellman--forward discrepancy is
{tex_sci(overall_bellman_error)}, and the largest financial
account discrepancy is {tex_sci(completion['maximum_account_error'])} resource units.
'''
    (HERE/'cms_stock_results.tex').write_text(text)
    summary={'counts':counts,'representative_comparisons':examples.to_dict(orient='records'),
             'nominal_prompt_saturation':sat,'normalisation':'within-model common positive scaling',
             'maximum_bellman_forward_error_including_refinements':overall_bellman_error,
             'numerical_brackets':'Analytic bounds evaluated using float64 sums, not interval arithmetic'}
    (HERE/'results/publication_summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
