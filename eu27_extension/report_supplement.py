"""Generate the detailed EU27 supplementary tables from retained report CSVs.

Writes reports/CMS_EU27_Results.tex, independently of a manuscript directory.
"""
from pathlib import Path
import csv
import json

HERE=Path(__file__).parent
R=HERE/'reports'

def rows(name):
    with (R/name).open() as f:return list(csv.DictReader(f))

def programme(p):
    a,sett,cost=p.split('_')
    name='Direct' if a=='D' else {'locked':'Matching, locked','lag1':'Matching, delayed','immediate':'Matching, prompt'}[sett]
    return name, float(cost[1:])*.4

def f(x,d=4):return f'{float(x):.{d}f}'

def table(header,body,caption,label,columns):
    return ('\\begin{table}[htbp]\n\\centering\n\\small\n'
            +'\\begin{tabular}{@{}'+columns+'@{}}\n\\toprule\n'+header+'\\\\\n\\midrule\n'
            +'\n'.join(' & '.join(r)+'\\\\' for r in body)+'\n\\bottomrule\n\\end{tabular}\n'
            +'\\caption{'+caption+'}\n\\label{'+label+'}\n\\end{table}\n\n')

def main():
    vals=rows('programme_values_regret.csv')
    cert=json.loads((R/'regret_certificate.json').read_text())
    text=r'''\section{EU27 programme results}
\label{supp:eu27-results}

All means in this section evaluate the fixed programmes under the specified
mechanisms. The main panel uses 4,096 independent worlds per cell. Selection
preceded that evaluation and used a separate set of 256 worlds per cell.
Programme prices below are resource units; a price of zero means no extra
review slots, while each positive price purchases three review-only slots.
The gross appropriation is 21.6 in every case. All main-panel programmes plan
with the nominal law and observe their realised states and financial accounts.

\subsection{Full programme family and financial outcomes}

'''
    body=[]
    for a in vals:
        name,cost=programme(a['programme'])
        body.append([name,f(cost,1),*[f(a[e]) for e in ('nominal','more_resets','lower_delivery','joint_adverse')]])
    text+=table(r'Programme & Price & Nominal & More loss & Slow delivery & Joint adverse',body,
                'Independent mean qualified service for all sixteen programmes. More loss denotes increased qualification invalidation. All comparisons use the same nine-period objective.',
                'tab:supp-full-programmes','lrrrrr')
    body=[]
    for a in vals:
        name,cost=programme(a['programme'])
        body.append([name,f(cost,1),f(a['point_max_regret']),f(a['simultaneous_regret_lower']),f(a['simultaneous_regret_upper'])])
    text+=table(r'Programme & Price & Estimated regret & Lower & Upper',body,
                r'Maximum regret relative to the sixteen-programme family across the four environments. Lower and upper endpoints have joint coverage of at least 95\% under the stated independent-world design and bounded returns. The selected programme is prompt matching at zero capacity price.',
                'tab:supp-regret','lrrrr')
    text+=r'''The selected programme's estimated maximum regret is 0.006330. Its simultaneous
regret interval is $[0,0.119002]$. The same upper value bounds its excess
worst regret above the best of the sixteen programmes because the lower
bound for the family's optimal regret is zero. The empirical Bernstein
calculation uses 480 unordered pair--environment contrasts, 960 tails,
$\log(38400)=10.555813$, and individual return support $[0.5,8.5]$.
The additive component of each radius is 0.096235. These are simulation
uncertainty bounds for the fixed family, rather than a bound on the unknown
optimal EU27 controller or on unestimated population effects.

'''
    body=[]
    for a in rows('programme_accounts.csv'):
        if a['scenario']!='nominal':continue
        name,cost=programme(a['programme'])
        body.append([name,f(cost,1),f(a['paid']),f(a['free_budget']),f(a['blocked']),f(a['effort']),f(a['reviews'],2)])
    text+=table(r'Programme & Price & Paid & Free & Blocked & Effort & Reviews',body,
                'Nominal mean financial and operational accounts. Paid includes an upfront capacity purchase when applicable. Paid, free and blocked resources sum to 21.6, up to numerical precision. Effort sums beneficiary contributions across cohorts and periods.',
                'tab:supp-accounts','lrrrrrr')
    text+=r'''The complete financial panel for all four environments, the 480 paired
contrasts and all capacity-price differences are retained as CSV files in
Online Resource~2. Every retained path satisfies the account identity within
an absolute tolerance of $10^{-10}$ resource units. Across 309,248 paths
in 188 selection, validation and diagnostic files, the maximum absolute
final-account discrepancy is $7.11\times10^{-15}$. An independent replay
checks every actual and planning transition in 24 selected chunks,
covering 1,536 actual trajectories and 2,225,664 world transitions. All
replayed output arrays equal the retained arrays; the largest local
account discrepancy is $3.56\times10^{-15}$ and the largest cumulative
actual-path discrepancy is $5.69\times10^{-15}$ resource units.

\FloatBarrier
\subsection{Planning specification and terminal credit}

The following panels use separate seeds and 512 worlds per cell. Their
outcomes do not alter the programme selected in the main experiment.
The index and rollout programmes share the same feasibility conditions.
The informed rollout receives the actual transition and contribution
parameters, while nominal rollout retains the nominal planning law.

'''
    body=[]
    enames={'nominal':'Nominal','more_resets':'More loss','joint_adverse':'Joint adverse'}
    for a in rows('specification_controls.csv'):
        name,_=programme(a['programme'])
        body.append([enames[a['scenario']],name,f(a['index_value']),f(a['nominal_rollout_value']),f(a['informed_rollout_value'])])
    text+=table(r'Actual environment & Programme & Index & Nominal rollout & Informed rollout',body,
                'Mean service under alternative planning and dispatch rules. Informed and nominal rollout coincide when the actual environment is nominal. The full paired differences and standard errors are retained in the replication archive.',
                'tab:supp-model-controls','llrrr')
    for env in ('nominal','joint_adverse'):
        body=[]
        for a in rows('terminal_values.csv'):
            if a['scenario']!=env:continue
            name,cost=programme(a['programme'])
            body.append([name,f(cost,1),f(a['terminal_weight'],1),f(a['qualified_service']),f(a['salvage']),f(a['objective']),f(a['paid'])])
        text+=table(r'Programme & Price & $\eta$ & Service & Credit & Objective & Paid',body,
                    enames[env]+' terminal-value panel. Credit is the terminal coefficient times weighted retained engineering stock; objective equals service plus credit. Comparisons of policy value hold the terminal coefficient fixed.',
                    'tab:supp-terminal-'+env,'lrrrrrr')
    text+=r'''\FloatBarrier
\subsection{All-country service comparison}

Table~\ref{tab:supp-country-service} compares direct grants with the selected
promptly settled matching programme, without a capacity purchase. Country
service is the unweighted sum of that cohort's qualified service over the
nine rounds. Countries begin with identical stocks and programme scale;
their exposure weights differ. The table reports conditional cohort
outcomes and does not estimate country-specific returns to expenditure.

'''
    countries={'AT':'Austria','BE':'Belgium','BG':'Bulgaria','CY':'Cyprus','CZ':'Czechia','DE':'Germany','DK':'Denmark','EE':'Estonia','EL':'Greece','ES':'Spain','FI':'Finland','FR':'France','HR':'Croatia','HU':'Hungary','IE':'Ireland','IT':'Italy','LT':'Lithuania','LU':'Luxembourg','LV':'Latvia','MT':'Malta','NL':'Netherlands','PL':'Poland','PT':'Portugal','RO':'Romania','SE':'Sweden','SI':'Slovenia','SK':'Slovakia'}
    cmap={(a['scenario'],a['programme'],a['country']):a for a in rows('country_service.csv')}
    body=[]
    for code,name in sorted(countries.items(),key=lambda t:t[1]):
        body.append([name,*[f(cmap[e,p,code]['mean_service']) for e in ('nominal','joint_adverse') for p in ('D_locked_c0','M_immediate_c0')]])
    text+=table(r'Country & Nominal direct & Nominal prompt & Adverse direct & Adverse prompt',body,
                r'Mean cumulative qualified service for every EU27 cohort, based on 4,096 paired evaluation worlds. Corresponding Monte Carlo standard errors and all other programmes and environments are supplied in country\_service.csv.',
                'tab:supp-country-service','lrrrr')
    text+=r'''All sixteen programmes' period-specific means and standard errors are
provided in \texttt{service\_paths.csv}, for each of the four environments.
The main article displays selected nominal and adverse paths to separate
cumulative performance from service at the end of the horizon. No simulated
period is assigned an empirical calendar date.
\FloatBarrier
'''
    (R/'CMS_EU27_Results.tex').write_text(text)
    print(R/'CMS_EU27_Results.tex')

if __name__=='__main__':main()
