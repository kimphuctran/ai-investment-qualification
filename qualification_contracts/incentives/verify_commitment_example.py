"""Exact small economic example: enforceable review priority versus discretion.

All parameters are constructed; no empirical programme claim is made.
"""
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import json
from scipy.optimize import linprog

OUT=Path(__file__).parent
q=F(1,2)
R=(F(1),F(3)); I=R; w=(F(2),F(1)); grant_budget=F(1)

# Any discretionary entry outcome has joint probabilities p00,p10,p01,p11.
# Project 2 participation and g2<=1 require p11 <= 2*p01.
# This is a relaxation allowing arbitrary entry correlation, not only Nash mixing.
value=(0.,2.,1.,2.5)
lp=linprog([-x for x in value],A_ub=[[0.,0.,-2.,1.]],b_ub=[0.],
           A_eq=[[1.,1.,1.,1.]],b_eq=[1.],bounds=(0.,1.),method='highs')
assert lp.success
assert abs(-lp.fun-2.)<1e-12

examples=[]
for eps in [F(0),F(1,100),F(1,20),F(1,10),F(1,5),F(249,1000)]:
    p=F(1,2)-2*eps # Project 1 priority conditional on common qualification loss.
    grants=(F(1,4)+2*eps,F(3,4)-2*eps)
    qual=(F(1,2)+q*p,F(1,2)+q*(1-p))
    profits=tuple(grants[i]+R[i]*qual[i]-I[i] for i in range(2))
    service=sum(w[i]*qual[i] for i in range(2))
    assert sum(grants)==grant_budget
    assert all(0<=grants[i]<=I[i] for i in range(2))
    assert 0<=p<=1
    assert profits==(eps,eps)
    assert service==F(9,4)-eps
    if eps>0:
        assert service>2
        # When the rival declines, the invested project is always operational.
        assert all(grants[i]>0 for i in range(2))
        assert all(min(profits[i],grants[i])>0 for i in range(2))
    examples.append({'epsilon':str(eps),'priority_probability_1':str(p),
                     'grants':[str(x) for x in grants],
                     'qualified_probabilities':[str(x) for x in qual],
                     'private_surpluses':[str(x) for x in profits],
                     'public_service':str(service)})

# Partial enforcement: honours private-financing priority with probability rho;
# otherwise uses discretionary public-service priority. The minimum aggregate
# grant equals 3/2-rho. Positive eps for both adds 2eps.
rho_checks=[]
for j in range(11):
    rho=F(j,10)
    qual=(1-q*rho,F(1,2)+q*rho)
    grants=tuple(I[i]-R[i]*qual[i] for i in range(2))
    assert sum(grants)==F(3,2)-rho
    rho_checks.append({'rho':str(rho),'minimum_grant':str(sum(grants))})
rho=F(3,5);eps=F(1,20)
qual=(1-q*rho,F(1,2)+q*rho)
grants=tuple(I[i]-R[i]*qual[i]+eps for i in range(2))
assert grants==(F(7,20),F(13,20))
assert sum(grants)==1

result={'scope':'constructed exact two-project example; fixed grant envelope after prepaid capacity',
        'parameters':{'q':'1/2','I':['1','3'],'R':['1','3'],'w':['2','1'],
                      'K':1,'review_success':['1','1'],'grant_budget':'1'},
        'discretionary_entry_relaxation_LP':{'maximum_public_service':float(-lp.fun),
               'one_optimal_joint_entry_distribution':lp.x.tolist()},
        'strict_commitment_examples':examples,
        'partial_enforcement_checks':rho_checks,
        'strict_enforcement_example':{'epsilon':'1/20','rho':'3/5',
                                      'grants':['7/20','13/20'],'public_service':'11/5'},
        'verification':'Fraction arithmetic for formulas and participation; independent small LP for discretionary upper bound'}
(OUT/'commitment_example_verification.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
