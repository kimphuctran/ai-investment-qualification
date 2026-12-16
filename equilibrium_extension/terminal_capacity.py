"""Exact terminal recovery example; enumerate every feasible review subset."""
from fractions import Fraction
from itertools import combinations
from pathlib import Path
import csv
import json

HERE = Path(__file__).parent
WEIGHTS = (0.18447864730110555, 0.36678950791242143, 0.448731844786473)
B = Fraction('1.2')
G = Fraction('0.4')


def terminal_value(slots, budget):
    options = []
    for count in range(min(slots, len(WEIGHTS)) + 1):
        if count * G <= budget:
            for subset in combinations(range(len(WEIGHTS)), count):
                options.append((sum(WEIGHTS[i] for i in subset), subset))
    return max(options)


def main():
    base, _ = terminal_value(1, B)
    rows = []
    for price in ('0', '0.4', '0.8', '1.2'):
        fee = Fraction(price)
        value, reviewed = terminal_value(2, B - fee)
        difference = value - base
        expected = (sorted(WEIGHTS, reverse=True)[1] if fee <= B - 2*G
                    else 0.0 if fee <= B-G else -base)
        assert abs(difference - expected) < 1e-14
        rows.append(dict(fee=float(fee), operating_budget=float(B-fee),
                         base_value=base, expanded_value=value,
                         net_value=difference, reviews=len(reviewed)))
    with (HERE/'terminal_capacity.csv').open('w', newline='') as stream:
        writer=csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader(); writer.writerows(rows)
    (HERE/'terminal_capacity.json').write_text(json.dumps({
        'conditions': 'Final service period; x=(2,2,2), v=(0,0,0), fixed weights; K=1, one additional review-only slot; B=1.2, review cost=0.4; terminal engineering credit cancels.',
        'weights': WEIGHTS, 'method': 'Enumeration of all review subsets with rational cost comparisons.',
        'rows': rows, 'status': 'passed'}, indent=2)+'\n')
    print(json.dumps(rows, indent=2))


if __name__ == '__main__':
    main()
