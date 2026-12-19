"""Exhaustive audit of universal public/financing priority alignment."""
import itertools
import json
from pathlib import Path


def alignment_condition(v, k):
    n = len(v)
    if k >= n:
        return True
    return (min(v[:k]) >= v[k]
            and all(v[j] >= v[j+1] for j in range(k, n-1)))


def gap(v, k, subset):
    public = sum(v[i] for i in subset[:k])
    financing = sum(sorted((v[i] for i in subset), reverse=True)[:k])
    return financing - public


def run_family(vectors, n):
    subsets = [tuple(i for i, bit in enumerate(z) if bit)
               for z in itertools.product((0, 1), repeat=n)]
    profiles = 0
    state_checks = 0
    witness_checks = 0
    for v in vectors:
        profiles += 1
        passing_capacities = []
        for k in range(1, n):
            gaps = [gap(v, k, s) for s in subsets]
            state_checks += len(subsets)
            assert min(gaps) >= 0
            observed = max(gaps) == 0
            condition = alignment_condition(v, k)
            assert observed == condition
            # Uniform positive state probabilities give strict expected gap iff misaligned.
            assert (sum(gaps) == 0) == condition
            if condition:
                passing_capacities.append(k)
            else:
                i, j = next((i, j) for j in range(k, n) for i in range(j)
                            if v[i] < v[j])
                earlier = [a for a in range(j) if a != i][:k-1]
                witness = tuple(sorted([i, j, *earlier]))
                assert len(witness) == k + 1
                assert gap(v, k, witness) >= v[j]-v[i] > 0
                witness_checks += 1
        passing_capacities.append(n)
        second_indices = [j+1 for j in range(n) for i in range(j) if v[i] < v[j]]
        formula = max(second_indices, default=1)
        assert min(passing_capacities) == formula
    return {"profiles": profiles, "statewise_comparisons": state_checks,
            "strict_witness_checks": witness_checks,
            "minimum_capacity_checks": profiles}


def main():
    n = 6
    result = {
        "scope": "Fixed global public priority; nonnegative finance scores; every binary invalidation set",
        "n": n, "capacities": list(range(1, n)), "subsets_per_capacity": 2**n,
        "all_distinct_finance_permutations": run_family(itertools.permutations(range(1, n+1)), n),
        "zero_and_tied_finance_scores": run_family(itertools.product(range(3), repeat=n), n),
    }
    Path(__file__).with_suffix('.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
