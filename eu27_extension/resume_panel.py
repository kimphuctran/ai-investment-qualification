"""Resume missing validation cells without changing the frozen protocol/selection.

An interrupted execution leaves completed cell files intact. Reproduction from
scratch uses run_panel.py --run; this utility evaluates only absent cells.
"""
import argparse
import json
from pathlib import Path
import run_panel as run

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    spec = json.loads((run.HERE/'protocol.json').read_text())
    for name, digest in spec['source_hashes'].items():
        assert run.sha(run.HERE/name) == digest, name
    assert (run.HERE/'results/selection_decision.json').exists()
    tasks = []
    for scenario in run.model.environments(run.model.load_config()):
        for p in run.model.programmes():
            ident = f'{scenario}__{p.id}__eta0__nominal__rollout'
            base = run.HERE/'results/validation'/ident
            if not base.with_suffix('.npz').exists() or not base.with_suffix('.json').exists():
                tasks.append(('validation', scenario, p.id, 0., False, 'rollout', 4096, 1))
    print(json.dumps({'missing_validation_cells': len(tasks)}), flush=True)
    run.batch(tasks, args.workers)

if __name__ == '__main__':
    main()
