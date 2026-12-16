"""Fixed-design programme comparison with separate selection and validation.

Run with --prepare, then --run. Inputs and sources are hashed before sampling.
All environment draws are paired across programmes within a scenario and stage.
"""
from __future__ import annotations
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path
import argparse
import hashlib
import json
import sys
import time
import numpy as np
import contract_model as model

HERE = Path(__file__).parent
CHUNK = 64
STAGES = {"selection": 256, "validation": 4096}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def design():
    base = model.load_config()
    return {
        "title": "Programme choice with contingent commitments and revocable qualification",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "base_configuration": asdict(base),
        "programmes": [asdict(x) for x in model.programmes()],
        "environments": {k: asdict(v) for k, v in model.environments(base).items()},
        "horizon_interpretation": "Nine decision rounds; no fitted annual transition rate",
        "terminal_eta_main": 0,
        "comparison_objective": "Expected sum of exposure-weighted currently qualified service",
        "programme_cost": "Upfront payment and reserve deduction; additional slots are review-only",
        "settlement": {"locked": "Unused liability remains blocked throughout the horizon",
                       "immediate": "Unused liability released at period end, available next round",
                       "lag1": "Released after one additional round, available two rounds after award"},
        "financial_state": "Free budget plus blocked unused commitments plus cumulative cash equals gross budget",
        "policy_family": "16 predefined programmes; four direct-only and twelve mandatory-matching designs",
        "dispatcher": {"paths": 8, "menu": list(model.VARIANTS),
                       "continuation": "Feasible ratio index; every transition solves contribution equilibrium",
                       "terminal_eta0": "Exact equal-cost review allocation",
                       "terminal_eta_positive": "Exact expected value of each candidate final portfolio; maximisation restricted to menu",
                       "planner_mechanics": "Nominal in main panel; observes current engineering, qualification, budget and settlement queue"},
        "sample_sizes": STAGES,
        "chunk_size": CHUNK,
        "seeds": {"actual": "863100000 + 100000*stage_index + 1000*scenario_index",
                  "planning": "864100000 + 100000*stage_index + 1000*scenario_index + chunk_index",
                  "stage_index": "selection=0, validation=1; robustness controls=2, terminal panel=3"},
        "selection_rule": "Minimum maximum estimated regret across four environments, relative to the 16 programmes; first listed programme breaks numerical ties",
        "validation_rule": "Freeze selection before inspecting validation outcomes; report all 16 programmes and paired finite-sample confidence bands",
        "uncertainty_scope": "Four explicit transition laws; no probability on those laws and no continuum worst-case claim",
        "diagnostic_panels": {
            "specification_controls": "Four zero-capacity-fee programmes, three environments, nominal index / nominal rollout / informed rollout; 512 independent paired worlds per cell",
            "terminal_values": "Direct and promptly settled matching with no capacity purchase or six-tick capacity purchase; nominal and joint-adverse environments; eta=0,0.5,2; 512 independent paired worlds per cell"},
        "source_hashes": {name: sha(HERE/name) for name in ("contract_model.py", "fund_core.py", "run_panel.py")},
        "input_hash": sha(HERE/"inputs/eu27_exposure_inputs.json"),
        "python": sys.version,
        "numpy": np.__version__,
    }


def run_condition(task):
    stage, scenario, programme_id, eta, informed, mode, n, stage_index = task
    base = model.load_config()
    envs = model.environments(base)
    scenario_index = list(envs).index(scenario)
    cfg = envs[scenario]
    programme = next(x for x in model.programmes() if x.id == programme_id)
    bank = model.core.worlds(np.random.default_rng(863100000+100000*stage_index+1000*scenario_index), n, base)
    result = {}
    runtime = 0.0
    for k, start in enumerate(range(0, n, CHUNK)):
        world = bank.subset(slice(start, min(start+CHUNK, n)))
        part = model.simulate(cfg, programme, eta, world,
                             864100000+100000*stage_index+1000*scenario_index+k,
                             paths=8, planner_cfg=cfg if informed else base, mode=mode)
        runtime += part.pop("runtime_seconds")
        for key, value in part.items():
            result.setdefault(key, []).append(value)
    result = {k: np.concatenate(v, axis=1 if k=="trajectory" else 0) for k,v in result.items()}
    ident = f"{scenario}__{programme_id}__eta{eta:g}__{'informed' if informed else 'nominal'}__{mode}"
    dest = HERE/"results"/stage
    dest.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dest/(ident+".npz"), **result)
    summary = {"id": ident, "stage": stage, "scenario": scenario, "programme": programme_id,
               "eta": eta, "informed": informed, "mode": mode, "n": n,
               "runtime_seconds": runtime,
               **{k: float(v.mean()) for k,v in result.items() if v.ndim==1}}
    (dest/(ident+".json")).write_text(json.dumps(summary, indent=2)+"\n")
    return summary


def batch(tasks, workers):
    start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(run_condition, task): task for task in tasks}
        for completed, future in enumerate(as_completed(futures), 1):
            item = future.result()
            print(json.dumps({"completed": completed, "total": len(tasks),
                              "id": item["id"], "mean": item["objective"],
                              "elapsed_seconds": time.perf_counter()-start}), flush=True)


def freeze_selection():
    ids = [p.id for p in model.programmes()]
    scenarios = list(model.environments(model.load_config()))
    values = np.empty((len(ids),len(scenarios)))
    for i, ident in enumerate(ids):
        for j, scenario in enumerate(scenarios):
            f = HERE/"results/selection"/f"{scenario}__{ident}__eta0__nominal__rollout.json"
            values[i,j] = json.loads(f.read_text())["objective"]
    regret = values.max(axis=0)[None, :]-values
    worst = regret.max(axis=1)
    chosen = int(np.argmin(worst))
    nominal = int(np.argmax(values[:,0]))
    out = {"selected_programme": ids[chosen], "nominal_winner": ids[nominal],
           "worst_estimated_regret": float(worst[chosen]), "programme_order": ids,
           "scenario_order": scenarios, "means": values.tolist(), "regrets": regret.tolist(),
           "frozen_utc": datetime.now(timezone.utc).isoformat(),
           "scope": "Selection sample only; benchmark is the predefined finite programme family"}
    (HERE/"results/selection_decision.json").write_text(json.dumps(out,indent=2)+"\n")
    print(json.dumps({"selection_frozen": out["selected_programme"],
                      "nominal_winner": out["nominal_winner"]}),flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--controls", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    protocol = HERE/"protocol.json"
    if args.prepare:
        if protocol.exists():
            raise RuntimeError("Protocol already exists; preserve the design record")
        protocol.write_text(json.dumps(design(),indent=2)+"\n")
        print("Protocol saved", flush=True)
    if args.run or args.controls:
        spec = json.loads(protocol.read_text())
        for name, digest in spec["source_hashes"].items():
            assert sha(HERE/name)==digest, f"Source changed: {name}"
    scenarios = list(model.environments(model.load_config()))
    if args.run:
        for stage_index, (stage, n) in enumerate(STAGES.items()):
            tasks = [(stage, scenario, p.id, 0.0, False, "rollout", n, stage_index)
                     for scenario in scenarios for p in model.programmes()]
            batch(tasks, args.workers)
            if stage=="selection":
                freeze_selection()
    if args.controls:
        # Predetermined diagnostic panels, outside the programme-selection family.
        controls = ["D_locked_c0", "M_locked_c0", "M_lag1_c0", "M_immediate_c0"]
        tasks = [("specification_controls", scenario, p, 0.0, informed, mode, 512, 2)
                 for scenario in ("nominal", "more_resets", "joint_adverse")
                 for p in controls for informed,mode in ((False,"index"),(False,"rollout"),(True,"rollout"))]
        tasks += [("terminal_values", scenario, p, eta, False, "rollout", 512, 3)
                  for scenario in ("nominal", "joint_adverse")
                  for p in ("D_locked_c0", "M_immediate_c0", "D_locked_c6", "M_immediate_c6")
                  for eta in (0.0,0.5,2.0)]
        batch(tasks,args.workers)


if __name__=="__main__":
    main()
