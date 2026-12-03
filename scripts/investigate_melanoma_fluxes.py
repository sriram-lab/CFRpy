"""Diagnose frozen CFRpy solutions; never changes production solver defaults."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import time

import scipy.optimize  # Load before other numerical libraries on Great Lakes.
import numpy as np
import pandas as pd


def write_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def canonical_lift(flux, implementation, on, off, pfba, activity_tolerance=1e-7):
    """Minimal auxiliaries, with explicit threshold tolerance audited in constraints."""
    flux = np.asarray(flux)
    positive = (flux[on] >= .001 - activity_tolerance).astype(float)
    negative = (flux[on] <= -.001 + activity_tolerance).astype(float)
    if implementation == 'upstream':
        binary = np.column_stack([positive, negative]).ravel()
        penalty = [np.column_stack([np.maximum(-flux[ix], 0),
                                   np.maximum(flux[ix], 0)]).ravel() for ix in (off, pfba)]
        return np.concatenate([flux, binary, *penalty])
    if implementation == 'rebuild':
        return np.concatenate([flux, positive, negative, np.abs(flux[off]), np.abs(flux[pfba])])
    raise ValueError(implementation)


def violations(matrix, x, senses, rhs, lb, ub):
    residual = np.asarray(matrix @ x).ravel() - rhs
    violation = np.where(senses == '<', residual,
                         np.where(senses == '>', -residual, np.abs(residual)))
    return dict(constraint_violation=float(max(0., np.max(violation, initial=0))),
                bound_violation=float(max(0., np.max(lb-x, initial=0), np.max(x-ub, initial=0))))


def formulation_data(problem):
    problem.update()
    variables, constraints = problem.getVars(), problem.getConstrs()
    return dict(matrix=problem.getA(), senses=np.array(problem.getAttr('Sense', constraints)),
        rhs=np.array(problem.getAttr('RHS', constraints)), lb=np.array(problem.getAttr('LB', variables)),
        ub=np.array(problem.getAttr('UB', variables)), coefficients=np.array(problem.getAttr('Obj', variables)),
        vtypes=np.array(problem.getAttr('VType', variables)))


def lift_audit(problem, flux, implementation, on, off, pfba):
    lifted = canonical_lift(flux, implementation, on, off, pfba)
    data = formulation_data(problem)
    assert len(lifted) == len(data['lb'])
    return dict(**violations(data['matrix'], lifted, data['senses'], data['rhs'], data['lb'], data['ub']),
                canonical_score=float(data['coefficients'] @ lifted + problem.ObjCon))


def solution_record(problem, scale, n, original_c, on, off, pfba, ids, key):
    record = dict(key=key, status=int(problem.Status), runtime=float(problem.Runtime),
        scale=scale, solution_count=int(problem.SolCount),
        feasibility_tolerance=float(problem.Params.FeasibilityTol),
        optimality_tolerance=float(problem.Params.OptimalityTol),
        integrality_tolerance=float(problem.Params.IntFeasTol),
        mip_gap_absolute=float(problem.Params.MIPGapAbs))
    if not problem.SolCount:
        return record, None
    x = np.array(problem.getAttr('X'))
    v = x[:n]
    coef = np.array(problem.getAttr('Obj')) / scale
    binary = np.array(problem.getAttr('VType')) == 'B'
    off_var = np.isclose(coef, -.01, rtol=0, atol=1e-12)
    pfba_var = np.isclose(coef, -1e-6, rtol=0, atol=1e-15)
    # Restrict coefficient classifications to auxiliary variables.
    off_var[:n] = False
    pfba_var[:n] = False
    record.update(objective=float(problem.ObjVal / scale), bound=float(problem.ObjBound / scale),
        mip_gap=float(problem.MIPGap), original_objective=float(original_c @ v),
        activity_reward=float(coef[binary] @ x[binary]),
        binary_count=float(x[binary].sum()),
        off_penalty_native=float(-coef[off_var] @ x[off_var]),
        pfba_penalty_native=float(-coef[pfba_var] @ x[pfba_var]),
        off_penalty_from_flux=float(.01*np.abs(v[off]).sum()),
        pfba_penalty_from_flux=float(1e-6*np.abs(v[pfba]).sum()),
        activity_count_from_flux=int((np.abs(v[on]) >= .001-1e-7).sum()),
        constraint_violation=float(problem.ConstrVio), bound_violation=float(problem.BoundVio),
        integrality_violation=float(problem.IntVio),
        exchanges={name:float(v[ids.index(name)]) for name in
                   ['EX_o2_e', 'EX_h2o_e', 'EX_h_e', 'EX_glc_e', 'EX_oxa_e']})
    return record, v


def load_frozen(run):
    spec = importlib.util.spec_from_file_location('frozen_benchmark', run/'source/benchmark_melanoma.py')
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)
    return bench, bench.load_apis(run)


def strict_parameters(problem, scale=1.):
    problem.Params.FeasibilityTol = 1e-9
    problem.Params.OptimalityTol = 1e-9
    problem.Params.IntFeasTol = 1e-9
    problem.Params.MIPGap = 0
    problem.Params.MIPGapAbs = 1e-10 * scale
    problem.Params.TimeLimit = 60


def investigate(run, out):
    import cobra
    import gurobipy as gp
    from cobra.util.array import create_stoichiometric_matrix
    if out.exists():
        raise FileExistsError(out)
    for name in ['source', 'vectors', 'models']:
        (out/name).mkdir(parents=True, exist_ok=True)
    for path in [Path(__file__), Path('scripts/hpc/investigate_melanoma_fluxes.sbat'),
                 Path('tests/test_flux_investigation.py')]:
        shutil.copy2(path, out/'source'/path.name)
    manifest = json.loads((run/'manifest.json').read_text())
    for category in ['input_hashes', 'source_hashes']:
        for path, checksum in manifest[category].items():
            assert hashlib.sha256((run/path).read_bytes()).hexdigest() == checksum, path
    cobra.Configuration().solver = 'gurobi'
    bench, apis = load_frozen(run)
    model = cobra.io.load_matlab_model(str(run/'inputs/recon1_fixed.mat'))
    model.solver.configuration.verbosity = 0
    n = len(model.reactions)
    ids = [r.id for r in model.reactions]
    original_c = np.array([r.objective_coefficient for r in model.reactions])
    lower = np.array([r.lower_bound for r in model.reactions])
    upper = np.array([r.upper_bound for r in model.reactions])
    stoich = create_stoichiometric_matrix(model, array_type='lil').tocsr()
    paired = pd.read_csv(run/'reports/paired.csv')
    worst_score = int(paired.loc[paired.cfr_score_abs_difference.idxmax(), 'condition_index'])
    indices = list(dict.fromkeys([50, worst_score, 38, 0]))
    expression = np.load(run/'inputs/expression.npz', allow_pickle=False)
    payload = dict(frozen_run=str(run), job_id=os.getenv('SLURM_JOB_ID'),
        gurobi_version=gp.gurobi.version(), conditions=indices, source_hashes={
            p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (out/'source').iterdir()},
        model_audit=dict(reactions=n, metabolites=len(model.metabolites),
            lower_min=float(lower.min()), upper_max=float(upper.max()),
            original_slack_caps_nonbinding_on_full_box=bool(np.max(np.abs(np.r_[lower, upper])) <= 1000),
            objective_direction=model.objective.direction, cobra_constraints=len(model.constraints),
            original_objective_constant=float(model.solver.problem.ObjCon),
            cobra_rhs_max=float(np.max(np.abs(model.solver.problem.getAttr('RHS'))))),
        runs=[], cross_lifts=[], cross_fixed=[], comparisons=[], variability=[])

    def checkpoint():
        write_json(out/'diagnostics.json', payload)

    for index in indices:
        condition = manifest['conditions'][index]
        column, genes = expression['values'][:, index], expression['gene_ids']
        observed = np.isfinite(column) & np.isin(genes, [g.id for g in model.genes])
        on_genes, off_genes = genes[observed & (column > 2)].tolist(), genes[observed & (column < -2)].tolist()
        on_ids = apis[1].get_reactions(model, on_genes, 'on', verbose=False)
        off_ids = sorted(set(apis[1].get_reactions(model, off_genes, 'off', verbose=False)) - set(on_ids))
        pfba_ids = sorted(set(ids)-set(off_ids))
        for api in apis:
            assert sorted(api.get_reactions(model, on_genes, 'on', verbose=False)) == on_ids
            assert sorted(set(api.get_reactions(model, off_genes, 'off', verbose=False))-set(on_ids)) == off_ids
        on, off, pfba = (np.array([ids.index(r) for r in selected], dtype=int)
                        for selected in [on_ids, off_ids, pfba_ids])
        raw, fluxes, records = {}, {}, {}
        stored = {}
        for implementation in ['upstream', 'rebuild']:
            with np.load(run/'cases'/f'{index:03d}_{implementation}.flux.npz', allow_pickle=False) as previous:
                assert previous['reaction_ids'].tolist() == ids
                stored[implementation] = previous['flux'].copy()
                exchange_mask = previous['exchange'].copy()
        for implementation, api in zip(['upstream', 'rebuild'], apis):
            raw[implementation] = api.cfr_optimize(model, on_list=on_genes, off_list=off_genes,
                solver='gurobi', verbose=False, gurobi_params=manifest['parameters'], return_var='model')
            raw[implementation].update()
            for variant in ['baseline', 'optimality_only', 'feasibility_only', 'strict', 'scaled']:
                scale = 1e6 if variant == 'scaled' else 1.
                problem = raw[implementation] if variant == 'baseline' else raw[implementation].copy()
                if variant != 'baseline':
                    problem.reset(1)
                    problem.Params.TimeLimit = 60
                    if variant == 'optimality_only':
                        problem.Params.OptimalityTol = 1e-9
                    elif variant == 'feasibility_only':
                        problem.Params.FeasibilityTol = 1e-9
                    else:
                        strict_parameters(problem, scale)
                    if scale != 1:
                        problem.setObjective(problem.getObjective()*scale, gp.GRB.MAXIMIZE)
                    problem.optimize()
                key = f'{index:03d}_{implementation}_{variant}'
                record, v = solution_record(problem, scale, n, original_c, on, off, pfba, ids, key)
                record.update(condition=condition, implementation=implementation, variant=variant)
                if v is not None:
                    record.update(canonical=lift_audit(raw[implementation], v, implementation, on, off, pfba),
                        mass_balance_residual=float(np.abs(stoich @ v).max()),
                        maximum_difference_from_stored=float(np.abs(v-stored[implementation]).max()))
                    fluxes[implementation, variant] = v
                    np.savez_compressed(out/'vectors'/f'{key}.npz', flux=v, reaction_ids=ids,
                                        all_variables=np.array(problem.getAttr('X')))
                    if index == 50 and variant in ['baseline', 'scaled']:
                        problem.write(str(out/'models'/f'{key}.mps.gz'))
                        problem.write(str(out/'models'/f'{key}.sol'))
                records[implementation, variant] = record
                payload['runs'].append(record)
                print(json.dumps(record), flush=True)
                if variant != 'baseline':
                    problem.dispose()
                checkpoint()
        for variant in ['baseline', 'optimality_only', 'feasibility_only', 'strict', 'scaled']:
            if all((impl, variant) in fluxes for impl in raw):
                comparison = bench.compare_fluxes(fluxes['upstream', variant], fluxes['rebuild', variant], exchange_mask)
                comparison.update(condition=condition, variant=variant,
                    native_score_difference=abs(records['upstream', variant]['objective']-records['rebuild', variant]['objective']))
                payload['comparisons'].append(comparison)
        for source, v in stored.items():
            for target, problem in raw.items():
                payload['cross_lifts'].append(dict(condition=condition, source=source, target=target,
                    **lift_audit(problem, v, target, on, off, pfba)))
                fixed = problem.copy()
                fixed.reset(1)
                variables = fixed.getVars()[:n]
                fixed.setAttr('LB', variables, v.tolist())
                fixed.setAttr('UB', variables, v.tolist())
                strict_parameters(fixed, 1e6)
                fixed.setObjective(fixed.getObjective()*1e6, gp.GRB.MAXIMIZE)
                fixed.optimize()
                entry = dict(condition=condition, source=source, target=target, status=int(fixed.Status))
                if fixed.SolCount:
                    entry.update(objective=float(fixed.ObjVal/1e6), violation=float(fixed.ConstrVio))
                payload['cross_fixed'].append(entry)
                fixed.dispose()
        checkpoint()
        if index == 50:
            best = max(record['objective'] for record in records.values() if record.get('status') == gp.GRB.OPTIMAL)
            payload['outlier_best_score'] = best
            # Whole mixed-integer feasible set, not just a fixed activity pattern.
            for implementation, base in raw.items():
                for delta in [1e-5, 1e-7, 1e-9, 1e-11]:
                    for reaction in ['EX_o2_e', 'EX_h2o_e', 'EX_glc_e']:
                        for direction, sense in [('min', gp.GRB.MINIMIZE), ('max', gp.GRB.MAXIMIZE)]:
                            problem = base.copy()
                            problem.reset(1)
                            strict_parameters(problem)
                            objective = problem.getObjective()
                            problem.addConstr(1e6*objective >= 1e6*(best-delta), name='CFR_score_floor')
                            problem.setObjective(problem.getVars()[ids.index(reaction)], sense)
                            problem.optimize()
                            entry = dict(implementation=implementation, delta=delta, reaction=reaction,
                                         direction=direction, status=int(problem.Status), runtime=float(problem.Runtime))
                            if problem.SolCount:
                                entry.update(flux=float(problem.ObjVal), bound=float(problem.ObjBound),
                                    achieved_cfr_score=float(objective.getValue()),
                                    constraint_violation=float(problem.ConstrVio), mip_gap=float(problem.MIPGap))
                                np.savez_compressed(out/'vectors'/f'fva_{implementation}_{delta:g}_{reaction}_{direction}.npz',
                                    flux=np.array(problem.getAttr('X'))[:n], reaction_ids=ids)
                            payload['variability'].append(entry)
                            print(json.dumps(dict(fva=entry)), flush=True)
                            problem.dispose()
                            checkpoint()
        for problem in raw.values():
            problem.dispose()
    payload['completed'] = True
    checkpoint()
    print(f'COMPLETED: {out}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, default=Path('outputs/melanoma_full_20261202'))
    parser.add_argument('--out', type=Path, default=Path('outputs/melanoma_flux_investigation_20261202'))
    args = parser.parse_args()
    investigate(args.run.resolve(), args.out.resolve())
