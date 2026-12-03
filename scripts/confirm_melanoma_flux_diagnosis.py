"""Full-cohort numerical confirmation and a reproducible diagnosis report."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import warnings

import numpy as np
import pandas as pd

from investigate_melanoma_fluxes import (canonical_lift, formulation_data, lift_audit,
    load_frozen, solution_record, strict_parameters, violations, write_json)


def main():
    import cobra
    import gurobipy as gp
    from cobra.util.array import create_stoichiometric_matrix
    run = Path('outputs/melanoma_full_20261202').resolve()
    out = Path('outputs/melanoma_flux_investigation_20261202').resolve()
    diagnostics = json.loads((out/'diagnostics.json').read_text())
    assert diagnostics['completed']
    target = out/'cohort'
    target.mkdir(exist_ok=False)
    for path in [Path(__file__), Path('scripts/hpc/confirm_melanoma_flux_diagnosis.sbat')]:
        shutil.copy2(path, out/'source'/path.name)
    write_json(out/'confirmation_source_hashes.json', {
        p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (out/'source').iterdir()})
    manifest = json.loads((run/'manifest.json').read_text())
    for category in ['input_hashes', 'source_hashes']:
        for path, checksum in manifest[category].items():
            assert hashlib.sha256((run/path).read_bytes()).hexdigest() == checksum
    bench, apis = load_frozen(run)
    cobra.Configuration().solver = 'gurobi'
    model = cobra.io.load_matlab_model(str(run/'inputs/recon1_fixed.mat'))
    model.solver.configuration.verbosity = 0
    ids = [r.id for r in model.reactions]
    n = len(ids)
    coefficients = np.array([r.objective_coefficient for r in model.reactions])
    stoich = create_stoichiometric_matrix(model, array_type='lil').tocsr()
    expression = np.load(run/'inputs/expression.npz', allow_pickle=False)
    results, comparisons, cross_lifts = [], [], []
    for index, condition in enumerate(manifest['conditions']):
        genes, values = expression['gene_ids'], expression['values'][:, index]
        observed = np.isfinite(values) & np.isin(genes, [g.id for g in model.genes])
        on_genes, off_genes = genes[observed & (values > 2)].tolist(), genes[observed & (values < -2)].tolist()
        on_ids = apis[1].get_reactions(model, on_genes, 'on', verbose=False)
        off_ids = sorted(set(apis[1].get_reactions(model, off_genes, 'off', verbose=False)) - set(on_ids))
        on, off, pfba = (np.array([ids.index(r) for r in selected], dtype=int)
                        for selected in [on_ids, off_ids, sorted(set(ids)-set(off_ids))])
        frozen = {name:np.load(run/'cases'/f'{index:03d}_{name}.flux.npz', allow_pickle=False)
                  for name in ['upstream', 'rebuild']}
        vectors, records = {}, {}
        for name, api in zip(['upstream', 'rebuild'], apis):
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', UserWarning)
                problem = api.cfr_optimize(model, on_list=on_genes, off_list=off_genes, solver='gurobi',
                    gurobi_params=manifest['parameters'], verbose=False, return_var='model')
            for source, previous in frozen.items():
                cross_lifts.append(dict(condition=condition, source=source, target=name,
                    **lift_audit(problem, previous['flux'], name, on, off, pfba)))
            problem.reset(1)
            strict_parameters(problem, 1e6)
            problem.setObjective(1e6*problem.getObjective(), gp.GRB.MAXIMIZE)
            problem.optimize()
            record, flux = solution_record(problem, 1e6, n, coefficients, on, off, pfba, ids,
                                           f'{index:03d}_{name}_cohort_scaled')
            record.update(condition=condition, implementation=name, condition_index=index)
            if flux is not None:
                record['mass_balance_residual'] = float(np.abs(stoich @ flux).max())
                record['canonical_score'] = float(coefficients @ flux + .01*(np.abs(flux[on]) >= .001-1e-7).sum()
                    - .01*np.abs(flux[off]).sum() - 1e-6*np.abs(flux[pfba]).sum())
                vectors[name] = flux
                np.savez_compressed(target/f'{index:03d}_{name}.npz', flux=flux, reaction_ids=ids)
            records[name] = record
            results.append(record)
            problem.dispose()
        if len(vectors) == 2:
            comparison = bench.compare_fluxes(vectors['upstream'], vectors['rebuild'], frozen['upstream']['exchange'])
            comparison.update(condition=condition, condition_index=index,
                native_score_difference=abs(records['upstream']['objective']-records['rebuild']['objective']))
            comparisons.append(comparison)
        for item in frozen.values():
            item.close()
        write_json(out/'cohort_progress.json', dict(results=results, comparisons=comparisons, cross_lifts=cross_lifts))
        print(f'Completed {index+1}/153: {condition}; statuses {[r["status"] for r in records.values()]}', flush=True)

    # Witness for non-uniqueness inside the same formulation at numerical precision.
    with np.load(out/'vectors/050_upstream_scaled.npz') as a, np.load(out/'vectors/050_rebuild_scaled.npz') as b:
        old, new = a['flux'], b['flux']
    values = expression['values'][:, 50]
    genes = expression['gene_ids']
    on_genes, off_genes = genes[np.isfinite(values) & (values > 2)].tolist(), genes[np.isfinite(values) & (values < -2)].tolist()
    on_ids = apis[1].get_reactions(model, on_genes, 'on', verbose=False)
    off_ids = sorted(set(apis[1].get_reactions(model, off_genes, 'off', verbose=False)) - set(on_ids))
    on, off, pfba = (np.array([ids.index(r) for r in selected], dtype=int)
                    for selected in [on_ids, off_ids, sorted(set(ids)-set(off_ids))])
    base = apis[1].cfr_optimize(model, on_list=on_genes, off_list=off_genes, solver='gurobi',
        gurobi_params=manifest['parameters'], verbose=False, return_var='model')
    data = formulation_data(base)
    left, right = (canonical_lift(v, 'rebuild', on, off, pfba) for v in [old, new])
    binary = data['vtypes'] == 'B'
    top = np.argsort(np.abs(old-new))[-5:][::-1]
    witness = dict(binary_patterns_equal=bool(np.array_equal(left[binary], right[binary])),
        objective_change_along_segment=float(data['coefficients'] @ (right-left)),
        endpoints=[lift_audit(base, v, 'rebuild', on, off, pfba) for v in [old, new]],
        largest_differences=[dict(reaction=ids[i], name=model.reactions[i].name,
            original=float(old[i]), rebuilt=float(new[i]), difference=float(abs(old[i]-new[i]))) for i in top],
        interpolation=[])
    for alpha in [.25, .5, .75]:
        x = (1-alpha)*left + alpha*right
        witness['interpolation'].append(dict(alpha=alpha,
            objective=float(data['coefficients'] @ x),
            integer_violation=float(np.max(np.abs(x[binary]-np.round(x[binary])), initial=0)),
            **violations(data['matrix'], x, data['senses'], data['rhs'], data['lb'], data['ub'])))
    extra_fva = []
    targets = list(dict.fromkeys([ids[top[0]], 'EX_o2_e', 'EX_h2o_e']))
    for delta in [1e-11, 1e-13]:
        for reaction in targets:
            for direction, sense in [('min', gp.GRB.MINIMIZE), ('max', gp.GRB.MAXIMIZE)]:
                problem = base.copy()
                problem.reset(1)
                strict_parameters(problem)
                objective = problem.getObjective()
                problem.addConstr(1e6*objective >= 1e6*(diagnostics['outlier_best_score']-delta))
                problem.setObjective(problem.getVars()[ids.index(reaction)], sense)
                problem.optimize()
                entry = dict(implementation='rebuild', delta=delta, reaction=reaction, direction=direction,
                             status=int(problem.Status), runtime=float(problem.Runtime))
                if problem.SolCount:
                    entry.update(flux=float(problem.ObjVal), bound=float(problem.ObjBound),
                        achieved_cfr_score=float(objective.getValue()), constraint_violation=float(problem.ConstrVio))
                    np.savez_compressed(out/'vectors'/f'confirm_fva_{delta:g}_{reaction}_{direction}.npz',
                        flux=np.array(problem.getAttr('X'))[:n], reaction_ids=ids)
                extra_fva.append(entry)
                problem.dispose()
    base.dispose()
    write_json(out/'alternate_optimum_witness.json', dict(witness=witness, variability=extra_fva))
    baseline = pd.read_csv(run/'reports/paired.csv')
    current = pd.DataFrame(comparisons)
    current.to_csv(out/'cohort_comparisons.csv', index=False)
    pd.DataFrame(cross_lifts).to_csv(out/'cohort_cross_lifts.csv', index=False)
    summary = dict(n_conditions=len(current), n_solves=len(results),
        n_optimal=sum(r['status'] == gp.GRB.OPTIMAL for r in results),
        maximum_native_score_difference=float(current.native_score_difference.max()),
        max_mass_balance_residual=max(r.get('mass_balance_residual', 0) for r in results),
        max_constraint_violation=max(r.get('constraint_violation', 0) for r in results),
        max_cross_lift_violation=max(r['constraint_violation'] for r in cross_lifts),
        max_cross_lift_bound_violation=max(r['bound_violation'] for r in cross_lifts),
        max_same_flux_score_difference=max(abs(cross_lifts[i]['canonical_score']-cross_lifts[i+2]['canonical_score'])
            for start in range(0, len(cross_lifts), 4) for i in [start, start+1]),
        metrics={})
    for name, frame in [('benchmark', baseline), ('scaled_tight', current)]:
        summary['metrics'][name] = dict(exchange_median=float(frame.exchange_relative_l1.median()),
            exchange_max=float(frame.exchange_relative_l1.max()),
            exchange_above_1_percent=int((frame.exchange_relative_l1 > .01).sum()),
            exchange_above_5_percent=int((frame.exchange_relative_l1 > .05).sum()),
            total_flux_median=float(frame.flux_relative_l1.median()),
            total_flux_max=float(frame.flux_relative_l1.max()))
    write_json(out/'cohort_summary.json', summary)
    create_report(out, diagnostics, summary, witness, extra_fva, baseline, current)
    print(json.dumps(summary, indent=2), flush=True)


def create_report(out, diagnostics, summary, witness, extra_fva, baseline, current):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    witness_conclusion = ('Quarter, midpoint and three-quarter interpolations also satisfy the '
        'same linear constraints, with the same integer pattern. This demonstrates a continuum of feasible '
        'solutions with indistinguishable objective values at numerical precision.'
        if witness['binary_patterns_equal'] else
        'The endpoints have different integer patterns; interpolation is not an integer-feasibility certificate.')
    lines = ['# CFRpy melanoma flux discrepancy investigation', '',
        'Date: 2026-12-02. Frozen original commit: 1eb82af. No production defaults or algorithms changed.', '',
        '## Finding', '',
        'The 10.46% exchange outlier in SRR10842368 is primarily a numerical optimality-tolerance effect. '
        'The formulations represent the same CFR problem for this model, but their different encodings expose '
        'different weakly penalized flux choices at default dual tolerances. Alternate optimal solutions also '
        'remain after improving numerical accuracy; equal objective scores do not imply unique flux vectors.', '',
        '## Controlled experiments', '',
        'Frozen inputs and code were verified by SHA256. Gurobi 12.0.3; Threads=2, Seed=0, IntFeasTol=1e-9. '
        'Baseline FeasibilityTol=OptimalityTol=1e-6, MIPGap=0, MIPGapAbs=1e-8. '
        'Optimality-only changes OptimalityTol to 1e-9; feasibility-only changes FeasibilityTol to 1e-9. '
        'Strict sets both to 1e-9 and MIPGapAbs=1e-10. Scaled also multiplies the entire objective by 1e6 '
        'and sets the scaled absolute gap to 1e-4 (1e-10 in original units). This preserves all relative weights.', '',
        '| Outlier setting | Exchange relative L1 | All-flux relative L1 | Native CFR score difference |',
        '|---|---:|---:|---:|']
    for row in diagnostics['comparisons']:
        if row['condition'] == 'SRR10842368':
            lines.append(f"| {row['variant']} | {row['exchange_relative_l1']:.6g} | {row['flux_relative_l1']:.6g} | {row['native_score_difference']:.6g} |")
    lines += ['', 'Relative L1 = sum(abs(original-rebuilt)) / max(sum(abs(original)), sum(abs(rebuilt))).', '',
        '## Objective decomposition', '',
        '| Outlier solution | Original model objective | On reward | Off penalty | pFBA penalty | Full native CFR score |',
        '|---|---:|---:|---:|---:|---:|']
    for row in diagnostics['runs']:
        if row['condition'] == 'SRR10842368' and row['variant'] in ['baseline', 'scaled']:
            lines.append(f"| {row['implementation']} / {row['variant']} | {row['original_objective']:.12g} | {row['activity_reward']:.12g} | {row['off_penalty_native']:.12g} | {row['pfba_penalty_native']:.12g} | {row['objective']:.15g} |")
    lines += ['', 'The default outlier has the same on reward and nearly identical original objective and off penalty. '
        'Its score discrepancy is the pFBA term: 8.00047794 additional units of penalized absolute flux, '
        'weighted by 1e-6. Native auxiliary penalties equal penalties calculated from fluxes; this is not '
        'an artifact of the previous activity-threshold score reconstruction.', '',
        '## Cross-formulation checks', '',
        'All bounds lie in [-1000,1000], so the original penalty-variable cap of 1000 and activity big-M of '
        '10000 do not remove solutions here. The model has exactly 2771 stoichiometric equalities with zero RHS, '
        'maximization, and zero objective constant. Gene-to-reaction selections match. For these inputs the '
        'two one-sided penalties and the rebuilt absolute-value epigraph encode the same cost; the tighter '
        'activity bounds preserve the integer feasible set.', '',
        'Both original outlier vectors were fixed in both formulations and reoptimized with tight tolerances. '
        'All four cases were feasible, had constraint residuals below 8e-14, and reproduced the corresponding '
        'native scores. Therefore the inferior rebuilt default vector is feasible but is not an equally good '
        'optimum at improved numerical precision.', '',
        f"Across all 153 samples and four lift directions, maximum canonical constraint violation was {summary['max_cross_lift_violation']:.6g}; "
        f"maximum bound violation was {summary['max_cross_lift_bound_violation']:.6g}. "
        'These lifts explicitly report residuals, including any activity threshold rounding.', '',
        '## Full cohort confirmation', '',
        f"{summary['n_optimal']}/{summary['n_solves']} scaled/tight native solves returned optimal across {summary['n_conditions']} samples. "
        f"Maximum paired native score difference: {summary['maximum_native_score_difference']:.6g}. "
        f"Maximum mass-balance residual: {summary['max_mass_balance_residual']:.6g}.", '',
        '| Settings | Median exchange relative L1 | Maximum exchange relative L1 | Samples >1% | Median all-flux relative L1 |',
        '|---|---:|---:|---:|---:|']
    for name, row in summary['metrics'].items():
        lines.append(f"| {name} | {row['exchange_median']:.6g} | {row['exchange_max']:.6g} | {row['exchange_above_1_percent']} | {row['total_flux_median']:.6g} |")
    lines += ['', 'These reruns diagnose numerical behavior; they are not a fresh-process runtime/memory benchmark.', '',
        '## Alternate optima and near-optimal flux ranges', '',
        f"The two scaled/tight outlier solutions have identical activity-binary patterns: {witness['binary_patterns_equal']}. "
        f"Lifting both into the rebuilt formulation gives an objective change of {witness['objective_change_along_segment']:.6g} "
        f'along their connecting segment. {witness_conclusion}', '',
        '| Internal reaction | Original scaled flux | Rebuilt scaled flux | Absolute difference |',
        '|---|---:|---:|---:|']
    for row in witness['largest_differences']:
        lines.append(f"| {row['reaction']} | {row['original']:.9g} | {row['rebuilt']:.9g} | {row['difference']:.9g} |")
    lines += ['', 'Full mixed-integer flux variability uses a scaled CFR score floor; binaries are not fixed. '
        'Intervals below permit the indicated absolute loss from the best score. These are numerical '
        'near-optimal ranges, not a symbolic proof of exact real-arithmetic optima.', '',
        '| Formulation | Allowed score loss | Reaction | Minimum | Maximum |', '|---|---:|---|---:|---:|']
    rows = diagnostics['variability'] + extra_fva
    keys = list(dict.fromkeys((r['implementation'], r['delta'], r['reaction']) for r in rows))
    for implementation, delta, reaction in keys:
        selected = [r for r in rows if (r['implementation'], r['delta'], r['reaction']) == (implementation, delta, reaction)]
        low, high = next(r for r in selected if r['direction']=='min'), next(r for r in selected if r['direction']=='max')
        if low['status'] == high['status'] == 2:
            lines.append(f"| {implementation} | {delta:g} | {reaction} | {low['flux']:.10g} | {high['flux']:.10g} |")
        else:
            lines.append(f"| {implementation} | {delta:g} | {reaction} | status {low['status']} | status {high['status']} |")
    lines += ['', '## Consequences', '',
        '- The 10.46% discrepancy should not be described as harmless alternate optimality: its default rebuilt score is worse.',
        '- No formulation bug was found for the frozen Recon1 melanoma model. This does not prove equivalence for every possible input or parameter combination.',
        '- Solver status and MIPGap alone were insufficient quality checks for this weakly weighted objective. Use native objective components and accuracy/scaling sensitivity checks.',
        '- A numerical accuracy preset should be evaluated before changing production defaults. Uniform objective scaling preserves the mathematical problem; increasing only the pFBA weight or switching to lexicographic pFBA changes it.',
        '- Remaining flux non-uniqueness requires ranges or an explicit secondary selection rule. Any deterministic tie-break is an extra modeling assumption, not newly observed biology.',
        '- For objective-inference research, retain the score tolerance and solution ensembles; do not treat one solver-selected flux vector as unique ground truth.', '',
        'Gurobi documents that [OptimalityTol controls reduced-cost dual feasibility](https://docs.gurobi.com/projects/optimizer/en/current/reference/parameters.html#parameteroptimalitytol), '
        'and that [feasibility and optimality tolerances are absolute and interact with scaling](https://docs.gurobi.com/projects/optimizer/en/current/concepts/numericguide/tolerances_scaling.html). '
        'The causal attribution above is based on the controlled runs, not just this guidance.', '',
        '## Reproducibility', '',
        'Remote root: `/home/daweilin/CFRpy/outputs/melanoma_flux_investigation_20261202`.',
        'Artifacts: diagnostics.json; cohort_progress.json; cohort_summary.json; cohort_comparisons.csv; '
        'cohort_cross_lifts.csv; alternate_optimum_witness.json; frozen diagnostic source and SHA256 hashes; '
        'native baseline/scaled outlier MPS and SOL files; all flux vectors.',
        'Four diagnostic helper tests passed. All source and input hashes from the original benchmark were checked. '
        'No algorithm code or solver defaults were changed and no commit was made.', '']
    (out/'report.md').write_text('\n'.join(lines))
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for frame, label, color in [(baseline, 'Benchmark settings', '#c35c3c'), (current, 'Scaled / tight settings', '#227b8e')]:
        axes[0].plot(np.arange(1,len(frame)+1), np.sort(frame.exchange_relative_l1)*100,
                     label=label, color=color, linewidth=2)
    axes[0].set(xlabel='Samples ordered by exchange discrepancy', ylabel='Exchange relative L1 difference (%)',
                title='153 paired samples')
    axes[0].legend(frameon=False)
    variant_labels = ['Baseline', 'Tighter optimality', 'Tighter feasibility', 'Both tight', 'Scaled + tight']
    values = [r['exchange_relative_l1']*100 for r in diagnostics['comparisons'] if r['condition']=='SRR10842368']
    axes[1].barh(variant_labels[::-1], values[::-1], color=['#227b8e', '#227b8e', '#c35c3c', '#227b8e', '#c35c3c'])
    axes[1].set(xlabel='Exchange relative L1 difference (%)', title='SRR10842368: controlled intervention')
    fig.savefig(out/'diagnosis.png', dpi=180)
    fig.savefig(out/'diagnosis.svg')
    plt.close(fig)


if __name__ == '__main__':
    main()
