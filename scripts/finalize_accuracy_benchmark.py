"""Validate all artifacts and summarize the accuracy-fixed melanoma benchmark."""
from pathlib import Path
import hashlib
import importlib.util
import json
import shutil
import subprocess

import numpy as np
import pandas as pd


def main():
    run = Path('outputs/melanoma_accuracy_20261203')
    manifest = json.loads((run/'manifest.json').read_text())
    for group in ['source_hashes','input_hashes','reference_hashes']:
        for path,digest in manifest[group].items():
            assert hashlib.sha256((run/path).read_bytes()).hexdigest()==digest, path
    for path in (run/'source/rebuild/cfrpy').glob('*.py'):
        assert path.read_bytes()==(Path('src/cfrpy')/path.name).read_bytes(), path.name
    rows = [json.loads((run/'cases'/f'{i:03d}_{name}.json').read_text())
            for i in range(153) for name in ['upstream','rebuild']]
    assert len(rows)==306 and all(r['status']=='optimal' for r in rows)
    old, new = ([r for r in rows if r['implementation']==name] for name in ['upstream','rebuild'])
    assert all(r['objective_scale']==1e6 for r in new)
    assert all(r['optimality_tolerance']==r['feasibility_tolerance']==r['integrality_tolerance']==1e-9 for r in new)
    assert max(r['cfr_score_reconstruction_error'] for r in new)<1e-9
    assert max(abs(r['score_difference_from_reference']) for r in new)<1e-9
    assert max(r['max_constraint_violation'] for r in new)<1e-8
    batch = json.loads((run/'reports/batch_summary.json').read_text())
    assert len(batch['trials'])==6
    assert all(r['status']=='completed' and r['n_optimal']==153 and r['n_warm_cold_comparisons']==153 for r in batch['trials'])
    spec=importlib.util.spec_from_file_location('frozen_bench',run/'source/benchmark_melanoma.py')
    bench=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)
    legacy = Path('outputs/melanoma_full_20261202')
    label_paths = {'Original baseline':run/'cases/050_upstream.flux.npz',
        'Previous rebuild':legacy/'cases/050_rebuild.flux.npz',
        'Updated rebuild':run/'cases/050_rebuild.flux.npz',
        'Accuracy reference':run/'reference/050.npz'}
    vectors = {name:np.load(path,allow_pickle=False) for name,path in label_paths.items()}
    ids = vectors['Original baseline']['reaction_ids'].tolist()
    assert all(item['reaction_ids'].tolist()==ids for item in vectors.values())
    mask=vectors['Original baseline']['exchange']
    outlier={}
    for name,item in vectors.items():
        v=item['flux']
        outlier[name]=dict(exchanges={rid:float(v[ids.index(rid)]) for rid in
            ['EX_o2_e','EX_h2o_e','EX_h_e','EX_glc_e','EX_oxa_e']},
            versus_original=bench.compare_fluxes(vectors['Original baseline']['flux'],v,mask),
            versus_reference=bench.compare_fluxes(vectors['Accuracy reference']['flux'],v,mask))
    for item in vectors.values():
        item.close()
    numerical = dict(updated_optimal=153, original_optimal=153,
        max_updated_reference_score_error=max(abs(r['score_difference_from_reference']) for r in new),
        max_updated_reference_exchange_relative_l1=max(r['reference_exchange_relative_l1'] for r in new),
        max_updated_reference_total_flux_relative_l1=max(r['reference_flux_relative_l1'] for r in new),
        max_updated_constraint_violation=max(r['max_constraint_violation'] for r in new),
        max_updated_reconstruction_error=max(r['cfr_score_reconstruction_error'] for r in new),
        max_updated_absolute_gap=max(r['cfr_absolute_gap'] for r in new),
        max_original_native_replay_flux_error=max(r['native_score_replay_max_flux_difference'] for r in old),
        max_batch_fresh_relative_l1=max(r['warm_cold_max_relative_l1'] for r in batch['trials']),
        total_batch_optimal_solves=sum(r['n_optimal'] for r in batch['trials']),
        batch_speedup=batch['upstream']['wall_seconds']/batch['rebuild']['wall_seconds'],
        batch_runtime_increase_fraction=batch['rebuild']['wall_seconds']/batch['upstream']['wall_seconds']-1,
        batch_peak_rss_reduction_fraction=1-batch['rebuild']['peak_process_rss_mib']/batch['upstream']['peak_process_rss_mib'])
    result=dict(version='0.2.0.dev1',numerical=numerical,outlier=outlier,batch=batch,
        fresh_process=json.loads((run/'reports/summary.json').read_text()),
        accuracy=json.loads((run/'reports/accuracy.json').read_text()))
    (run/'reports/final_summary.json').write_text(json.dumps(result,indent=2)+'\n')
    lines=['','## Accuracy-fix verification and the previous outlier','',
        'CFRpy 0.2.0.dev1 passed 66 regression tests, including the melanoma outlier, both Gurobi backends, '
        'custom weights, minimization, objective constants, stopping-parameter normalization, GLPK compatibility, '
        'source-model immutability and CLI exports. The editable package and wheel were rebuilt.', '',
        f"All 306 fresh-process solves and {numerical['total_batch_optimal_solves']} batch solves returned optimal. "
        f"Maximum updated native score error against the reference: {numerical['max_updated_reference_score_error']:.6g}. "
        f"Maximum updated exchange relative L1 against that reference: {numerical['max_updated_reference_exchange_relative_l1']:.6g}. "
        f"Maximum full-vector relative L1 against that reference: {numerical['max_updated_reference_total_flux_relative_l1']:.6g}.", '',
        f"Maximum updated constraint violation: {numerical['max_updated_constraint_violation']:.6g}; "
        f"score reconstruction error: {numerical['max_updated_reconstruction_error']:.6g}; "
        f"absolute objective bound gap: {numerical['max_updated_absolute_gap']:.6g}. "
        f"Maximum original native-replay flux error: {numerical['max_original_native_replay_flux_error']:.6g}. "
        f"Maximum within-method batch/fresh relative L1: {numerical['max_batch_fresh_relative_l1']:.6g}.", '',
        'SRR10842368 exchange fluxes (model units):','',
        '| Reaction | Original baseline | Previous rebuild | Updated rebuild | Accuracy reference |',
        '|---|---:|---:|---:|---:|']
    for rid in ['EX_o2_e','EX_h2o_e','EX_h_e','EX_glc_e','EX_oxa_e']:
        values=' | '.join(f"{outlier[name]['exchanges'][rid]:.9g}" for name in label_paths)
        lines.append(f'| {rid} | {values} |')
    lines += ['',
        f"The previous outlier's discrepancy against the original was {outlier['Previous rebuild']['versus_original']['exchange_relative_l1']:.6%}; "
        f"the updated solution differs from that same original by {outlier['Updated rebuild']['versus_original']['exchange_relative_l1']:.6%}. "
        f"Against the high-accuracy reference, the updated discrepancy is {outlier['Updated rebuild']['versus_reference']['exchange_relative_l1']:.6g}. "
        'The original retains its less accurate numerical settings. Matching one solver-selected reference vector '
        'does not establish uniqueness; the prior variability investigation demonstrated alternate optima.', '',
        'The implementation multiplies the complete objective by one positive scalar; default rho=.01, kappa=.01, '
        'lambda=1e-6 and all epsilons remain unchanged. Solution scores, bounds, component diagnostics and absolute '
        'gaps use original units. Raw solver models expose `_cfr_objective_scale`; native objective values and '
        'bounds must be divided by it. Explicit parameter overrides retain their original objective units.', '',
        'A related constant-handling issue was corrected: optlang stores objective offsets outside the native model '
        'and solver copying can drop them. The full objective is now cloned explicitly, and Gurobi constants are '
        'included in its native objective so absolute stopping rules and returned scores agree. The melanoma '
        'model has a zero constant, so this correction does not change its biological problem.', '',
        f"Across three full-cohort trials per implementation, median runtime increased by "
        f"{numerical['batch_runtime_increase_fraction']:.1%} and median process peak RSS decreased by "
        f"{numerical['batch_peak_rss_reduction_fraction']:.1%}. Most individual samples were faster in the rebuild, "
        'but a few difficult solves dominate the total. Those same cases were slow in the earlier explicitly '
        'scaled reference runs. This is the measured cost of the stricter numerical policy on this dataset; '
        'the current result does not demonstrate an overall throughput improvement.', '',
        'Source/input/reference hashes and the live production source were verified after measurement. '
        'The array wall-time reservation was reduced from 30 to 10 minutes and the batch job reserved 12 minutes '
        'to fit the csriram0 allocation; CPUs, memory, solver limits, inputs and measured code were unchanged. '
        'Original-native score replays occur after time/RSS capture and are excluded from the measured API time.', '',
        'Additional artifacts: final_summary.json, accuracy_overview.png/svg, accuracy.json, '
        'batch_summary.json, batch_progress.json, and slurm_accounting.txt. No commit was made.','']
    report=run/'reports/report.md'
    base=report.read_text().split('\n## Accuracy-fix verification and the previous outlier')[0]
    prefix='- Legacy-original vs updated native score difference:'
    differences=[line for line in base.splitlines() if line.startswith(prefix)]
    if differences:
        base='\n'.join(line for line in base.splitlines() if not line.startswith(prefix))+'\n'
        base=base.replace('Non-optimal/error results: 0; all are retained in runs.csv.',
            'Non-optimal/error results: 0; all are retained in runs.csv. '
            f'{len(differences)} original/updated pairs differ in native score by more than 1e-9 under their '
            'different numerical settings. Per-sample differences are retained in paired.csv; '
            'the reference comparison below separates numerical accuracy from agreement with the legacy baseline.')
    base=base.replace('independently scaled, certified reference solutions',
                      'independently scaled, solver-certified reference solutions')
    base=base.replace('all 153 certified optimal', 'all 153 reported optimal within the recorded solver tolerances')
    report.write_text(base+'\n'.join(lines))
    make_figure(run,rows,batch)
    extra=run/'finalization_source'
    extra.mkdir(exist_ok=True)
    for path in [Path(__file__),Path('scripts/hpc/finalize_accuracy_benchmark.sbat')]:
        shutil.copy2(path,extra/path.name)
    (extra/'sha256.json').write_text(json.dumps({p.name:hashlib.sha256(p.read_bytes()).hexdigest()
        for p in extra.iterdir() if p.name!='sha256.json'},indent=2)+'\n')
    accounting=subprocess.check_output(['sacct','-j','159941,160119,160326,160354,160395,160421,160518',
        '--format=JobID,State,Elapsed,Timelimit,MaxRSS,ExitCode'],text=True)
    (run/'reports/slurm_accounting.txt').write_text(accounting)
    print(json.dumps(numerical,indent=2))
    print(json.dumps(result['fresh_process'],indent=2))


def make_figure(run,rows,batch):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(11,8),constrained_layout=True)
    labels=['Original baseline','Updated rebuild']
    names=['upstream','rebuild']
    colors=['#bb6748','#247f8e']
    for ax,key,title in [(axes[0,0],'wall_seconds','Full cohort API time (s)'),
                         (axes[0,1],'peak_process_rss_mib','Process peak RSS (MiB)')]:
        for i,(name,color) in enumerate(zip(names,colors)):
            values=[r[key] for r in batch['trials'] if r['implementation']==name]
            ax.bar(i,np.median(values),color=color,alpha=.8,width=.6)
            ax.scatter(np.linspace(i-.1,i+.1,len(values)),values,color='#202020',s=22,zorder=3)
        ax.set(xticks=[0,1],xticklabels=labels,ylabel=title,title='Three fresh-process batch trials')
    for ax,key,title in [(axes[1,0],'score_difference_from_reference','Absolute native score error'),
                         (axes[1,1],'reference_exchange_relative_l1','Exchange relative L1 difference')]:
        for name,label,color in zip(names,labels,colors):
            values=sorted(abs(r[key]) for r in rows if r['implementation']==name)
            ax.plot(np.arange(1,len(values)+1),np.maximum(values,1e-16),label=label,color=color)
        ax.set(yscale='log',xlabel='Samples ordered by discrepancy',ylabel=title,
               title='Against frozen high-accuracy references')
        ax.legend(fontsize=8)
    fig.suptitle('CFRpy numerical accuracy update: all 153 melanoma samples\nZero discrepancies plotted at 1e-16; baseline and updated numerical settings differ',fontsize=12)
    fig.savefig(run/'reports/accuracy_overview.png',dpi=180)
    fig.savefig(run/'reports/accuracy_overview.svg')
    plt.close(fig)


if __name__=='__main__':
    main()
