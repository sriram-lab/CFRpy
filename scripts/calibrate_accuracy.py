"""Compare internal objective scaling with frozen high-accuracy melanoma references."""
from pathlib import Path
import json
import sys
import time
import warnings

import scipy.optimize
import numpy as np
import cobra

from benchmark_melanoma import load_apis, compare_fluxes, write_json

root = Path('outputs/melanoma_full_20261202').resolve()
reference = Path('outputs/melanoma_flux_investigation_20261202').resolve()
out = Path('outputs/accuracy_calibration_20261203')
out.mkdir(exist_ok=False)
manifest = json.loads((root/'manifest.json').read_text())
summary = json.loads((reference/'cohort_summary.json').read_text())
reference_records = json.loads((reference/'cohort_progress.json').read_text())['results']
lookup = {r['condition']:r for r in reference_records if r['implementation']=='rebuild'}
indices = list(dict.fromkeys([0, 38, 50]+[manifest['conditions'].index(r['condition']) for r in summary['time_limit_runs']]))
cobra.Configuration().solver = 'gurobi'
model = cobra.io.load_matlab_model(str(root/'inputs/recon1_fixed.mat'))
model.solver.configuration.verbosity = 0
_, api = load_apis(root)
expression = np.load(root/'inputs/expression.npz', allow_pickle=False)
results=[]
for index in indices:
    values, genes = expression['values'][:, index], expression['gene_ids']
    on, off = genes[np.isfinite(values) & (values>2)].tolist(), genes[np.isfinite(values) & (values < -2)].tolist()
    condition = manifest['conditions'][index]
    gold = np.load(reference/'cohort'/f'{index:03d}_rebuild.npz')['flux']
    exchange = np.load(root/'cases'/f'{index:03d}_rebuild.flux.npz')['exchange']
    for scale in [1e-3, 1e-6]:
        params = dict(Threads=2, TimeLimit=30, Seed=0, MIPGap=0, MIPGapAbs=1e-10,
                      OptimalityTol=1e-9, FeasibilityTol=1e-9, IntFeasTol=1e-9, ObjScale=scale)
        record = dict(condition=condition, index=index, objective_scale_parameter=scale)
        start=time.perf_counter()
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', UserWarning)
                solution=api.cfr_optimize(model,on_list=on,off_list=off,gurobi_params=params,verbose=False)
            record.update(status=solution.status, cfr_score=solution.cfr_score,
                score_difference_from_reference=solution.cfr_score-lookup[condition]['objective'],
                diagnostics=solution.diagnostics,
                flux_comparison=compare_fluxes(gold,solution.fluxes.to_numpy(),exchange))
        except Exception as exc:
            record.update(status='error',error=str(exc))
        record['wall_seconds']=time.perf_counter()-start
        results.append(record)
        write_json(out/'results.json',dict(results=results))
        print(json.dumps(record),flush=True)
