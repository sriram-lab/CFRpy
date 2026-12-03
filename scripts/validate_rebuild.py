"""Bounded, reproducible upstream/rebuild comparison on bundled Recon1 inputs.

Run through scripts/hpc/validate_cfrpy.sbat. Every measured run is a fresh process.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

import cobra
import numpy as np
import pandas as pd
from cobra.util.array import create_stoichiometric_matrix

BASELINE = "1eb82af"
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "validation"


def worker(implementation, condition, output):
    cobra.Configuration().solver = "gurobi"
    model = cobra.io.load_matlab_model(str(ROOT / "gems/recon1_fixed.mat"))
    model.solver.configuration.verbosity = 0
    data = pd.read_excel(ROOT / "data/Melanoma-phs000452-recon1.xlsx", index_col=0)
    data.index = data.index.map(str)
    data = data.loc[data.index.isin([g.id for g in model.genes])]
    if data.empty or not data.index.is_unique:
        raise ValueError("Bundled expression input is empty or duplicated")
    column = data.iloc[:, condition]
    missing = column.index[~np.isfinite(column.to_numpy(dtype=float))].tolist()
    # The bundled table has missing standardized scores. Explicitly exclude
    # these from this condition's evidence, identically for both methods.
    column = column.loc[np.isfinite(column.to_numpy(dtype=float))]
    on = column.index[column > 2].tolist()
    off = column.index[column < -2].tolist()
    if implementation == "upstream":
        path = OUT / "upstream_cfr_suite.py"
        spec = importlib.util.spec_from_file_location("upstream_cfr_suite", path)
        api = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(api)
    else:
        import cfrpy as api
    # Use live GPRs for scoring both formulations, and compare the upstream map.
    import cfrpy
    on_rxns = cfrpy.get_reactions(model, on, "on")
    off_rxns = sorted(set(cfrpy.get_reactions(model, off, "off")) - set(on_rxns))
    assert sorted(api.get_reactions(model, on, "on", verbose=False)) == on_rxns
    assert sorted(set(api.get_reactions(model, off, "off", verbose=False)) - set(on_rxns)) == off_rxns
    start = time.perf_counter()
    sol = api.cfr_optimize(model, on_list=on, off_list=off, solver="gurobi", verbose=False,
        gurobi_params={"Threads": 2, "TimeLimit": 180, "MIPGap": 0, "MIPGapAbs": 1e-8, "Seed": 0})
    seconds = time.perf_counter() - start
    if sol.status != "optimal" or not np.isfinite(sol.fluxes).all():
        raise RuntimeError(f"{implementation}: nonoptimal or nonfinite result")
    flux = sol.fluxes
    matrix = create_stoichiometric_matrix(model, array_type="lil").tocsr()
    residual = float(np.max(np.abs(matrix @ flux.to_numpy()), initial=0))
    bound_error = max(0., max(r.lower_bound - flux[r.id] for r in model.reactions),
                      max(flux[r.id] - r.upper_bound for r in model.reactions))
    score = float(sol.objective_value + .01 * (flux.loc[on_rxns].abs() >= .001 - 1e-7).sum()
                  - .01 * flux.loc[off_rxns].abs().sum()
                  - 1e-6 * flux.drop(off_rxns).abs().sum())
    record = dict(implementation=implementation, condition=str(column.name), condition_index=condition,
                  n_genes=len(column), excluded_nonfinite_gene_ids=missing,
                  n_on_genes=len(on), n_off_genes=len(off), n_on_rxns=len(on_rxns),
                  n_off_rxns=len(off_rxns), n_reactions=len(model.reactions), n_metabolites=len(model.metabolites),
                  status=sol.status, objective=float(sol.objective_value), cfr_score_from_flux=score,
                  wall_seconds=seconds, peak_process_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                  max_mass_balance_residual=residual, max_bound_violation=float(bound_error))
    if hasattr(sol, "diagnostics"):
        record.update(sol.diagnostics)
    if residual > 1e-6 or bound_error > 1e-6:
        raise AssertionError(f"Flux feasibility failed: {record}")
    flux.to_csv(output.with_suffix(".flux.csv"))
    output.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", choices=["upstream", "rebuild"])
    parser.add_argument("--condition", type=int, default=0)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--conditions", type=int, default=3)
    args = parser.parse_args()
    if args.worker:
        worker(args.worker, args.condition, args.output)
        return
    OUT.mkdir(parents=True, exist_ok=True)
    baseline = subprocess.check_output(["git", "show", f"{BASELINE}:cfr_suite.py"], cwd=ROOT)
    (OUT / "upstream_cfr_suite.py").write_bytes(baseline)
    records = []
    for condition in range(args.conditions):
        # Alternate order to reduce a systematic cache/order bias.
        order = ["upstream", "rebuild"] if condition % 2 == 0 else ["rebuild", "upstream"]
        for implementation in order:
            path = OUT / f"{implementation}_{condition}.json"
            subprocess.run([sys.executable, str(Path(__file__).resolve()), "--worker", implementation,
                "--condition", str(condition), "--output", str(path)], check=True, timeout=300, cwd=ROOT)
            records.append(json.loads(path.read_text()))
    frame = pd.DataFrame(records).sort_values(["condition_index", "implementation"])
    frame.to_csv(OUT / "comparison.csv", index=False)
    comparisons = []
    for condition, rows in frame.groupby("condition_index"):
        old = rows[rows.implementation == "upstream"].iloc[0]
        new = rows[rows.implementation == "rebuild"].iloc[0]
        difference = abs(old.cfr_score_from_flux - new.cfr_score_from_flux)
        if difference > 1e-5:
            raise AssertionError(f"Condition {condition}: CFR score difference {difference} exceeds 1e-5")
        comparisons.append(f"| {new['condition']} | {old.wall_seconds:.3f} | {new.wall_seconds:.3f} | "
                           f"{old.peak_process_rss_mb:.1f} | {new.peak_process_rss_mb:.1f} | {difference:.3g} |")
    import cfrpy
    report = ["# CFRpy rebuild validation", "", f"Baseline: `{BASELINE}`; rebuilt version: `{cfrpy.__version__}`.",
        f"Slurm job: `{os.getenv('SLURM_JOB_ID', 'not set')}`. Solver: Gurobi, 2 threads, seed 0, "
        "180-second per-solve limit, MIPGap=0 and MIPGapAbs=1e-8.", "",
        "Bundled Recon1 fixed model and the first three melanoma expression columns, cutoffs (-2, 2). "
        "Model medium and all bounds remain unchanged. Each row pair is run in separate processes. "
        "Nonfinite expression scores are excluded from each condition's evidence identically for both methods; "
        "the excluded gene IDs are recorded in each JSON result. No values are imputed.", "",
        "| Condition | Upstream s | Rebuild s | Upstream peak MB | Rebuild peak MB | CFR score difference |",
        "|---|---:|---:|---:|---:|---:|", *comparisons, "",
        f"Maximum mass-balance residual: {frame.max_mass_balance_residual.max():.3g}; "
        f"maximum bound violation: {frame.max_bound_violation.max():.3g}.", "",
        "Wall time includes model copying, CFR construction, optimization and solution extraction; "
        "excludes loading inputs. Peak RSS includes imports and model/input loading, and is not isolated solver memory. "
        "These are three single runs, not a general performance guarantee. Flux vectors can differ because optima "
        "are not unique; CFR score agreement and feasibility are checked rather than exact vector equality.", "",
        "Validation demonstrates computational behavior, not biological accuracy or independent objective identifiability.", "",
        "## Provenance", ""]
    for name in ["gems/recon1_fixed.mat", "data/Melanoma-phs000452-recon1.xlsx", "src/cfrpy/core.py"]:
        report.append(f"- `{name}` SHA256: `{hashlib.sha256((ROOT/name).read_bytes()).hexdigest()}`")
    (OUT / "report.md").write_text("\n".join(report) + "\n")
    print("Validation complete: " + str(OUT / "report.md"), flush=True)


if __name__ == "__main__":
    main()
