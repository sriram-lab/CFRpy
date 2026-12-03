"""Full paired melanoma benchmark. Execute solves and reports with reviewed Slurm scripts."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import resource
import shutil
import socket
import subprocess
import sys
import threading
import time
import traceback
import warnings

import numpy as np
import pandas as pd

BASELINE = "1eb82af"
PARAMS = {"Threads": 2, "TimeLimit": 180, "MIPGap": 0, "MIPGapAbs": 1e-8, "Seed": 0}
SCORE_TOL = 1e-9
FEASIBILITY_TOL = 1e-6
ACTIVITY_TOL = 1e-6


def parameters_for(manifest, implementation):
    return manifest.get('parameters_by_implementation', {}).get(implementation, manifest['parameters'])


def write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compare_fluxes(old: np.ndarray, new: np.ndarray, exchange: np.ndarray) -> dict:
    """Paired metrics, with explicit handling of zeros and constant vectors."""
    old, new = np.asarray(old, dtype=float), np.asarray(new, dtype=float)
    exchange = np.asarray(exchange, dtype=bool)
    if old.ndim != 1 or old.shape != new.shape or exchange.shape != old.shape:
        raise ValueError("Flux vectors and exchange mask must be aligned one-dimensional arrays")
    if not len(old) or not np.isfinite(old).all() or not np.isfinite(new).all():
        raise ValueError("Flux vectors must be nonempty and finite")
    difference = np.abs(old - new)
    active_old, active_new = np.abs(old) > ACTIVITY_TOL, np.abs(new) > ACTIVITY_TOL
    active_union, active_both = active_old | active_new, active_old & active_new
    agreement = difference <= 1e-6 + 1e-4 * np.maximum(np.abs(old), np.abs(new))

    def relative_l1(a, b):
        denominator = max(np.abs(a).sum(), np.abs(b).sum())
        return float(np.abs(a-b).sum()/denominator) if denominator else 0.

    def correlation(a, b):
        if len(a) < 2 or np.std(a) == 0 or np.std(b) == 0:
            return None
        return float(np.corrcoef(a, b)[0, 1])

    norm_old, norm_new = np.linalg.norm(old), np.linalg.norm(new)
    cosine = float(old @ new/(norm_old*norm_new)) if norm_old and norm_new else float(norm_old == norm_new)
    return dict(flux_mae=float(difference.mean()), flux_rmse=float(np.sqrt(np.mean(difference**2))),
        flux_max_abs_difference=float(difference.max()), flux_relative_l1=relative_l1(old, new),
        flux_relative_l2=float(np.linalg.norm(old-new)/max(norm_old, norm_new)) if max(norm_old, norm_new) else 0.,
        flux_pearson=correlation(old, new), active_flux_pearson=correlation(old[active_union], new[active_union]),
        flux_cosine=cosine, n_active_union=int(active_union.sum()),
        activity_jaccard=float(active_both.sum()/active_union.sum()) if active_union.any() else 1.,
        sign_flip_count=int(((np.sign(old) != np.sign(new)) & active_both).sum()),
        flux_agreement_fraction=float(agreement.mean()),
        active_flux_agreement_fraction=float(agreement[active_union].mean()) if active_union.any() else 1.,
        exchange_relative_l1=relative_l1(old[exchange], new[exchange]),
        exchange_max_abs_difference=float(difference[exchange].max()) if exchange.any() else 0.)


def current_rss_mib() -> float:
    pages = int(Path("/proc/self/statm").read_text().split()[1])
    return pages * os.sysconf("SC_PAGE_SIZE") / 1024**2


class MemorySampler:
    """10 ms Linux RSS sampling around the CFR API call, shared by both methods."""
    def __init__(self):
        self.before = current_rss_mib()
        self.peak = self.before
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._sample, daemon=True)

    def _sample(self):
        while not self.stop.wait(.01):
            self.peak = max(self.peak, current_rss_mib())

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.peak = max(self.peak, current_rss_mib())
        self.stop.set()
        self.thread.join()


def prepare(repo: Path, run: Path, shards: int, frozen_inputs: Path | None = None,
            accuracy_reference: Path | None = None) -> None:
    if run.exists():
        raise FileExistsError(f"Refusing to overwrite existing run {run}")
    for directory in ["inputs", "source/rebuild", "cases", "logs", "reports"]:
        (run / directory).mkdir(parents=True, exist_ok=True)
    shutil.copytree(repo / "src/cfrpy", run / "source/rebuild/cfrpy",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    (run / "source/upstream_cfr_suite.py").write_bytes(
        subprocess.check_output(["git", "show", f"{BASELINE}:cfr_suite.py"], cwd=repo))
    shutil.copy2(Path(__file__).resolve(), run / "source/benchmark_melanoma.py")
    shutil.copy2(repo/'scripts/benchmark_melanoma_batch.py', run/'source/benchmark_melanoma_batch.py')
    for name in ["benchmark_melanoma.sbat", "report_melanoma.sbat", "benchmark_melanoma_batch.sbat"]:
        shutil.copy2(repo / "scripts/hpc" / name, run / "source" / name)
    model_path = run / "inputs/recon1_fixed.mat"
    expression_path = run / "inputs/Melanoma-phs000452-recon1.xlsx"
    shutil.copy2((frozen_inputs/'inputs/recon1_fixed.mat') if frozen_inputs else repo/'gems/recon1_fixed.mat', model_path)
    shutil.copy2((frozen_inputs/'inputs/Melanoma-phs000452-recon1.xlsx') if frozen_inputs else repo/'data/Melanoma-phs000452-recon1.xlsx', expression_path)
    expression = pd.read_excel(expression_path, index_col=0)
    expression.index = expression.index.map(str)
    expression.columns = expression.columns.map(str)
    if not expression.index.is_unique or not expression.columns.is_unique or expression.empty:
        raise ValueError("Input gene IDs and sample names must be unique and nonempty")
    values = expression.to_numpy(dtype=float)
    np.savez_compressed(run / "inputs/expression.npz", values=values,
        gene_ids=np.array(expression.index, dtype=str), conditions=np.array(expression.columns, dtype=str))
    if frozen_inputs:
        shutil.copy2(frozen_inputs/'inputs/expression.npz', run/'inputs/expression.npz')
        previous = json.loads((frozen_inputs/'manifest.json').read_text())
        for path, digest in previous['input_hashes'].items():
            assert sha256(run/path) == digest, path
    if accuracy_reference:
        (run/'reference').mkdir()
        records = json.loads((accuracy_reference/'cohort_progress.json').read_text())['results']
        reference_records = [r for r in records if r['implementation']=='rebuild']
        assert len(reference_records) == expression.shape[1] and all(r['status']==2 for r in reference_records)
        write_json(run/'reference/scores.json', {'records':reference_records, 'source':str(accuracy_reference)})
        for i in range(expression.shape[1]):
            shutil.copy2(accuracy_reference/'cohort'/f'{i:03d}_rebuild.npz', run/'reference'/f'{i:03d}.npz')
    from importlib.metadata import version
    manifest = dict(repo_root=str(repo), run_dir=str(run), baseline=BASELINE,
        git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip(),
        n_conditions=expression.shape[1], n_input_genes=expression.shape[0], conditions=expression.columns.tolist(),
        n_shards=shards, parameters=PARAMS,
        parameters_by_implementation={'upstream':PARAMS, 'rebuild':{'Threads':2,'TimeLimit':180,'Seed':0}},
        rebuild_numerical_defaults={'objective_scale':1e6,'FeasibilityTol':1e-9,'OptimalityTol':1e-9,
            'IntFeasTol':1e-9,'MIPGap':0,'MIPGapAbs_original_units':1e-10},
        frozen_inputs=str(frozen_inputs) if frozen_inputs else None,
        reference_hashes={str(p.relative_to(run)):sha256(p) for p in sorted((run/'reference').glob('*')) if p.is_file()},
        thresholds=[-2, 2], n_nonfinite=int((~np.isfinite(values)).sum()),
        score_tolerance=SCORE_TOL, feasibility_tolerance=FEASIBILITY_TOL, flux_activity_tolerance=ACTIVITY_TOL,
        python=platform.python_version(), packages={p:version(p) for p in ["cobra","optlang","numpy","pandas","scipy","gurobipy"]},
        source_hashes={str(p.relative_to(run)):sha256(p) for p in sorted((run / "source").rglob("*")) if p.is_file()},
        input_hashes={str(p.relative_to(run)):sha256(p) for p in sorted((run / "inputs").iterdir())},
        design="One fresh process per implementation/sample, paired on the same array task; alternating order within each shard.")
    write_json(run / "manifest.json", manifest)
    print(json.dumps({"run_dir": str(run), "conditions": manifest["n_conditions"], "shards": shards,
                      "planned_solves": 2*manifest["n_conditions"]}), flush=True)


def load_apis(run: Path):
    sys.path.insert(0, str(run / "source/rebuild"))
    import cfrpy
    assert Path(cfrpy.__file__).resolve().is_relative_to(run)
    spec = importlib.util.spec_from_file_location("frozen_upstream", run / "source/upstream_cfr_suite.py")
    upstream = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = upstream
    spec.loader.exec_module(upstream)
    return upstream, cfrpy


def worker(run: Path, implementation: str, condition: int) -> None:
    """A failure is recorded as a result so difficult samples are never dropped."""
    manifest = json.loads((run / "manifest.json").read_text())
    output = run / "cases" / f"{condition:03d}_{implementation}.json"
    record = dict(implementation=implementation, condition_index=condition,
        condition=manifest["conditions"][condition], host=socket.gethostname(),
        slurm_job_id=os.getenv("SLURM_JOB_ID"), slurm_array_task_id=os.getenv("SLURM_ARRAY_TASK_ID"),
        status="setup_error", wall_seconds=None)
    try:
        import cobra
        from cobra.util.array import create_stoichiometric_matrix
        cobra.Configuration().solver = "gurobi"
        upstream, rebuilt = load_apis(run)
        api = upstream if implementation == "upstream" else rebuilt
        model = cobra.io.load_matlab_model(str(run / "inputs/recon1_fixed.mat"))
        model.solver.configuration.verbosity = 0
        assert model.objective.direction == "max"
        with np.load(run / "inputs/expression.npz", allow_pickle=False) as data:
            genes = data["gene_ids"]
            column = data["values"][:, condition]
        matched = np.isin(genes, [g.id for g in model.genes])
        finite = np.isfinite(column)
        observed = matched & finite
        if not observed.any():
            raise ValueError("No finite matched gene scores")
        on = genes[observed & (column > 2)].tolist()
        off = genes[observed & (column < -2)].tolist()
        on_rxns = rebuilt.get_reactions(model, on, "on", verbose=False)
        off_rxns = sorted(set(rebuilt.get_reactions(model, off, "off", verbose=False)) - set(on_rxns))
        assert sorted(upstream.get_reactions(model, on, "on", verbose=False)) == on_rxns
        assert sorted(set(upstream.get_reactions(model, off, "off", verbose=False))-set(on_rxns)) == off_rxns
        record.update(n_input_genes=len(genes), n_matched_genes=int(matched.sum()), n_observed_genes=int(observed.sum()),
            excluded_nonfinite_gene_ids=genes[matched & ~finite].tolist(), n_unmatched_genes=int((~matched).sum()),
            n_on_genes=len(on), n_off_genes=len(off), n_on_reactions=len(on_rxns), n_off_reactions=len(off_rxns),
            n_reactions=len(model.reactions), n_metabolites=len(model.metabolites))
        sampler = MemorySampler()
        solution = None
        error = None
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with sampler:
                start = time.perf_counter()
                try:
                    solution = api.cfr_optimize(model, on_list=on, off_list=off, solver="gurobi",
                        verbose=False, gurobi_params=parameters_for(manifest, implementation))
                except Exception as exc:
                    error = exc
                finally:
                    elapsed = time.perf_counter()-start
            record["warnings"] = [str(w.message) for w in caught]
        record.update(wall_seconds=elapsed, peak_process_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
            rss_before_cfr_mib=sampler.before, sampled_cfr_peak_rss_mib=sampler.peak,
            sampled_cfr_rss_increase_mib=max(0., sampler.peak-sampler.before))
        if error is not None:
            record.update(status="solver_error", error_type=type(error).__name__, error=str(error))
        else:
            record["status"] = solution.status
            if solution.status == "optimal" and np.isfinite(solution.fluxes.to_numpy()).all():
                ids = [r.id for r in model.reactions]
                if solution.fluxes.index.tolist() != ids:
                    raise ValueError("Solver output reaction order differs from model")
                flux = solution.fluxes
                matrix = create_stoichiometric_matrix(model, array_type="lil").tocsr()
                residual = float(np.max(np.abs(matrix @ flux.to_numpy()), initial=0))
                bound_error = max(0., max(r.lower_bound-flux[r.id] for r in model.reactions),
                                  max(flux[r.id]-r.upper_bound for r in model.reactions))
                score = float(solution.objective_value + .01*(flux.loc[on_rxns].abs() >= .001-1e-7).sum()
                              - .01*flux.loc[off_rxns].abs().sum() - 1e-6*flux.drop(off_rxns).abs().sum())
                record.update(objective=float(solution.objective_value), cfr_score_from_flux=score,
                    max_mass_balance_residual=residual, max_bound_violation=float(bound_error),
                    feasible=residual <= FEASIBILITY_TOL and bound_error <= FEASIBILITY_TOL)
                record.update(getattr(solution, "diagnostics", {}))
                record['effective_requested_parameters'] = parameters_for(manifest, implementation)
                if implementation == 'upstream':
                    # Capture native score after timing and peak-RSS measurement;
                    # retain the unmodified baseline's normal Solution API cost.
                    native = api.cfr_optimize(model, on_list=on, off_list=off, solver='gurobi', verbose=False,
                        gurobi_params=parameters_for(manifest, implementation), return_var='model')
                    try:
                        replay = np.asarray(native.getAttr('X'))[:len(ids)]
                        error = float(np.max(np.abs(replay-flux.to_numpy())))
                        record['native_score_replay_max_flux_difference'] = error
                        if native.Status != 2 or error > 1e-9:
                            raise ValueError('Untimed native replay does not match measured baseline flux')
                        record.update(cfr_score=float(native.ObjVal), cfr_objective_bound=float(native.ObjBound),
                            mip_gap=float(native.MIPGap), cfr_absolute_gap=abs(float(native.ObjVal-native.ObjBound)),
                            objective_scale=1., feasibility_tolerance=float(native.Params.FeasibilityTol),
                            optimality_tolerance=float(native.Params.OptimalityTol))
                    finally:
                        native.dispose()
                exchanges = {r.id for r in model.exchanges}
                if (run/'reference/scores.json').exists():
                    with np.load(run/'reference'/f'{condition:03d}.npz') as reference:
                        assert reference['reaction_ids'].tolist() == ids
                        reference_metrics = compare_fluxes(reference['flux'], flux.to_numpy(),
                            np.array([r in exchanges for r in ids]))
                    reference_records = json.loads((run/'reference/scores.json').read_text())['records']
                    gold = next(r for r in reference_records if r['condition_index']==condition)
                    record.update(reference_score=gold['objective'],
                        score_difference_from_reference=record['cfr_score']-gold['objective'],
                        reference_exchange_relative_l1=reference_metrics['exchange_relative_l1'],
                        reference_flux_relative_l1=reference_metrics['flux_relative_l1'])
                exchanges = {r.id for r in model.exchanges}
                np.savez_compressed(output.with_suffix(".flux.npz"), flux=flux.to_numpy(),
                                    reaction_ids=np.array(ids, dtype=str), exchange=np.array([r in exchanges for r in ids]))
            elif solution.status == "optimal":
                record["status"] = "nonfinite_solution"
    except Exception as exc:
        record.update(status="worker_error", error_type=type(exc).__name__, error=str(exc))
        traceback.print_exc()
    write_json(output, record)
    print(json.dumps({k:record[k] for k in ["condition", "implementation", "status", "wall_seconds"]}), flush=True)


def shard(run: Path, shard_index: int) -> None:
    manifest = json.loads((run / "manifest.json").read_text())
    if not 0 <= shard_index < manifest["n_shards"]:
        raise ValueError("Invalid shard index")
    for ordinal, condition in enumerate(range(shard_index, manifest["n_conditions"], manifest["n_shards"])):
        order = ["upstream", "rebuild"] if (ordinal+shard_index) % 2 == 0 else ["rebuild", "upstream"]
        for position, implementation in enumerate(order):
            output = run / "cases" / f"{condition:03d}_{implementation}.json"
            if output.exists():
                print(f"Resuming: retaining {output.name}", flush=True)
                continue
            with (run / "logs" / f"{condition:03d}_{implementation}.log").open("w") as log:
                started = time.perf_counter()
                try:
                    result = subprocess.run([sys.executable, str(run / "source/benchmark_melanoma.py"),
                        "worker", "--run-dir", str(run), "--implementation", implementation,
                        "--condition", str(condition)], stdout=log, stderr=subprocess.STDOUT, timeout=480)
                    status = "worker_failed" if result.returncode else "missing_record"
                except subprocess.TimeoutExpired:
                    status = "process_timeout"
            if not output.exists():
                write_json(output, dict(implementation=implementation, condition_index=condition,
                    condition=manifest["conditions"][condition], status=status, wall_seconds=None,
                    process_seconds=time.perf_counter()-started, host=socket.gethostname()))
            record = json.loads(output.read_text())
            record["pair_run_position"] = position
            write_json(output, record)
            print(json.dumps({k:record.get(k) for k in ["condition_index","condition","implementation","status","wall_seconds"]}), flush=True)
    print(f"Shard {shard_index} complete", flush=True)


def report(run: Path) -> None:
    manifest = json.loads((run / "manifest.json").read_text())
    for path, checksum in {**manifest["source_hashes"], **manifest["input_hashes"], **manifest.get('reference_hashes',{})}.items():
        if sha256(run/path) != checksum:
            raise ValueError(f"Frozen benchmark input changed: {path}")
    records = []
    for condition in range(manifest["n_conditions"]):
        for implementation in ["upstream", "rebuild"]:
            records.append(json.loads((run / "cases" / f"{condition:03d}_{implementation}.json").read_text()))
    runs = pd.DataFrame(records)
    runs.to_csv(run / "reports/runs.csv", index=False)
    pairs = []
    for condition in range(manifest["n_conditions"]):
        a, b = [records[2*condition+i] for i in [0, 1]]
        pair = dict(condition_index=condition, condition=a["condition"], upstream_status=a["status"], rebuild_status=b["status"])
        for implementation, record in [("upstream",a), ("rebuild",b)]:
            for key in ["wall_seconds","peak_process_rss_mib","sampled_cfr_peak_rss_mib","rss_before_cfr_mib",
                        "sampled_cfr_rss_increase_mib", "objective", "cfr_score_from_flux", "feasible",
                        "max_mass_balance_residual", "max_bound_violation", 'cfr_score', 'cfr_absolute_gap',
                        'score_difference_from_reference','reference_exchange_relative_l1','reference_flux_relative_l1']:
                pair[f"{implementation}_{key}"] = record.get(key)
        if a["status"] == b["status"] == "optimal":
            with np.load(run / "cases" / f"{condition:03d}_upstream.flux.npz", allow_pickle=False) as af, \
                 np.load(run / "cases" / f"{condition:03d}_rebuild.flux.npz", allow_pickle=False) as bf:
                if not np.array_equal(af["reaction_ids"], bf["reaction_ids"]) or not np.array_equal(af["exchange"],bf["exchange"]):
                    raise ValueError(f"Reaction/mask misalignment for {condition}")
                pair.update(compare_fluxes(af["flux"], bf["flux"], af["exchange"]))
            pair.update(speedup=a["wall_seconds"]/b["wall_seconds"],
                peak_memory_ratio=b["peak_process_rss_mib"]/a["peak_process_rss_mib"],
                objective_abs_difference=abs(a["objective"]-b["objective"]),
                cfr_score_abs_difference=abs(a["cfr_score"]-b["cfr_score"]))
            pair["cfr_score_agrees"] = pair["cfr_score_abs_difference"] <= SCORE_TOL
        pairs.append(pair)
    paired = pd.DataFrame(pairs)
    paired.to_csv(run / "reports/paired.csv", index=False)
    successful = paired[(paired.upstream_status == "optimal") & (paired.rebuild_status == "optimal")]
    if successful.empty:
        raise RuntimeError("No paired optimal solutions; inspect runs.csv")
    per_implementation = {}
    for implementation, group in runs.groupby("implementation"):
        optimal = group[group.status == "optimal"]
        per_implementation[implementation] = dict(n_attempted=len(group), n_optimal=len(optimal),
            n_feasible=int(optimal.feasible.sum()), status_counts=group.status.value_counts().to_dict(),
            total_recorded_cfr_seconds=float(group.wall_seconds.sum()),
            median_cfr_seconds=float(optimal.wall_seconds.median()), p95_cfr_seconds=float(optimal.wall_seconds.quantile(.95)),
            max_cfr_seconds=float(optimal.wall_seconds.max()),
            median_peak_process_rss_mib=float(optimal.peak_process_rss_mib.median()),
            max_peak_process_rss_mib=float(optimal.peak_process_rss_mib.max()),
            median_sampled_cfr_peak_rss_mib=float(optimal.sampled_cfr_peak_rss_mib.median()),
            median_sampled_cfr_rss_increase_mib=float(optimal.sampled_cfr_rss_increase_mib.median()))
    summary = dict(n_conditions=manifest["n_conditions"], n_paired_optimal=len(successful),
        per_implementation=per_implementation, n_rebuild_faster=int((successful.speedup > 1).sum()),
        median_paired_speedup=float(successful.speedup.median()), p10_paired_speedup=float(successful.speedup.quantile(.1)),
        p90_paired_speedup=float(successful.speedup.quantile(.9)),
        pooled_paired_speedup=float(successful.upstream_wall_seconds.sum()/successful.rebuild_wall_seconds.sum()),
        n_score_agreement=int(successful.cfr_score_agrees.sum()), max_score_difference=float(successful.cfr_score_abs_difference.max()),
        median_flux_relative_l1=float(successful.flux_relative_l1.median()), p95_flux_relative_l1=float(successful.flux_relative_l1.quantile(.95)),
        max_flux_relative_l1=float(successful.flux_relative_l1.max()), median_flux_cosine=float(successful.flux_cosine.median()),
        median_active_flux_agreement=float(successful.active_flux_agreement_fraction.median()),
        median_exchange_relative_l1=float(successful.exchange_relative_l1.median()),
        max_exchange_relative_l1=float(successful.exchange_relative_l1.max()),
        n_any_sign_flip=int((successful.sign_flip_count > 0).sum()),
        max_mass_balance_residual=float(runs.max_mass_balance_residual.max()),
        max_bound_violation=float(runs.max_bound_violation.max()))
    write_json(run / "reports/summary.json", summary)
    make_figure(successful, run)
    a, b = per_implementation["upstream"], per_implementation["rebuild"]
    lines = ["# Full melanoma CFRpy benchmark after numerical accuracy fixes", "", f"Run: `{run}`. Baseline: `{manifest['baseline']}`. "
        f"Frozen source and input fingerprints: `manifest.json`. {manifest['n_conditions']} samples; "
        f"{len(runs)} attempted solves; {len(successful)} paired optimal solutions.", "",
        'The original uses the previous benchmark settings; the updated rebuild uses its new accuracy defaults. '
        'This is an end-to-end implementation comparison with improved numerical accuracy, not an equal-tolerance speed comparison. '
        'Objective weights, inputs and constraints are unchanged. Flux validation against independently scaled, '
        'certified reference solutions is reported separately from differences against the less accurate original.', '',
        "## Runtime and memory", "", "| Metric | Original | Rebuilt |", "|---|---:|---:|"]
    for label, key, digits in [("Optimal / attempted", None, 0), ("Recorded CFR time, sum (s)","total_recorded_cfr_seconds",2),
        ("Median CFR time (s)","median_cfr_seconds",3), ("95th percentile CFR time (s)","p95_cfr_seconds",3),
        ("Maximum CFR time (s)","max_cfr_seconds",3), ("Median process peak RSS (MiB)","median_peak_process_rss_mib",1),
        ("Maximum process peak RSS (MiB)","max_peak_process_rss_mib",1),
        ("Median sampled CFR-phase peak RSS (MiB)","median_sampled_cfr_peak_rss_mib",1),
        ("Median sampled CFR-phase RSS increase (MiB)","median_sampled_cfr_rss_increase_mib",1)]:
        if key is None:
            lines.append(f"| {label} | {a['n_optimal']}/{a['n_attempted']} | {b['n_optimal']}/{b['n_attempted']} |")
        else:
            lines.append(f"| {label} | {a[key]:.{digits}f} | {b[key]:.{digits}f} |")
    lines += ["", f"Median paired speedup: **{summary['median_paired_speedup']:.2f}×**; "
        f"10th–90th percentile: {summary['p10_paired_speedup']:.2f}–{summary['p90_paired_speedup']:.2f}×. "
        f"Pooled paired speedup (sum original / sum rebuilt): **{summary['pooled_paired_speedup']:.2f}×**. "
        f"Rebuilt faster in {summary['n_rebuild_faster']}/{len(successful)} paired cases.", "",
        "## Flux consistency", "",
        f"- Native CFR scores agree within absolute {SCORE_TOL:g} in {summary['n_score_agreement']}/{len(successful)} pairs; "
        f"maximum difference {summary['max_score_difference']:.4g}.",
        f"- Feasibility checks pass in {a['n_feasible']}/{a['n_optimal']} original and {b['n_feasible']}/{b['n_optimal']} rebuilt optimal solves. "
        f"Maximum mass-balance residual {summary['max_mass_balance_residual']:.4g}; bound violation {summary['max_bound_violation']:.4g}.",
        f"- Relative L1 flux difference: median {summary['median_flux_relative_l1']:.4g}, "
        f"95th percentile {summary['p95_flux_relative_l1']:.4g}, maximum {summary['max_flux_relative_l1']:.4g}.",
        f"- Median cosine similarity: {summary['median_flux_cosine']:.6f}. Median agreement among active-union reactions: "
        f"{summary['median_active_flux_agreement']:.1%}.",
        f"- Exchange-flux relative L1 difference: median {summary['median_exchange_relative_l1']:.4g}, "
        f"maximum {summary['max_exchange_relative_l1']:.4g}. {summary['n_any_sign_flip']} pairs contain at least one sign reversal "
        "among reactions active in both outputs.", "",
        "Relative L1 is sum(|v_original−v_rebuilt|) / max(sum|v_original|, sum|v_rebuilt|). "
        "A reaction is active when |v| > 1e-6. Reaction-level agreement uses absolute 1e-6 plus relative 1e-4 tolerance. "
        "The active-union statistic excludes shared zeros. Matching CFR scores and feasibility do not imply identical flux vectors "
        "or experimentally validated fluxes; alternate optima and numerical tolerances can produce different flux distributions.", "",
        "## Largest flux differences", "", "| Sample | Relative L1 | Cosine | Score difference | Maximum flux difference |",
        "|---|---:|---:|---:|---:|"]
    for _, row in successful.nlargest(10, "flux_relative_l1").iterrows():
        lines.append(f"| {row['condition']} | {row.flux_relative_l1:.4g} | {row.flux_cosine:.5f} | "
                     f"{row.cfr_score_abs_difference:.3g} | {row.flux_max_abs_difference:.4g} |")
    failures = runs[runs.status != "optimal"]
    lines += ["", "## Failures and scope", "", f"Non-optimal/error results: {len(failures)}; all are retained in runs.csv."]
    for _, row in failures.iterrows():
        lines.append(f"- {row['condition']} / {row.implementation}: {row.status}; {row.get('error', '')}")
    mismatches = successful[~successful.cfr_score_agrees.astype(bool)]
    for _, row in mismatches.iterrows():
        lines.append(f"- Legacy-original vs updated native score difference: {row['condition']} ({row.cfr_score_abs_difference:.4g}); compare with the accuracy reference below.")
    lines += ["", "## Experimental design", "",
        "- All columns of the bundled Recon1 melanoma table; fixed Recon1 GEM and unmodified medium/bounds. "
        "Thresholds (-2, 2); default CFR weights/epsilons, weighted L1 enabled. Nonfinite expression scores are excluded per sample "
        "identically for both methods, with gene IDs recorded; no imputation.",
        "- One fresh child process per implementation and sample. Both implementations are imported before measurement. "
        "Each pair runs on the same Slurm array task, with alternating first implementation within each shard. "
        "Source and input snapshots are immutable and fingerprinted; no algorithm edits during measurement.",
        "- Gurobi: two threads, seed 0, 180 s solve limit for both. Original: MIPGap=0, MIPGapAbs=1e-8, "
        "default primal/dual tolerances. Rebuild: 1e-9 primal/dual/integer tolerances, MIPGap=0, "
        "MIPGapAbs=1e-10 in original units and a whole-objective multiplier of 1e6. "
        "A separate 480 s process cap includes an untimed original-native replay to obtain its full solver objective. "
        "No solver substitution. Eight shards, at most two concurrent; each requests one Gurobi license.",
        "- CFR wall time measures the standard cfr_optimize call, including construction, optimization, and its normal output/diagnostics. "
        "Common input loading, benchmark-only GPR verification, external feasibility checks and output writing are excluded. "
        "Expression Excel parsing is performed once during preparation and cached losslessly in NPZ for both versions.",
        "- Process peak RSS is Linux ru_maxrss observed immediately after CFR, including interpreter/imports and input loading. "
        "CFR-phase RSS is sampled every 10 ms; brief peaks may be missed. Peak-minus-before measures resident growth, not total allocation. "
        "Memory is not the Slurm reservation or solver-only memory.",
        "- Each pair has one timing observation. Across-sample distributions do not measure repeated-run timing variance. "
        "Sums are serial-equivalent measured CFR time, not the parallel job's elapsed time. Timing summaries of optimal runs and "
        "paired speedups exclude nonoptimal results, whose status and recorded runtime remain visible separately.",
        "- This compares the current rebuilt Gurobi path with the original implementation on this GEM/data pair. "
        "It does not establish speedups for GLPK, arbitrary custom-constraint models or other GEMs.", "",
        "## Artifacts", "", "- `runs.csv`: every attempted solve, status, time, memory and feasibility diagnostics.",
        "- `paired.csv`: per-sample paired performance and flux metrics.",
        "- `summary.json`: aggregate metrics.", "- `overview.png` / `overview.svg`: comparison figure.",
        "- `../cases/*.flux.npz`: aligned reaction-level solutions; `../logs/`: per-solve logs.",
        "- `../manifest.json` and `../source/`: exact input/source snapshots and settings."]
    (run / "reports/report.md").write_text("\n".join(lines) + "\n")
    if 'score_difference_from_reference' in runs:
        accuracy = {}
        lines = ['', '## Validation against high-accuracy references', '',
            'References are the earlier explicitly scaled, tight-tolerance rebuilt native MILPs: all 153 '
            'certified optimal. Their vectors and scores are frozen and fingerprinted in reference/. '
            'Internal flux differences can remain because the optimum is not unique.', '',
            '| Implementation | Max absolute score difference | Max exchange relative L1 | Median total-flux relative L1 |',
            '|---|---:|---:|---:|']
        for name, group in runs[runs.status=='optimal'].groupby('implementation'):
            accuracy[name]=dict(n=len(group), max_absolute_score_difference=float(group.score_difference_from_reference.abs().max()),
                max_exchange_relative_l1=float(group.reference_exchange_relative_l1.max()),
                median_flux_relative_l1=float(group.reference_flux_relative_l1.median()),
                max_absolute_gap=float(group.cfr_absolute_gap.max()))
            row=accuracy[name]
            lines.append(f"| {name} | {row['max_absolute_score_difference']:.6g} | {row['max_exchange_relative_l1']:.6g} | {row['median_flux_relative_l1']:.6g} |")
        with (run/'reports/report.md').open('a') as f:
            f.write('\n'.join(lines)+'\n')
        write_json(run/'reports/accuracy.json',accuracy)
    print(json.dumps(summary, indent=2), flush=True)


def make_figure(paired: pd.DataFrame, run: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), constrained_layout=True)
    for ax, x, y, label in [(axes[0,0], "upstream_wall_seconds", "rebuild_wall_seconds", "CFR wall time (s)"),
                            (axes[0,1], "upstream_peak_process_rss_mib", "rebuild_peak_process_rss_mib", "Process peak RSS (MiB)")]:
        ax.scatter(paired[x], paired[y], s=18, alpha=.65, color="#2463a6")
        lo, hi = min(paired[x].min(), paired[y].min()), max(paired[x].max(), paired[y].max())
        ax.plot([lo, hi], [lo, hi], "--", color="#555555", linewidth=1)
        ax.set(xlabel=f"Original {label}", ylabel=f"Rebuilt {label}")
        if "seconds" in x:
            ax.set_xscale("log"); ax.set_yscale("log")
        ax.grid(alpha=.15)
    axes[1,0].hist(paired.flux_relative_l1, bins=24, color="#2463a6", edgecolor="white")
    axes[1,0].set(xlabel="Relative L1 flux difference", ylabel="Samples")
    axes[1,1].scatter(paired.flux_relative_l1, np.maximum(paired.cfr_score_abs_difference, 1e-12), s=18, alpha=.65, color="#2463a6")
    axes[1,1].axhline(SCORE_TOL, color="#be4b35", linestyle="--", label="Score agreement tolerance")
    axes[1,1].set(xlabel="Relative L1 flux difference", ylabel="Absolute CFR score difference", yscale="log")
    axes[1,1].legend(fontsize=8)
    fig.suptitle(f"CFRpy · full melanoma comparison · {len(paired)} paired optimal samples")
    fig.savefig(run / "reports/overview.png", dpi=180)
    fig.savefig(run / "reports/overview.svg")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["prepare","worker","shard","report"])
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--shards", type=int, default=8)
    parser.add_argument("--frozen-inputs", type=Path)
    parser.add_argument("--accuracy-reference", type=Path)
    parser.add_argument("--shard", type=int)
    parser.add_argument("--condition", type=int)
    parser.add_argument("--implementation", choices=["upstream","rebuild"])
    args = parser.parse_args()
    run = args.run_dir.resolve()
    if args.mode == "prepare":
        prepare(args.repo_root.resolve(), run, args.shards,
                args.frozen_inputs.resolve() if args.frozen_inputs else None,
                args.accuracy_reference.resolve() if args.accuracy_reference else None)
    elif args.mode == "worker":
        worker(run, args.implementation, args.condition)
    elif args.mode == "shard":
        shard(run, args.shard)
    else:
        report(run)


if __name__ == "__main__":
    main()
