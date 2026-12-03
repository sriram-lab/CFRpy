"""Whole-dataset apply_cfr measurement using the frozen paired-benchmark inputs."""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time
import traceback

import numpy as np
import pandas as pd


def load_benchmark(run):
    spec = importlib.util.spec_from_file_location("paired_benchmark", run / "source/benchmark_melanoma.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def batch_path(run, implementation, repeat, suffix):
    stem = f'batch_{implementation}' if repeat == 0 else f'batch_r{repeat}_{implementation}'
    return run/'reports'/f'{stem}{suffix}'


def worker(run, implementation, repeat):
    bench = load_benchmark(run)
    manifest = json.loads((run / "manifest.json").read_text())
    record = dict(implementation=implementation, repeat=repeat, mode="whole_dataset_apply_cfr", status="setup_error",
                  slurm_job_id=os.getenv("SLURM_JOB_ID"), n_expected=manifest["n_conditions"])
    try:
        import cobra
        cobra.Configuration().solver = "gurobi"
        upstream, rebuilt = bench.load_apis(run)
        api = upstream if implementation == "upstream" else rebuilt
        model = cobra.io.load_matlab_model(str(run / "inputs/recon1_fixed.mat"))
        model.solver.configuration.verbosity = 0
        with np.load(run / "inputs/expression.npz", allow_pickle=False) as data:
            values, genes, conditions = data["values"], data["gene_ids"], data["conditions"]
        finite = np.isfinite(values)
        # For this dataset the same four rows are missing in every sample.
        # Reject mixed missingness instead of silently changing sample evidence.
        if np.any(finite.any(axis=1) & ~finite.all(axis=1)):
            raise ValueError("Partial missingness requires per-sample processing; batch inputs would differ")
        keep = finite.all(axis=1) & np.isin(genes, [g.id for g in model.genes])
        frame = pd.DataFrame(values[keep], index=genes[keep], columns=conditions)
        sampler = bench.MemorySampler()
        results = None
        with sampler:
            start = time.perf_counter()
            try:
                results = api.apply_cfr(model, frame, thresh=(-2, 2), solver="gurobi", verbose=False,
                                        gurobi_params=bench.parameters_for(manifest, implementation))
            except Exception as exc:
                record.update(status="batch_error", error_type=type(exc).__name__, error=str(exc))
                traceback.print_exc()
            finally:
                elapsed = time.perf_counter()-start
        record.update(wall_seconds=elapsed, n_input_genes=len(frame),
            peak_process_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
            sampled_batch_peak_rss_mib=sampler.peak, rss_before_batch_mib=sampler.before,
            sampled_batch_rss_increase_mib=max(0., sampler.peak-sampler.before))
        if results is not None:
            record.update(status="completed", n_returned=len(results),
                          n_optimal=sum(r.solution.status == "optimal" for r in results.values()))
            differences, fluxes, names = [], [], []
            for index, name in enumerate(conditions):
                sol = results[name].solution
                if sol.status != "optimal" or not np.isfinite(sol.fluxes.to_numpy()).all():
                    continue
                flux = sol.fluxes.to_numpy()
                cold_path = run / "cases" / f"{index:03d}_{implementation}.flux.npz"
                if cold_path.exists():
                    with np.load(cold_path, allow_pickle=False) as cold:
                        if cold["reaction_ids"].tolist() != sol.fluxes.index.tolist():
                            raise ValueError("Warm/cold reaction order mismatch")
                        differences.append(bench.compare_fluxes(cold["flux"], flux, cold["exchange"])["flux_relative_l1"])
                fluxes.append(flux)
                names.append(str(name))
            if fluxes:
                np.savez_compressed(batch_path(run,implementation,repeat,'.flux.npz'), flux=np.column_stack(fluxes),
                                    conditions=np.array(names), reaction_ids=np.array([r.id for r in model.reactions]))
            record.update(n_warm_cold_comparisons=len(differences),
                warm_cold_median_relative_l1=float(np.median(differences)) if differences else None,
                warm_cold_max_relative_l1=float(max(differences)) if differences else None)
    except Exception as exc:
        record.update(status="worker_error", error_type=type(exc).__name__, error=str(exc))
        traceback.print_exc()
    bench.write_json(batch_path(run,implementation,repeat,'.json'), record)
    print(json.dumps(record), flush=True)


def run_both(run, repeats):
    bench = load_benchmark(run)
    trials = []
    for repeat in range(repeats):
        order = ['upstream','rebuild'] if repeat % 2 == 0 else ['rebuild','upstream']
        for implementation in order:
            output = batch_path(run,implementation,repeat,'.json')
            if output.exists():
                raise FileExistsError(f"Refusing to overwrite {output}")
            with (run / "logs" / f"batch_r{repeat}_{implementation}.log").open("w") as log:
                try:
                    subprocess.run([sys.executable, str(Path(__file__).resolve()), "worker", "--run-dir", str(run),
                        "--implementation", implementation, '--repeat',str(repeat)],
                        stdout=log, stderr=subprocess.STDOUT, check=True, timeout=840)
                except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as exc:
                    if not output.exists():
                        bench.write_json(output, dict(implementation=implementation, repeat=repeat,
                                                     status="process_failure", error=str(exc)))
            record=json.loads(output.read_text())
            trials.append(record)
            print(json.dumps(record), flush=True)
            bench.write_json(run/'reports/batch_progress.json', {'trials':trials})
    summaries = {}
    for name in ['upstream','rebuild']:
        rows = [r for r in trials if r['implementation']==name]
        ok = [r for r in rows if r['status']=='completed' and r.get('n_optimal')==153]
        summary = dict(n_trials=len(rows),n_completed=len(ok),status='completed' if len(ok)==len(rows) else 'incomplete')
        for key in ['wall_seconds','peak_process_rss_mib','sampled_batch_peak_rss_mib',
                    'rss_before_batch_mib','sampled_batch_rss_increase_mib']:
            if ok:
                summary[key]=float(np.median([r[key] for r in ok]))
                summary[key+'_min']=float(min(r[key] for r in ok))
                summary[key+'_max']=float(max(r[key] for r in ok))
        summary.update(n_returned=min((r.get('n_returned',0) for r in ok),default=0),
            n_optimal=min((r.get('n_optimal',0) for r in ok),default=0),
            n_warm_cold_comparisons=min((r.get('n_warm_cold_comparisons',0) for r in ok),default=0),
            warm_cold_max_relative_l1=max((r['warm_cold_max_relative_l1'] for r in ok
                                          if r.get('warm_cold_max_relative_l1') is not None),default=None))
        summaries[name]=summary
    a, b = summaries['upstream'], summaries['rebuild']
    lines = ["", "## Whole-dataset batch throughput and memory", "",
        f"{repeats} fresh processes per implementation each call apply_cfr once on all 153 samples and retain the full result dictionary. "
        "The same four entirely missing gene rows are explicitly excluded for both implementations. "
        "Input/model loading is excluded; batch preparation inside apply_cfr, solver setup, all calls and result retention are included. "
        "This measures amortized setup and memory growth across the cohort. First implementation alternates by repeat. "
        "The table reports median time/memory across successful trials; trial records and ranges are retained. "
        "Original and rebuilt numerical settings differ as documented above.", "",
        "| Metric | Original | Rebuilt |", "|---|---:|---:|", f"| Status | {a['status']} | {b['status']} |"]
    for key, label in [("n_returned","Results returned"), ("n_optimal","Optimal results"),
        ("wall_seconds","Full apply_cfr time (s)"), ("peak_process_rss_mib","Process peak RSS (MiB)"),
        ("sampled_batch_peak_rss_mib","Sampled batch peak RSS (MiB)"),
        ("warm_cold_max_relative_l1","Maximum within-method batch/fresh-process relative L1 difference")]:
        values = [record.get(key) for record in [a,b]]
        text = [f"{v:.6g}" if isinstance(v, (int,float)) else str(v) for v in values]
        lines.append(f"| {label} | {text[0]} | {text[1]} |")
    if a["status"] == b["status"] == "completed" and a.get("n_optimal") == b.get("n_optimal") == 153:
        lines += ["", f"Whole-dataset batch speedup: **{a['wall_seconds']/b['wall_seconds']:.2f}×**. "
                  f"Peak process RSS change: **{(b['peak_process_rss_mib']/a['peak_process_rss_mib']-1)*100:+.1f}%**."]
    for record in [a,b]:
        if "error" in record:
            lines.append(f"- {record['implementation']} batch error: {record['error']}")
    lines += ['', '| Trial | Original time (s) | Rebuilt time (s) | Original peak RSS (MiB) | Rebuilt peak RSS (MiB) |',
              '|---|---:|---:|---:|---:|']
    for repeat in range(repeats):
        r = {x['implementation']:x for x in trials if x['repeat']==repeat}
        if all(r[name]['status']=='completed' for name in ['upstream','rebuild']):
            lines.append(f"| {repeat+1} | {r['upstream']['wall_seconds']:.3f} | {r['rebuild']['wall_seconds']:.3f} | "
                         f"{r['upstream']['peak_process_rss_mib']:.3f} | {r['rebuild']['peak_process_rss_mib']:.3f} |")
    # Rewrite this run's batch section only once, including the trial table.
    report = run/'reports/report.md'
    text = report.read_text() if report.exists() else ''
    marker = '\n## Whole-dataset batch throughput and memory'
    report.write_text(text.split(marker)[0]+'\n'.join(lines)+'\n')
    bench.write_json(run / "reports/batch_summary.json", {"upstream":a, "rebuild":b, 'trials':trials})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["worker","run-both"])
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--implementation", choices=["upstream","rebuild"])
    parser.add_argument('--repeat',type=int,default=0)
    parser.add_argument('--repeats',type=int,default=3)
    args = parser.parse_args()
    if args.mode == "worker":
        worker(args.run_dir.resolve(), args.implementation, args.repeat)
    else:
        run_both(args.run_dir.resolve(), args.repeats)
