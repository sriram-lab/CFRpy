"""CSV/TSV transcriptomics to continuous reaction fluxes."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import cobra
import pandas as pd

from .core import apply_cfr, get_fluxes, summarize
from .io import load_model


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--expression", required=True, type=Path, help="Genes in rows, log-fold changes in columns")
    parser.add_argument("--output", required=True, type=Path, help="Output flux CSV; accompanying diagnostics and provenance are added")
    parser.add_argument("--solver", choices=["glpk", "gurobi"], default="glpk")
    parser.add_argument("--lower-threshold", type=float, default=-2)
    parser.add_argument("--upper-threshold", type=float, default=2)
    parser.add_argument("--timeout", type=float)
    parser.add_argument("--objective-scale", type=float,
                        help="Positive whole-objective multiplier; default 1e6 for Gurobi, 1 for GLPK")
    parser.add_argument("--variable-name", help="Model variable inside a MATLAB file")
    args = parser.parse_args(argv)
    diagnostics = args.output.with_suffix(".diagnostics.csv")
    provenance = args.output.with_suffix(".provenance.json")
    if any(path.exists() for path in (args.output, diagnostics, provenance)):
        parser.error("An output already exists; choose a new --output path")
    cobra.Configuration().solver = args.solver
    model = load_model(args.model, args.variable_name)
    sep = "\t" if args.expression.suffix.lower() in {".tsv", ".txt"} else ","
    data = pd.read_csv(args.expression, sep=sep, index_col=0)
    # pandas may parse all-numeric gene IDs as integers; COBRA IDs are strings.
    data.index = data.index.map(str)
    results = apply_cfr(model, data, thresh=(args.lower_threshold, args.upper_threshold),
                        solver=args.solver, timeout=args.timeout, objective_scale=args.objective_scale, verbose=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    get_fluxes(results).to_csv(args.output)
    summarize(results).to_csv(diagnostics)
    from . import __version__
    record = dict(cfrpy_version=__version__, cobra_version=cobra.__version__, solver=args.solver,
                  thresholds=[args.lower_threshold, args.upper_threshold], timeout=args.timeout,
                  model=str(args.model.resolve()), expression=str(args.expression.resolve()),
                  model_sha256=hashlib.sha256(args.model.read_bytes()).hexdigest(),
                  expression_sha256=hashlib.sha256(args.expression.read_bytes()).hexdigest(),
                  medium="Unmodified model bounds", n_conditions=len(results),
                  note="CFR predictions are model-dependent; these are not measured fluxes.")
    first = next(iter(results.values())).solution.diagnostics
    record["numerical_settings"] = {key:first[key] for key in ["objective_scale",
        "feasibility_tolerance", "optimality_tolerance", "integrality_tolerance",
        "relative_gap_tolerance", "absolute_gap_tolerance", "gurobi_internal_objective_scale"] if key in first}
    provenance.write_text(json.dumps(record, indent=2) + "\n")
    print(f"Wrote {len(model.reactions)} reactions × {len(results)} conditions to {args.output}")
    return 0
