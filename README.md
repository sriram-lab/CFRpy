# CFRpy

![CFRpy logo](CFRpy_logo.png)

[![License: GNU GPL v3](https://img.shields.io/badge/License-GNU%20GPL-blue)](LICENSE)
[![Original paper DOI](https://badgen.net/badge/DOI/10.1016%2Fj.xpro.2026.104373/blue)](https://doi.org/10.1016/j.xpro.2026.104373)

Python implementation of Constrain Flux Regulation (CFR). This development rebuild preserves the weighted CFR scoring method while adding packaging, validation, continuous-flux exports, and solver diagnostics. MATLAB is not required.

**CFRpy was initiated in the Sriram Lab (Chandrasekaran Research Group) by Carolina Chung.** This rebuild continues the original project and preserves its attribution, scientific citation, and GNU GPL license. Please cite the original STAR Protocols article in [Reference and license](#reference-and-license); [CITATION.cff](CITATION.cff) provides the same preferred citation for GitHub and citation tools.

## Install

```bash
python -m pip install -e .                  # includes the open-source GLPK interface through COBRApy
python -m pip install -e '.[gurobi]'         # optional; requires an appropriate Gurobi license
python -m pip install -e '.[examples,test]'  # Excel/notebook dependencies and regression tests
```

Python 3.10+ is required. The rebuilt API lives in `cfrpy`; `CFRpy.cfr_suite` and the checkout's `cfr_suite.py` retain compatibility imports. The original notebooks include additional plotting/ML dependencies outside the minimal runtime.

## Continuous fluxes from expression changes

```python
import pandas as pd
from cfrpy import load_model, apply_cfr, get_fluxes, summarize

model = load_model('gems/recon1_fixed.mat')
expression = pd.read_excel('data/Melanoma-phs000452-recon1.xlsx', index_col=0)
expression.index = expression.index.map(str)
expression = expression.iloc[:, :3]
# This bundled table contains missing standardized scores: explicitly exclude
# genes with missing evidence for this example, without imputing their values.
expression = expression.dropna(axis=0, how='any')
results = apply_cfr(model, expression, thresh=(-2, 2),
                    solver='gurobi', gurobi_params={'Threads': 2, 'TimeLimit': 180})
fluxes = get_fluxes(results)  # signed, continuous reaction fluxes; not binarized
fluxes.to_csv('fluxes.csv')
summarize(results).to_csv('diagnostics.csv')
```

For GLPK, use `solver='glpk'` and omit `gurobi_params`. Gurobi is the legacy Python API default; the command-line default is GLPK. No solver is silently substituted. GLPK is suitable for small examples but genome-scale mixed-integer problems may take substantially longer.

Inputs are a genes-by-condition DataFrame of preprocessed differential-expression scores (for example, log2 fold changes or the standardized scores used by the original notebook). Thresholds must be chosen on that scale. **Do not pass raw transcript counts and interpret the default cutoffs as biologically meaningful.** Gene identifiers must exactly match the model; missing/nonfinite values and duplicate labels must be resolved before inference. Partial gene overlap emits a warning; zero overlap is an error. An empty up/down list after valid mapping is permitted and gives the corresponding reference-objective/L1 solution.

The model's medium, bounds, GPRs, original objective and additional solver constraints are inputs. The caller's model is not modified. Set environmental bounds explicitly before calling CFR if needed. These are model-dependent predictions, not experimentally measured fluxes; transcriptomics alone does not identify a unique flux vector or a unique cellular objective.

## Command line

```bash
cfrpy --model gems/recon1_fixed.mat --expression expression.tsv \
  --output outputs/my_run/fluxes.csv --solver gurobi --timeout 180
```

The first expression column is the gene ID. CSV and TSV are supported; model formats are MAT, JSON and SBML/XML. The command writes continuous fluxes, `fluxes.diagnostics.csv`, and `fluxes.provenance.json` with input hashes and model/solver settings. Existing outputs are not overwritten. The command uses the model's existing medium without adjustment.

## Solver semantics

CFR maximizes the signed original objective plus activity rewards, minus down-regulation and weighted L1 penalties. `pfba_flag=True` retains the original **weighted L1** regularizer; it does not implement a lexicographic pFBA stage. `solution.objective_value` reports the original objective, and `solution.cfr_score` reports the complete optimized score.

`cfr_optimize` accepts `on_params=(weight, epsilon)`, `off_params=(weight, epsilon)`, and `pfba_params=(weight, epsilon)`. Weights can be finite nonnegative scalars or gene/reaction dictionaries. Conflicting gene weights for the same reaction must be expressed explicitly as reaction weights. Activity requires a positive epsilon and finite bounds on rewarded reactions. Time limits or other non-optimal solver statuses raise `CFRSolverError`; an unverified vector is not exported.

`get_fluxes` is the continuous output. `process_flux` is a separate, optional binary relative-change transformation. Its zero-reference behavior is explicit; see [migration notes](docs/rebuild.md).

Gurobi now defaults to `FeasibilityTol=OptimalityTol=IntFeasTol=1e-9`, `MIPGap=0`, and an absolute gap of `1e-10` in original CFR score units. The **entire objective**, including its original term and constant, is multiplied by `1e6` during optimization. This positive scalar preserves all relative weights and the mathematical optimum. It improves resolution of the default `1e-6` L1 penalty; it does not introduce a new biological preference or a lexicographic stage. GLPK retains its solver tolerances and uses a multiplier of 1 by default.

`solution.objective_value`, `solution.cfr_score`, objective components and `cfr_objective_bound` remain in original units. Diagnostics also expose the actual multiplier, effective tolerances, absolute gap, integrality violation and score reconstruction error. Explicit `gurobi_params` override accuracy defaults. Objective-valued parameters (`MIPGapAbs`, `PoolGapAbs`, `Cutoff`, `BestObjStop`, `BestBdStop`) are supplied in original score units and converted internally. `objective_scale=` (CLI: `--objective-scale`) accepts a positive finite multiplier; unusual coefficient ranges may require adjustment.

For `return_var='model'`, the returned native model contains the **scaled** objective. Divide its objective value/bound by `model._cfr_objective_scale` to obtain CFR units. This raw-model convention is the only score-unit change; normal `Solution` and batch exports remain normalized. An `optimal` status is relative to numerical tolerances and does not imply a unique flux vector. Tighter settings may cost time; nonoptimal statuses still raise.

## Tests and Great Lakes validation

```bash
PYTHONPATH=src python -m pytest -q -p no:cacheprovider
```

The Great Lakes checkout is `/home/daweilin/CFRpy`. It uses the existing `autocbm` environment. Submit the reviewed validation script from the repository root:

```bash
mkdir -p outputs/slurm
sbatch scripts/hpc/validate_cfrpy.sbat
```

The script requests two CPUs, 12 GB RAM, 25 minutes, and a Gurobi license. It runs regression tests and compares upstream commit `1eb82af` with the rebuild on three bundled Recon1 melanoma conditions. Reports, paired fluxes and provenance are kept in `outputs/validation/`. See [implementation and migration notes](docs/rebuild.md) for intentional behavior changes and limitations.

A repository-local `.venv` provides the installed package and CLI while reusing `autocbm` dependencies. On Great Lakes, select its C++ runtime before an interactive import:

```bash
export LD_LIBRARY_PATH=/nfs/turbo/umms-csriram/daweilin/.conda/envs/autocbm/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
.venv/bin/cfrpy --help
```

The Slurm script sets this process-local path automatically. The shared conda packages are not modified.

## Reference and license

For work using CFRpy, please use the original citation, with the original author order:

Lin, D. W., Teixeira, C., Chung, C., Roy, S. S., Ghosh, A., & Chandrasekaran, S. (2026). Protocol for single-cell optimization objective and trade-off inference. *STAR Protocols*, 7(1). https://doi.org/10.1016/j.xpro.2026.104373

Original development: Carolina Chung, Sriram Lab (Chandrasekaran Research Group), University of Michigan. Development rebuild and numerical-accuracy updates: Da-Wei Lin. The rebuild is an implementation update of CFRpy; the paper above remains its preferred scientific citation.

Released under the existing GNU GPL [LICENSE](LICENSE). © 2026 The Regents of the University of Michigan. Chandrasekaran Research Group: https://systemsbiologylab.org/. Contact: csriram@umich.edu.
