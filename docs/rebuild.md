# CFRpy development rebuild

The baseline is sriram-lab/CFRpy commit `1eb82af`. CFRpy was initiated by Carolina Chung in the Sriram Lab (Chandrasekaran Research Group). This development rebuild continues that project, retains its original Git history, MATLAB references, bundled GEMs and datasets, and preserves the original scientific citation and GNU GPL license. See [CITATION.cff](../CITATION.cff) for the preferred STAR Protocols citation.

## Audit and design

The original module imported Gurobi unconditionally, built a dense stoichiometric matrix before converting to sparse, reconstructed only stoichiometric/bound constraints, used a universal activity big-M of 10,000, and capped penalty slack variables at 1,000. These choices can prevent a GLPK-only install, discard user constraints, or make otherwise valid models infeasible. The original requirements also included Windows-only pywin32 and an entire development environment.

The rebuild selects the requested solver without modifying the caller's model. Its Gurobi path checks the complete solver matrix and objective for exact forward/reverse coefficient antisymmetry, continuous reaction variables, absence of extra variables or nonlinear constraints, and matching projected bounds. When these checks pass, it reduces to one net variable per reaction and adds CFR terms through Gurobi's sparse matrix API. Additional net-flux coupling constraints and nonzero right-hand sides are retained. An existing Gurobi model can be read directly, avoiding a full COBRA copy. Solver conversion or models that fail these checks use a model copy; general models retain the full optlang formulation, including auxiliary variables and direction-specific constraints. GLPK uses that general formulation.

Both paths retain the original objective direction. Activity indicator coefficients come from each reaction's finite bounds. Each off/L1 penalty uses one nonnegative, unbounded-above epigraph variable in place of two capped slacks. Diagnostics construct the stoichiometric matrix directly in sparse format. Package dependencies now cover the runtime, with optional Gurobi, notebook/Excel and test extras. Solver diagnostics identify which backend was used; performance claims from the compact benchmark do not apply to the general fallback.

For flux v, original objective F, and sign s=+1 for maximization or -1 for minimization, the score is:

    s F(v) + sum_on rho_i I(|v_i| >= epsilon_on)
           - sum_off kappa_i max(|v_i| - epsilon_off, 0)
           - sum_nonoff lambda_i max(|v_i| - epsilon_pfba, 0)

The last term is omitted when pfba_flag=False. When a reaction is selected both on and off, on takes precedence (with a warning). These terms compete in one weighted objective; the original objective is not optimized lexicographically first. Scientific equivalence to upstream is expected on maximization problems where upstream's artificial caps were nonbinding, subject to solver tolerances and alternate optima. Fixes to minimization and artificial bounds intentionally change formerly incorrect behavior.

Gene selection uses the upstream joint-knockout interpretation of GPRs for both on and off lists: an AND requires any listed gene, an OR requires all alternatives. This interpretation is retained for compatibility; it is not a validated quantitative expression-to-enzyme map. Mapping uses the live GPR graph rather than a cached rxnGeneMat that can become misaligned. The MATLAB compatibility loader reconstructs rxnGeneMat in the loaded model's reaction/gene order from those GPRs; raw MAT matrix inconsistencies are not carried into the inference.

## Intentional API changes

- Canonical imports use `cfrpy`. Published `CFRpy.cfr_suite` and checkout-level `cfr_suite` imports remain available after installation.
- Failed, infeasible, unbounded or time-limited solves raise `CFRSolverError`. No NaN solution is silently returned. Invalid Gurobi parameters raise rather than being dropped. There is no automatic solver fallback.
- Data with no gene overlap, duplicate labels or nonfinite values raises an actionable error. Partial mapping warns and reports coverage in diagnostics. API callers must use matching ID types; the CSV/TSV CLI converts gene IDs to strings.
- Parameters accept finite nonnegative real scalars (including integers); there is no arbitrary upper weight limit. A positive on epsilon is required when the on list selects reactions. Gene weight conflicts raise rather than depending on dictionary order.
- `summarize` retains N_up, N_down and Objective and adds status/solver/coverage/feasibility fields. These diagnostics do not certify biological accuracy. A mass-balance residual is reported separately from violations of actual model constraints, which may intentionally specify nonzero right-hand sides.
- `get_fluxes(..., metadata=True, cobra_model=model)` retains Reaction/Subsystem columns and model ordering. Empty, failed or inconsistent result sets raise.
- `process_flux` remains optional binarization. It accepts an explicit baseline, solver and positive zero_floor. Relative changes divide by absolute reference magnitude with a positive floor. This fixes negative-reference and all-zero failures but can change old binary values; continuous flux exports do not pass through this function.
- The batch filename helper now imports its dependencies and preserves deterministic data/prefix pairs. No independently ordered sets are used.
- Internal low-level GLPK construction and global Gurobi probe helpers are removed. `return_var='model'` retains the raw Gurobi/optlang GLPK convention; callers own cleanup of returned solver objects.

## Numerical accuracy update (0.2.0.dev1)

The melanoma diagnosis isolated default dual optimality tolerance as the main cause of a 10.46% exchange discrepancy. The pFBA coefficient (1e-6) was comparable to the solver's default OptimalityTol, and a tight MIPGap alone did not resolve the penalty. The update applies one global positive objective multiplier (1e6 by default for Gurobi), not separate rescaling of reward/penalty terms. Both compact and general Gurobi paths share 1e-9 feasibility, optimality and integrality tolerances, zero relative gap, and 1e-10 absolute gap in original units. User overrides remain effective. Internal ObjScale alone was tested and did not provide the same reliability/performance on the harder cases.

Scores, bounds and absolute gaps in Solution diagnostics are normalized. Component diagnostics use the solved auxiliary variables, avoiding an ambiguous post-hoc activity-threshold classification. Native models returned explicitly by `return_var='model'` retain their scaled objective and expose `_cfr_objective_scale`; callers must divide native ObjVal/ObjBound (or GLPK objective.value) by it. The API's MIPGapAbs, PoolGapAbs, Cutoff, BestObjStop and BestBdStop inputs retain original score units; direct edits to an already returned native model use its scaled units. All objective coefficients, including any constant, receive the same multiplier. The standard GLPK default multiplier remains 1; the optional objective_scale argument is normalized in its Solution output too.

Regression coverage includes the diagnosed SRR10842368 case, objective constants and minimization, custom off/pFBA weights, both Gurobi backends, raw-model normalization, explicit parameter overrides and source-model immutability. Accurate solutions may still differ along optimal faces; flux equality is not used as the sole correctness criterion.

## Validation scope

Regression tests cover forward/reverse activity, blocked reactions, large fluxes, inherited constraints, minimization, penalties, failure statuses, strict data validation, GPR mapping, GLPK with gurobipy imports deliberately blocked, MATLAB alignment, command-line exports/provenance and compatibility imports. A licensed Gurobi comparison runs in Slurm.

The integration script compares the full CFR score and feasibility for paired upstream/rebuild Recon1 predictions. Exact flux equality is not required because alternative optima exist. Each implementation is timed in a fresh process; peak memory includes imports/model loading. This small benchmark does not establish scaling to thousands of cells, cross-model accuracy or a general speedup.

The subsequent full-table benchmark used all 153 bundled melanoma expression profiles. All 306 paired fresh-process solves and 918 solves across three batch repetitions per implementation returned optimal. The updated rebuild exactly reproduced the frozen high-accuracy reference vectors and scores; its maximum constraint violation was 9.1e-13. Across three full-table trials, median API runtime was 106.8 s for the updated rebuild versus 82.1 s for the legacy original, and median process peak RSS was 325.0 versus 343.2 MiB. These compare different numerical policies: the accuracy update increased total runtime by 30.1% while reducing peak memory by 5.3%. They do not establish biological accuracy or a general performance advantage. Benchmark and diagnosis scripts are included under `scripts/`; generated artifacts remain under the ignored `outputs/` directory.

The rebuild does not yet implement objective inference, ensemble sampling, warm-started multi-cell optimization, learned flux generation or biological validation against measured fluxes. CFR predictions retain their assumed objective and expression-mapping bias; they should not be treated as independent ground truth for the broader objective-inference project.
