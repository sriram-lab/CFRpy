"""CFR's weighted mixed-integer objective, applied to an intact COBRA model."""
from __future__ import annotations

from dataclasses import dataclass
from numbers import Real
from time import perf_counter
from typing import Any, Mapping
from warnings import warn

import numpy as np
import pandas as pd
from cobra import Model
from cobra.core import Solution
from cobra.manipulation.delete import knock_out_model_genes
from cobra.util.array import create_stoichiometric_matrix

from .numerics import (GUROBI_OBJECTIVE_SCALE, configure_gurobi,
                       gurobi_diagnostics, score_components)


class CFRSolverError(RuntimeError):
    """A requested solver failed, or did not certify an optimal CFR solution."""


@dataclass
class Result:
    on_list: list[str]
    off_list: list[str]
    solution: Solution


class GurobiParams(dict):
    """Compatibility name; parameters are validated by Gurobi at solve time."""


def check_gurobi_params(gurobi_params=None, verbose=True):
    """Validate the container without importing or acquiring a Gurobi license.

    Invalid solver parameters now raise at solve time instead of being dropped.
    """
    if gurobi_params is None:
        return GurobiParams()
    if not isinstance(gurobi_params, Mapping):
        raise TypeError("gurobi_params must be a mapping")
    names = [str(name).lower() for name in gurobi_params]
    if len(names) != len(set(names)):
        raise ValueError("Duplicate Gurobi parameter names (ignoring case)")
    return GurobiParams(gurobi_params)


def _nonnegative(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number")
    if not np.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return float(value)


def get_reactions(cobra_model, items, label, verbose=True):
    """Map IDs using the upstream joint-knockout GPR interpretation.

    The same rule is retained for up- and down-regulated genes. In an OR rule,
    all alternatives must be listed to select the reaction; in an AND rule,
    any listed gene selects it. This is a modeling assumption, not expression
    evidence that the reaction is actually inactive or active.
    """
    ids = list(dict.fromkeys(getattr(item, "id", item) for item in items))
    if not ids:
        return []
    reactions = [item for item in ids if item in cobra_model.reactions]
    genes = [item for item in ids if item in cobra_model.genes and item not in reactions]
    if reactions and genes:
        raise ValueError(f"{label} mixes gene and reaction IDs")
    matched = set(reactions + genes)
    if not matched:
        raise ValueError(f"No gene or reaction IDs in {label} match the model")
    missing = [item for item in ids if item not in matched]
    if missing:
        warn(f"{label}: ignoring {len(missing)} unmatched IDs", stacklevel=2)
    if reactions:
        return sorted(reactions)
    with cobra_model:
        return sorted(r.id for r in knock_out_model_genes(cobra_model, genes))


def geneKO_from_rxnGeneMat(cobra_model, gene_list):
    """Compatibility helper using live GPRs, avoiding a stale matrix index.

    Like the upstream helper, this mutates gene state and bounds. Use a model
    context if the knockout should be temporary.
    """
    return knock_out_model_genes(cobra_model, gene_list)


def check_weight(cobra_model, w, name):
    values = w.values() if isinstance(w, Mapping) else [w]
    for value in values:
        _nonnegative(value, name)
    if isinstance(w, Mapping) and w:
        rxns = set(w).intersection(r.id for r in cobra_model.reactions)
        genes = set(w).intersection(g.id for g in cobra_model.genes) - rxns
        if rxns and genes:
            raise ValueError(f"{name} mixes gene and reaction keys")
        missing = set(w) - rxns - genes
        if len(missing) == len(w):
            raise ValueError(f"No {name} keys match the model")
        if missing:
            warn(f"{name}: ignoring {len(missing)} unmatched keys", stacklevel=2)


def weight_vector(cobra_model, w, rxn_ids, default):
    if not isinstance(w, Mapping):
        return np.full(len(rxn_ids), float(w))
    if any(key in cobra_model.reactions for key in w):
        mapping = w
    else:
        # Reject ambiguity rather than let dictionary insertion order set biology.
        mapping = {}
        for gene, value in w.items():
            if gene not in cobra_model.genes:
                continue
            for rxn in cobra_model.genes.get_by_id(gene).reactions:
                if rxn.id in mapping and mapping[rxn.id] != value:
                    raise ValueError(f"Conflicting gene weights for {rxn.id}; use reaction weights")
                mapping[rxn.id] = value
    return np.asarray([mapping.get(rxn, default) for rxn in rxn_ids], dtype=float)


def _parameters(model, params, name):
    if not isinstance(params, (tuple, list)) or len(params) != 2:
        raise ValueError(f"{name} must be a (weight, epsilon) pair")
    check_weight(model, params[0], name)
    return params[0], _nonnegative(params[1], f"{name} epsilon")


def _configure_solver(model, solver, gurobi_params, timeout, objective_scale):
    if solver not in {"glpk", "gurobi"}:
        raise ValueError("solver must be 'glpk' or 'gurobi'")
    params = check_gurobi_params(gurobi_params)
    if solver != "gurobi" and params:
        raise ValueError("gurobi_params cannot be used with GLPK")
    try:
        model.solver = solver
        model.solver.configuration.verbosity = 0
        if timeout is not None:
            seconds = _nonnegative(timeout, "timeout")
            if seconds == 0:
                raise ValueError("timeout must be positive")
            model.solver.configuration.timeout = int(np.ceil(seconds))
        if solver == "gurobi":
            problem = model.solver.problem
            configure_gurobi(problem, params, objective_scale, timeout)
    except Exception as exc:
        raise CFRSolverError(f"Cannot configure requested solver {solver}: {exc}") from exc


def _diagnostics(model, elapsed):
    values = model.solver.primal_values
    flux = np.array([values[r.forward_variable.name] - values[r.reverse_variable.name]
                     for r in model.reactions])
    matrix = create_stoichiometric_matrix(model, array_type="lil").tocsr()
    residual = np.asarray(matrix @ flux).ravel()
    lower = np.array([r.lower_bound for r in model.reactions])
    upper = np.array([r.upper_bound for r in model.reactions])
    violation = max(0.0, float(np.max(lower - flux)), float(np.max(flux - upper)))
    constraint_violation = 0.0
    for constraint in model.solver.constraints:
        value = constraint.primal
        if constraint.lb is not None:
            constraint_violation = max(constraint_violation, constraint.lb - value)
        if constraint.ub is not None:
            constraint_violation = max(constraint_violation, value - constraint.ub)
    return dict(solve_seconds=elapsed, max_mass_balance_residual=float(np.max(np.abs(residual), initial=0)),
                max_bound_violation=violation, max_constraint_violation=constraint_violation,
                n_variables=len(model.solver.variables), n_constraints=len(model.solver.constraints))


def cfr_optimize(cobra_model, on_list=None, off_list=None, on_params=(0.01, 0.001),
                 off_params=(0.01, 0.0), pfba_flag=True, pfba_params=(1e-6, 0.0),
                 solver="gurobi", gurobi_params=None, return_var="solution", verbose=True,
                 timeout=None, objective_scale=None):
    """Solve CFR without changing the supplied model.

    Maximize signed original objective + on rewards - off penalties - L1
    penalties. Original minimization objectives are negated for this score.
    The pFBA flag denotes the legacy weighted L1 penalty, not lexicographic pFBA.
    A non-optimal solver status raises CFRSolverError. No solver fallback occurs.
    The entire objective is multiplied by objective_scale (default 1e6 for
    Gurobi, 1 for GLPK); relative weights and returned Solution scores retain
    their original meaning and units. Raw models expose _cfr_objective_scale.
    Gurobi objective-unit parameters such as MIPGapAbs use original score units.
    """
    if not isinstance(cobra_model, Model) or not cobra_model.reactions:
        raise TypeError("cobra_model must be a nonempty cobra.Model")
    if return_var not in {"solution", "model"}:
        raise ValueError("return_var must be 'solution' or 'model'")
    on_weight, on_eps = _parameters(cobra_model, on_params, "on_params")
    off_weight, off_eps = _parameters(cobra_model, off_params, "off_params")
    pfba_weight, pfba_eps = _parameters(cobra_model, pfba_params, "pfba_params")
    on = get_reactions(cobra_model, [] if on_list is None else on_list, "on_list", verbose)
    off = get_reactions(cobra_model, [] if off_list is None else off_list, "off_list", verbose)
    overlap = set(on).intersection(off)
    if overlap:
        warn(f"{len(overlap)} reactions occur in both lists; on_list takes precedence", stacklevel=2)
    off = sorted(set(off) - set(on))
    if on and on_eps == 0:
        raise ValueError("on epsilon must be positive to distinguish activity from zero flux")
    if solver not in {"glpk", "gurobi"}:
        raise ValueError("solver must be 'glpk' or 'gurobi'")
    if objective_scale is None:
        objective_scale = GUROBI_OBJECTIVE_SCALE if solver == "gurobi" else 1.
    objective_scale = _nonnegative(objective_scale, "objective_scale")
    if objective_scale == 0:
        raise ValueError("objective_scale must be positive")
    params = check_gurobi_params(gurobi_params)
    if solver != "gurobi" and params:
        raise ValueError("gurobi_params cannot be used with GLPK")
    if timeout is not None:
        timeout = _nonnegative(timeout, "timeout")
        if timeout == 0:
            raise ValueError("timeout must be positive")
    native_source = solver == "gurobi" and cobra_model.solver.interface.__name__ == "optlang.gurobi_interface"
    if solver == "gurobi":
        from .gurobi_backend import solve_compact
        pfba_ids = sorted(r.id for r in cobra_model.reactions if r.id not in set(off)) if pfba_flag else []
        compact_args = (on, off, weight_vector(cobra_model, on_weight, on, .01),
            weight_vector(cobra_model, off_weight, off, .01), pfba_ids,
            weight_vector(cobra_model, pfba_weight, pfba_ids, 1e-6), on_eps, off_eps, pfba_eps,
            params, timeout, return_var, objective_scale)
        # The compact backend only reads the source matrix, bounds and objective.
        # Avoid a costly full COBRA copy when no solver conversion is needed.
        if native_source:
            compact = solve_compact(cobra_model, *compact_args)
            if compact is not None:
                return compact
    model = cobra_model.copy()
    _configure_solver(model, solver, gurobi_params, timeout, objective_scale)
    # Solver serialization used by COBRA.copy() can drop optlang's separate
    # objective offset. Clone the full expression explicitly onto the new vars.
    model.objective = model.problem.Objective.clone(cobra_model.objective, model=model.solver)
    if solver == "gurobi" and not native_source:
        compact = solve_compact(model, *compact_args)
        if compact is not None:
            return compact
    original = model.objective.expression
    sign = 1 if model.objective.direction == "max" else -1
    interface = model.problem
    variables, constraints, coefficients = [], [], {}
    component_coefficients = {"on": {}, "off": {}, "pfba": {}}
    prefix = "__cfr_"
    while any(v.name.startswith(prefix) for v in model.solver.variables):
        prefix = "_" + prefix
    on_weights = weight_vector(model, on_weight, on, 0.01)
    for i, (rid, weight) in enumerate(zip(on, on_weights)):
        if weight == 0:
            continue
        rxn = model.reactions.get_by_id(rid)
        lower, upper = rxn.bounds
        if not np.isfinite([lower, upper]).all():
            raise ValueError(f"On reaction {rid} requires finite bounds for activity indicators")
        positive = interface.Variable(f"{prefix}positive_{i}", type="binary")
        negative = interface.Variable(f"{prefix}negative_{i}", type="binary")
        if upper < on_eps:
            positive.ub = 0
        if lower > -on_eps:
            negative.ub = 0
        variables.extend([positive, negative])
        constraints.extend([
            interface.Constraint(rxn.flux_expression - (on_eps - lower) * positive,
                                 lb=lower, name=f"{prefix}on_lower_{i}"),
            interface.Constraint(rxn.flux_expression + (upper + on_eps) * negative,
                                 ub=upper, name=f"{prefix}on_upper_{i}"),
            interface.Constraint(positive + negative, ub=1, name=f"{prefix}on_direction_{i}")])
        coefficients.update({positive: weight, negative: weight})
        component_coefficients["on"].update({positive: weight, negative: weight})
    penalties = [("off", off, off_weight, off_eps, 0.01)]
    if pfba_flag:
        penalties.append(("pfba", sorted(r.id for r in model.reactions if r.id not in set(off)),
                          pfba_weight, pfba_eps, 1e-6))
    for label, ids, weights, epsilon, default in penalties:
        for i, (rid, weight) in enumerate(zip(ids, weight_vector(model, weights, ids, default))):
            if weight == 0:
                continue
            rxn = model.reactions.get_by_id(rid)
            slack = interface.Variable(f"{prefix}{label}_{i}", lb=0)
            variables.append(slack)
            constraints.extend([
                interface.Constraint(slack - rxn.flux_expression, lb=-epsilon,
                                     name=f"{prefix}{label}_forward_{i}"),
                interface.Constraint(slack + rxn.flux_expression, lb=-epsilon,
                                     name=f"{prefix}{label}_reverse_{i}")])
            coefficients[slack] = -weight
            component_coefficients[label][slack] = weight
    model.add_cons_vars(variables + constraints)
    model.objective = interface.Objective(objective_scale * sign * original, direction="max")
    model.objective.set_linear_coefficients({v:objective_scale*w for v,w in coefficients.items()})
    raw_model = model.solver.problem if solver == "gurobi" else model.solver
    raw_model._cfr_objective_scale = objective_scale
    if solver == "gurobi":
        # Keep constants inside the native objective so absolute stopping rules,
        # raw ObjVal/ObjBound and optlang's objective.value use identical units.
        # Reading expression first preserves its full cached constant term.
        model.objective.expression
        raw_model.ObjCon += float(getattr(model.solver, "_objective_offset", 0.))
        model.solver._objective_offset = 0.
    start = perf_counter()
    try:
        status = model.solver.optimize()
    except Exception as exc:
        raise CFRSolverError(f"{solver} failed during optimization: {exc}") from exc
    elapsed = perf_counter() - start
    if status != "optimal":
        raise CFRSolverError(f"{solver} returned {status}; no certified optimal flux vector")
    if return_var == "model":
        # Preserve the historical raw Gurobi / optlang GLPK return convention.
        return model.solver.problem if solver == "gurobi" else model.solver
    from cobra.core.solution import get_solution
    solution = get_solution(model)
    solution.cfr_score = float(solution.objective_value) / objective_scale
    solution.objective_value = float(original.subs({v: v.primal for v in original.free_symbols}))
    solution.diagnostics = _diagnostics(model, elapsed)
    solution.diagnostics.update(solver=solver, backend="optlang", n_on_reactions=len(on), n_off_reactions=len(off),
                                cfr_score=solution.cfr_score, objective_scale=objective_scale)
    components = {label:sum(weight*var.primal for var,weight in terms.items())
                  for label,terms in component_coefficients.items()}
    solution.diagnostics.update(score_components(sign*solution.objective_value,
        components["on"], components["off"], components["pfba"], solution.cfr_score))
    if solver == "gurobi":
        problem = model.solver.problem
        solution.diagnostics.update(gurobi_diagnostics(problem, objective_scale))
    return solution


def apply_cfr(cobra_model, data, thresh=(-2, 2), **kwargs):
    """Apply CFR to genes-by-condition log-fold changes, retaining continuous flux."""
    if not isinstance(data, pd.DataFrame) or data.empty:
        raise ValueError("data must be a nonempty genes-by-condition DataFrame")
    if not data.index.is_unique or not data.columns.is_unique:
        raise ValueError("Gene IDs and condition names must be unique")
    if data.index.hasnans or data.columns.hasnans:
        raise ValueError("Gene IDs and condition names cannot be missing")
    try:
        values = data.to_numpy(dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("Expression values must be numeric") from exc
    if not np.isfinite(values).all():
        raise ValueError("Expression values must be finite; preprocess missing values explicitly")
    if len(thresh) != 2 or not np.isfinite(thresh).all() or thresh[0] >= thresh[1]:
        raise ValueError("thresh must contain two finite, increasing cutoffs")
    keep = data.index.isin([g.id for g in cobra_model.genes])
    if not keep.any():
        raise ValueError("No expression gene IDs match the model; check the identifier namespace")
    if not keep.all():
        warn(f"Ignoring {int((~keep).sum())} expression genes absent from the model", stacklevel=2)
    numeric = pd.DataFrame(values[keep], index=data.index[keep], columns=data.columns)
    results = {}
    for name, series in numeric.items():
        on = series.index[series > thresh[1]].tolist()
        off = series.index[series < thresh[0]].tolist()
        try:
            solution = cfr_optimize(cobra_model, on, off, **kwargs)
        except CFRSolverError as exc:
            raise CFRSolverError(f"Condition {name!r}: {exc}") from exc
        if not isinstance(solution, Solution):
            raise ValueError("apply_cfr requires return_var='solution'")
        solution.diagnostics.update(n_matched_genes=int(keep.sum()), n_input_genes=len(data))
        results[name] = Result(on, off, solution)
    return results


def summarize(results):
    return pd.DataFrame.from_dict({name: dict(N_up=len(result.on_list), N_down=len(result.off_list),
        Objective=result.solution.objective_value, Status=result.solution.status,
        **getattr(result.solution, "diagnostics", {})) for name, result in results.items()}, orient="index")


def get_fluxes(results, metadata=False, cobra_model=None):
    if not results:
        raise ValueError("results is empty")
    series = {}
    index = None
    for name, result in results.items():
        solution = result.solution
        if solution.status != "optimal" or not np.isfinite(solution.fluxes).all():
            raise CFRSolverError(f"Condition {name!r} has no optimal finite flux vector")
        if index is None:
            index = solution.fluxes.index
        elif not index.equals(solution.fluxes.index):
            raise ValueError("Results have inconsistent reaction IDs or ordering")
        series[name] = solution.fluxes
    frame = pd.DataFrame(series, index=index)
    frame.index.name = "reaction_id"
    if metadata:
        if cobra_model is None:
            raise ValueError("cobra_model is required when metadata=True")
        if {"Reaction", "Subsystem"}.intersection(frame.columns):
            raise ValueError("Condition names conflict with metadata column names")
        frame.insert(0, "Subsystem", [cobra_model.reactions.get_by_id(r).subsystem for r in index])
        frame.insert(0, "Reaction", [cobra_model.reactions.get_by_id(r).name for r in index])
    return frame


def process_flux(cobra_model, fluxes, threshold=2, *, solver="gurobi", baseline=None, zero_floor=None):
    """Optional binary relative-change representation; do not use for continuous flux.

    Zero baseline values use a positive denominator floor, defaulting to the
    smallest nonzero absolute input/reference flux. All-zero inputs stay zero.
    Supply zero_floor to make this analysis scale explicit and reproducible.
    """
    if not fluxes.index.equals(pd.Index([r.id for r in cobra_model.reactions])):
        raise ValueError("fluxes must contain all model reactions in model order")
    threshold = _nonnegative(threshold, "threshold")
    numeric = fluxes.select_dtypes(include="number")
    if numeric.empty or not np.isfinite(numeric.to_numpy()).all():
        raise ValueError("fluxes must contain finite numeric condition columns")
    reference = cfr_optimize(cobra_model, solver=solver).fluxes if baseline is None else baseline
    if not reference.index.equals(fluxes.index) or not np.isfinite(reference).all():
        raise ValueError("baseline must be finite and aligned with model reactions")
    magnitudes = np.abs(np.concatenate([numeric.to_numpy().ravel(), reference.to_numpy()]))
    positive = magnitudes[magnitudes > 0]
    floor = float(positive.min()) if len(positive) else 1.0
    if zero_floor is not None:
        floor = _nonnegative(zero_floor, "zero_floor")
        if floor == 0:
            raise ValueError("zero_floor must be positive")
    denominator = reference.abs().clip(lower=floor)
    binary = numeric.sub(reference, axis=0).abs().div(denominator, axis=0).gt(threshold).astype(int)
    return pd.concat([fluxes.select_dtypes(exclude="number"), binary], axis=1)
