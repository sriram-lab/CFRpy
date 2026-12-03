"""Exact net-flux reduction for linear COBRA models, with a safe general fallback.

Imported only when Gurobi is selected. Eligibility is checked against the full
solver matrix, not just metabolite names or constraint counts.
"""
from __future__ import annotations

from time import perf_counter
import numpy as np
import pandas as pd
from cobra.core import Solution
from cobra.util.array import create_stoichiometric_matrix

from .numerics import configure_gurobi, gurobi_diagnostics, score_components


def solve_compact(model, on, off, on_weights, off_weights, pfba_ids, pfba_weights,
                  on_eps, off_eps, pfba_eps, gurobi_params, timeout, return_var, objective_scale):
    """Return a solution/native model, or None when exact reduction is unavailable."""
    import gurobipy as gp
    from .core import CFRSolverError

    source = model.solver.problem
    source.update()
    variables = source.getVars()
    if (source.NumQConstrs or source.NumGenConstrs or source.NumSOS or source.IsQP
            or source.NumObj != 1 or any(v.VType != gp.GRB.CONTINUOUS for v in variables)):
        return None
    names = {v.VarName: i for i, v in enumerate(variables)}
    forward_names = [r.forward_variable.name for r in model.reactions]
    reverse_names = [r.reverse_variable.name for r in model.reactions]
    if set(names) != set(forward_names + reverse_names):
        return None
    fi = np.array([names[name] for name in forward_names], dtype=int)
    ri = np.array([names[name] for name in reverse_names], dtype=int)
    # A row is representable in net flux iff its forward/reverse coefficients
    # are exact opposites. This includes extra enzyme/uptake/coupling constraints.
    matrix = source.getA().tocsr()
    net_matrix = matrix[:, fi]
    difference = net_matrix + matrix[:, ri]
    difference.eliminate_zeros()
    coefficients = np.asarray(source.getAttr("Obj", variables))
    if difference.nnz or np.any(coefficients[fi] + coefficients[ri] != 0):
        return None
    # Independent split-variable bounds project to this net interval. Require
    # equality to the reaction bounds; unusual variable-bound edits use fallback.
    lb = np.asarray(source.getAttr("LB", variables))
    ub = np.asarray(source.getAttr("UB", variables))
    lb[lb <= -gp.GRB.INFINITY] = -np.inf
    ub[ub >= gp.GRB.INFINITY] = np.inf
    lower = np.array([r.lower_bound for r in model.reactions])
    upper = np.array([r.upper_bound for r in model.reactions])
    if not np.array_equal(lb[fi] - ub[ri], lower) or not np.array_equal(ub[fi] - lb[ri], upper):
        return None
    index = {r.id: i for i, r in enumerate(model.reactions)}
    on_idx = np.array([index[r] for r in on], dtype=int)
    rewarded = on_weights > 0
    on_idx, on_weights = on_idx[rewarded], on_weights[rewarded]
    if len(on_idx) and not np.isfinite(np.concatenate([lower[on_idx], upper[on_idx]])).all():
        raise ValueError("Rewarded on reactions require finite bounds for activity indicators")
    constraints = source.getConstrs()
    sense = np.asarray(source.getAttr("Sense", constraints))
    rhs = np.asarray(source.getAttr("RHS", constraints))
    original_coefficients = coefficients[fi]
    # optlang keeps a separately declared constant outside native ObjCon.
    original_constant = source.ObjCon + float(getattr(model.solver, "_objective_offset", 0.))
    sign = 1 if model.objective.direction == "max" else -1
    problem = gp.Model("CFR_compact")
    keep_model = False
    try:
        configure_gurobi(problem, gurobi_params or {}, objective_scale, timeout)
        flux_var = problem.addMVar(len(model.reactions), lb=lower, ub=upper, name="flux")
        if len(constraints):
            problem.addMConstr(net_matrix, flux_var, sense, rhs, name="inherited")
        objective = sign * (original_coefficients @ flux_var + original_constant)
        if len(on_idx):
            positive = problem.addMVar(len(on_idx), vtype=gp.GRB.BINARY,
                ub=(upper[on_idx] >= on_eps).astype(float), name="on_positive")
            negative = problem.addMVar(len(on_idx), vtype=gp.GRB.BINARY,
                ub=(lower[on_idx] <= -on_eps).astype(float), name="on_negative")
            problem.addConstr(flux_var[on_idx] - (on_eps - lower[on_idx]) * positive >= lower[on_idx])
            problem.addConstr(flux_var[on_idx] + (upper[on_idx] + on_eps) * negative <= upper[on_idx])
            problem.addConstr(positive + negative <= 1)
            objective += on_weights @ (positive + negative)
        penalty_terms = {}
        for label, ids, weights, epsilon in [("off", off, off_weights, off_eps),
                                             ("pfba", pfba_ids, pfba_weights, pfba_eps)]:
            selected = weights > 0
            ids = np.array([index[r] for r in ids], dtype=int)[selected]
            weights = weights[selected]
            if not len(ids):
                continue
            slack = problem.addMVar(len(ids), lb=0, name=label)
            problem.addConstr(slack - flux_var[ids] >= -epsilon)
            problem.addConstr(slack + flux_var[ids] >= -epsilon)
            objective -= weights @ slack
            penalty_terms[label] = (weights, slack)
        problem.setObjective(objective_scale * objective, gp.GRB.MAXIMIZE)
        problem._cfr_objective_scale = objective_scale
        start = perf_counter()
        problem.optimize()
        elapsed = perf_counter() - start
        if problem.Status != gp.GRB.OPTIMAL:
            statuses = {gp.GRB.INFEASIBLE: "infeasible", gp.GRB.UNBOUNDED: "unbounded",
                        gp.GRB.INF_OR_UNBD: "infeasible_or_unbounded", gp.GRB.TIME_LIMIT: "time_limit"}
            status = statuses.get(problem.Status, str(problem.Status))
            raise CFRSolverError(f"gurobi returned {status}; no certified optimal flux vector")
        if return_var == "model":
            keep_model = True
            return problem
        flux = flux_var.X
        solution = Solution(objective_value=float(original_coefficients @ flux + original_constant),
                            status="optimal", fluxes=pd.Series(flux, index=[r.id for r in model.reactions]))
        solution.cfr_score = float(problem.ObjVal) / objective_scale
        stoich = create_stoichiometric_matrix(model, array_type="lil").tocsr()
        slacks = np.asarray(problem.getAttr("Slack"))
        senses = np.asarray(problem.getAttr("Sense"))
        violation = np.where(senses == "<", -slacks, np.where(senses == ">", slacks, np.abs(slacks)))
        solution.diagnostics = dict(solver="gurobi", backend="compact_gurobi", solve_seconds=elapsed,
            n_variables=problem.NumVars, n_constraints=problem.NumConstrs, n_on_reactions=len(on),
            n_off_reactions=len(off), cfr_score=solution.cfr_score,
            max_mass_balance_residual=float(np.max(np.abs(stoich @ flux), initial=0)),
            max_bound_violation=max(0., float(np.max(lower-flux)), float(np.max(flux-upper))),
            max_constraint_violation=float(np.max(violation, initial=0)))
        solution.diagnostics.update(gurobi_diagnostics(problem, objective_scale))
        reward = float(on_weights @ (positive.X + negative.X)) if len(on_idx) else 0.
        penalties = {label:float(weights @ slack.X) for label, (weights, slack) in penalty_terms.items()}
        solution.diagnostics.update(score_components(sign*solution.objective_value, reward,
            penalties.get("off", 0.), penalties.get("pfba", 0.), solution.cfr_score))
        return solution
    except gp.GurobiError as exc:
        raise CFRSolverError(f"Gurobi compact solver failed: {exc}") from exc
    finally:
        if not keep_model:
            problem.dispose()
