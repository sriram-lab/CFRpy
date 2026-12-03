"""Small networks with analytically checkable fluxes and regression cases."""
import importlib.abc
import os
import subprocess
import sys

import cobra
import numpy as np
import pandas as pd
import pytest

from cfrpy import (CFRSolverError, apply_cfr, cfr_optimize, get_fluxes,
                   get_reactions, summarize, weight_vector)


@pytest.fixture
def model():
    cobra.Configuration().solver = "glpk"
    model = cobra.Model("toy")
    a = cobra.Metabolite("a")
    source = cobra.Reaction("source", lower_bound=0, upper_bound=10)
    source.add_metabolites({a: 1})
    sink = cobra.Reaction("sink", lower_bound=0, upper_bound=10)
    sink.add_metabolites({a: -1})
    sink.gene_reaction_rule = "g1"
    model.add_reactions([source, sink])
    model.objective = sink
    return model


def test_ordinary_flux_and_source_unchanged(model):
    before = (str(model.objective.expression), len(model.solver.variables),
              len(model.solver.constraints), [r.bounds for r in model.reactions])
    solution = cfr_optimize(model, ["g1"], solver="glpk")
    assert solution.fluxes.to_dict() == pytest.approx({"source": 10, "sink": 10})
    assert solution.objective_value == pytest.approx(10)
    assert solution.cfr_score == pytest.approx(10.01 - 20e-6)
    assert solution.diagnostics["max_constraint_violation"] < 1e-7
    assert before == (str(model.objective.expression), len(model.solver.variables),
                      len(model.solver.constraints), [r.bounds for r in model.reactions])
    assert model.genes.g1.functional


def test_reverse_activity(model):
    for rxn in model.reactions:
        rxn.bounds = (-10, 0)
    model.objective = {}
    sol = cfr_optimize(model, ["g1"], on_params=(1, 0.2), solver="glpk")
    assert sol.fluxes.sink == pytest.approx(-0.2)
    assert sol.cfr_score == pytest.approx(1 - 0.4e-6)


def test_inactive_direction_cannot_earn_reward(model):
    model.reactions.sink.bounds = (0, 0)
    sol = cfr_optimize(model, ["g1"], solver="glpk")
    assert sol.cfr_score == pytest.approx(0)


def test_large_flux_is_not_limited_by_slack_cap(model):
    for rxn in model.reactions:
        rxn.bounds = (20000, 20000)
    sol = cfr_optimize(model, ["g1"], solver="glpk")
    assert sol.fluxes.sink == pytest.approx(20000)
    sol = cfr_optimize(model, off_list=["g1"], solver="glpk")
    assert sol.fluxes.sink == pytest.approx(20000)


def test_custom_constraint_is_preserved(model):
    constraint = model.problem.Constraint(model.reactions.sink.flux_expression, ub=3, name="enzyme_cap")
    model.add_cons_vars([constraint])
    sol = cfr_optimize(model, ["g1"], solver="glpk")
    assert sol.fluxes.sink == pytest.approx(3)
    assert sol.diagnostics["max_constraint_violation"] < 1e-7
    assert "enzyme_cap" in model.solver.constraints


def test_original_minimization_direction(model):
    model.reactions.source.lower_bound = 2
    model.objective_direction = "min"
    sol = cfr_optimize(model, solver="glpk")
    assert sol.objective_value == pytest.approx(2)
    assert sol.cfr_score == pytest.approx(-2 - 4e-6)


def test_off_penalty_overrides_small_original_reward(model):
    model.objective = 0.001 * model.reactions.sink.flux_expression
    sol = cfr_optimize(model, off_list=["sink"], off_params=(0.01, 0.5), solver="glpk")
    assert sol.fluxes.sink == pytest.approx(0.5)


@pytest.mark.parametrize("pfba", [True, False])
def test_infeasibility_is_explicit(model, pfba):
    model.reactions.source.lower_bound = 2
    model.reactions.sink.upper_bound = 1
    with pytest.raises(CFRSolverError, match="infeasible"):
        cfr_optimize(model, pfba_flag=pfba, solver="glpk")


def test_no_penalty_still_uses_requested_solver(model):
    raw = cfr_optimize(model, solver="glpk", pfba_flag=False, return_var="model")
    assert raw.__class__.__module__ == "optlang.glpk_interface"
    assert raw.status == "optimal"


def test_batch_returns_continuous_aligned_fluxes(model):
    data = pd.DataFrame({"up": [3.1], "down": [-3.1], "neutral": [0.]}, index=["g1"])
    results = apply_cfr(model, data, solver="glpk")
    frame = get_fluxes(results, metadata=True, cobra_model=model)
    assert frame.columns.tolist() == ["Reaction", "Subsystem", "up", "down", "neutral"]
    assert frame.index.tolist() == [r.id for r in model.reactions]
    assert (summarize(results).Status == "optimal").all()


@pytest.mark.parametrize("data, message", [
    (pd.DataFrame({"x": [3]}, index=["missing"]), "No expression"),
    (pd.DataFrame({"x": [np.nan]}, index=["g1"]), "finite"),
    (pd.DataFrame({"x": [np.inf]}, index=["g1"]), "finite"),
    (pd.DataFrame({"x": [3, 4]}, index=["g1", "g1"]), "unique"),
    (pd.DataFrame([[3, 4]], index=["g1"], columns=["x", "x"]), "unique"),
])
def test_bad_expression_is_rejected(model, data, message):
    with pytest.raises(ValueError, match=message):
        apply_cfr(model, data, solver="glpk")


@pytest.mark.parametrize("thresh", [(2, -2), (0, 0), (-np.inf, 2), (1,)])
def test_bad_thresholds(model, thresh):
    with pytest.raises(ValueError, match="thresh"):
        apply_cfr(model, pd.DataFrame({"x": [0]}, index=["g1"]), thresh=thresh, solver="glpk")


def test_gpr_semantics_and_weight_ambiguity(model):
    model.reactions.sink.gene_reaction_rule = "g1 or g2"
    assert get_reactions(model, ["g1"], "on") == []
    assert get_reactions(model, ["g1", "g2"], "on") == ["sink"]
    model.reactions.sink.gene_reaction_rule = "g1 and g2"
    assert get_reactions(model, ["g1"], "on") == ["sink"]
    with pytest.raises(ValueError, match="Conflicting gene weights"):
        weight_vector(model, {"g1": .1, "g2": .2}, ["sink"], .01)
    assert all(g.functional for g in model.genes)


@pytest.mark.parametrize("kwargs", [dict(on_params=(np.nan, .001)), dict(off_params=(-1, 0)),
    dict(pfba_params=(True, 0)), dict(on_params=(.01, 0), on_list=["g1"]),
    dict(on_list=["missing"]), dict(gurobi_params={"Threads": 1})])
def test_invalid_parameters(model, kwargs):
    with pytest.raises((ValueError, TypeError)):
        cfr_optimize(model, solver="glpk", **kwargs)


def test_glpk_works_when_gurobipy_import_is_blocked():
    code = '''
import importlib.abc, sys
class BlockGurobi(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'gurobipy' or fullname.startswith('gurobipy.'):
            raise ImportError('deliberately unavailable')
sys.meta_path.insert(0, BlockGurobi())
import cobra
cobra.Configuration().solver = 'glpk'
from cfrpy import cfr_optimize
m = cobra.Model('test')
r = cobra.Reaction('r', lower_bound=0, upper_bound=1)
m.add_reactions([r]); m.objective = r
assert cfr_optimize(m, solver='glpk').status == 'optimal'
assert 'gurobipy' not in sys.modules
'''
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr + result.stdout


def test_failed_result_and_empty_results_are_not_exported(model):
    with pytest.raises(ValueError, match="empty"):
        get_fluxes({})
    results = apply_cfr(model, pd.DataFrame({"x": [0]}, index=["g1"]), solver="glpk")
    results["x"].solution.status = "infeasible"
    with pytest.raises(CFRSolverError):
        get_fluxes(results)


@pytest.mark.skipif(os.environ.get("AUTOCBM_REQUIRE_GUROBI") != "1", reason="Gurobi license requested only in Slurm")
def test_gurobi_preserves_custom_constraints_and_scores(model):
    model.add_cons_vars([model.problem.Constraint(model.reactions.sink.flux_expression,
                                                  ub=2.5, name="custom_limit")])
    model.solver = "gurobi"
    before = (str(model.objective.expression), model.objective.direction,
              len(model.solver.variables), len(model.solver.constraints),
              [r.bounds for r in model.reactions], model.solver.problem.Params.Threads)
    glpk = cfr_optimize(model, ["g1"], solver="glpk")
    gurobi = cfr_optimize(model, ["g1"], solver="gurobi", gurobi_params={"Threads": 2})
    assert gurobi.fluxes.to_numpy() == pytest.approx(glpk.fluxes.to_numpy())
    assert gurobi.cfr_score == pytest.approx(glpk.cfr_score)
    assert gurobi.diagnostics["max_constraint_violation"] < 1e-7
    assert gurobi.diagnostics["backend"] == "compact_gurobi"
    assert before == (str(model.objective.expression), model.objective.direction,
                      len(model.solver.variables), len(model.solver.constraints),
                      [r.bounds for r in model.reactions], model.solver.problem.Params.Threads)


@pytest.mark.skipif(os.environ.get("AUTOCBM_REQUIRE_GUROBI") != "1", reason="Gurobi license requested only in Slurm")
@pytest.mark.parametrize("kind", ["auxiliary", "forward_only"])
def test_gurobi_fallback_preserves_non_net_constraints(model, kind):
    if kind == "auxiliary":
        enzyme = model.problem.Variable("enzyme", lb=0, ub=2.5)
        model.add_cons_vars([enzyme])
        expression = model.reactions.sink.flux_expression - enzyme
        upper = 0
    else:
        expression = model.reactions.sink.forward_variable
        upper = 2.5
    model.add_cons_vars([model.problem.Constraint(expression, ub=upper, name="non_net_constraint")])
    sol = cfr_optimize(model, ["g1"], solver="gurobi", gurobi_params={"Threads": 2})
    assert sol.fluxes.sink == pytest.approx(2.5)
    assert sol.diagnostics["backend"] == "optlang"
    assert sol.diagnostics["max_constraint_violation"] < 1e-7


@pytest.mark.skipif(os.environ.get("AUTOCBM_REQUIRE_GUROBI") != "1", reason="Gurobi license requested only in Slurm")
@pytest.mark.parametrize("case", ["reverse", "large_on", "large_off", "minimize", "infeasible"])
def test_compact_backend_edge_cases_match_glpk(model, case):
    kwargs = dict(on_list=["g1"])
    if case == "reverse":
        for reaction in model.reactions:
            reaction.bounds = (-10, 0)
        model.objective = {}
        kwargs["on_params"] = (1, .2)
    elif case.startswith("large"):
        for reaction in model.reactions:
            reaction.bounds = (20000, 20000)
        if case == "large_off":
            kwargs = dict(off_list=["g1"])
    elif case == "minimize":
        model.objective_direction = "min"
        model.reactions.source.lower_bound = 2
    else:
        model.reactions.source.lower_bound = 2
        model.reactions.sink.upper_bound = 1
        with pytest.raises(CFRSolverError, match="infeasible"):
            cfr_optimize(model, solver="gurobi", gurobi_params={"Threads": 2}, **kwargs)
        return
    glpk = cfr_optimize(model, solver="glpk", **kwargs)
    gurobi = cfr_optimize(model, solver="gurobi",
        gurobi_params={"Threads": 2, "MIPGap": 0, "MIPGapAbs": 1e-10}, **kwargs)
    assert gurobi.fluxes.to_numpy() == pytest.approx(glpk.fluxes.to_numpy())
    assert gurobi.cfr_score == pytest.approx(glpk.cfr_score)
    assert gurobi.objective_value == pytest.approx(glpk.objective_value)
    assert gurobi.diagnostics["backend"] == "compact_gurobi"


@pytest.mark.parametrize("scale", [0, -1, float('nan'), float('inf'), True])
def test_invalid_objective_scale(model, scale):
    with pytest.raises((ValueError, TypeError), match="objective_scale"):
        cfr_optimize(model, solver="glpk", objective_scale=scale)


@pytest.mark.parametrize("scale", [1., 1e6])
def test_glpk_scaled_scores_keep_original_units_and_weights(model, scale):
    model.reactions.source.lower_bound = 2
    model.objective = model.problem.Objective(model.reactions.sink.flux_expression + 3, direction="min")
    sol = cfr_optimize(model, on_list=["sink"], off_list=["source"], solver="glpk",
        on_params=(.02, .1), off_params=(.03, .5), objective_scale=scale)
    assert sol.objective_value == pytest.approx(5., abs=1e-9)
    assert sol.cfr_score == pytest.approx(-5.025002, abs=1e-9)
    assert sol.diagnostics['cfr_on_reward'] == pytest.approx(.02)
    assert sol.diagnostics['cfr_off_penalty'] == pytest.approx(.045)
    assert sol.diagnostics['cfr_pfba_penalty'] == pytest.approx(2e-6)
    assert sol.diagnostics['cfr_score_reconstruction_error'] < 1e-9


@pytest.mark.skipif(os.environ.get("AUTOCBM_REQUIRE_GUROBI") != "1", reason="Licensed Slurm regression")
@pytest.mark.parametrize("fallback", [False, True])
def test_accuracy_policy_preserves_weights_units_and_source(model, fallback):
    model.solver = 'gurobi'
    if fallback:
        enzyme = model.problem.Variable('enzyme_accuracy', lb=0, ub=10)
        model.add_cons_vars([enzyme, model.problem.Constraint(
            model.reactions.sink.flux_expression-enzyme, ub=0, name='enzyme_accuracy_cap')])
    model.reactions.source.lower_bound = 2
    model.objective = model.problem.Objective(model.reactions.sink.flux_expression+3, direction='min')
    source_before = (model.solver.problem.Params.OptimalityTol, model.solver.problem.Params.MIPGapAbs,
                     str(model.objective.expression), len(model.solver.variables))
    kwargs = dict(on_list=['sink'], off_list=['source'], on_params=(.02,.1), off_params=(.03,.5),
                  solver='gurobi', gurobi_params={'Threads':2})
    sol = cfr_optimize(model, **kwargs)
    assert sol.objective_value == pytest.approx(5., abs=1e-10)
    assert sol.cfr_score == pytest.approx(-5.025002, abs=1e-10)
    assert sol.diagnostics['backend'] == ('optlang' if fallback else 'compact_gurobi')
    assert sol.diagnostics['objective_scale'] == 1e6
    assert sol.diagnostics['cfr_on_reward'] == pytest.approx(.02)
    assert sol.diagnostics['cfr_off_penalty'] == pytest.approx(.045)
    assert sol.diagnostics['cfr_pfba_penalty'] == pytest.approx(2e-6)
    assert sol.diagnostics['cfr_absolute_gap'] <= 1e-10
    assert sol.diagnostics['cfr_score_reconstruction_error'] < 1e-10
    raw = cfr_optimize(model, return_var='model', **kwargs)
    try:
        assert raw.ObjVal/raw._cfr_objective_scale == pytest.approx(sol.cfr_score, abs=1e-10)
        assert raw.Params.OptimalityTol == raw.Params.FeasibilityTol == raw.Params.IntFeasTol == 1e-9
        assert raw.Params.MIPGap == 0
        assert raw.Params.MIPGapAbs/raw._cfr_objective_scale == pytest.approx(1e-10)
    finally:
        raw.dispose()
    assert source_before == (model.solver.problem.Params.OptimalityTol, model.solver.problem.Params.MIPGapAbs,
                             str(model.objective.expression), len(model.solver.variables))


@pytest.mark.skipif(os.environ.get("AUTOCBM_REQUIRE_GUROBI") != "1", reason="Licensed Slurm regression")
def test_explicit_gurobi_overrides_retain_original_objective_units(model):
    params = dict(Threads=2, optimalitytol=1e-7, feasibilitytol=1e-8, IntFeasTol=1e-8,
        MIPGapAbs=2e-8, PoolGapAbs=.5, Cutoff=-100., BestObjStop=100., BestBdStop=-100.)
    before = dict(params)
    raw = cfr_optimize(model, on_list=['g1'], return_var='model', gurobi_params=params, objective_scale=1e3)
    try:
        assert raw.Params.OptimalityTol == 1e-7
        assert raw.Params.FeasibilityTol == raw.Params.IntFeasTol == 1e-8
        for name in ['MIPGapAbs','PoolGapAbs','Cutoff','BestObjStop','BestBdStop']:
            assert getattr(raw.Params,name)/raw._cfr_objective_scale == pytest.approx(params[name])
        assert raw.ObjVal/raw._cfr_objective_scale == pytest.approx(10.01-20e-6)
    finally:
        raw.dispose()
    assert params == before


@pytest.mark.skipif(os.environ.get("AUTOCBM_REQUIRE_GUROBI") != "1", reason="Licensed melanoma regression")
def test_melanoma_exchange_outlier_regression():
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    cobra.Configuration().solver = 'gurobi'
    gem = cobra.io.load_matlab_model(str(root/'gems/recon1_fixed.mat'))
    frame = pd.read_excel(root/'data/Melanoma-phs000452-recon1.xlsx', index_col=0)
    series = frame['SRR10842368'].dropna()
    series.index = series.index.map(str)
    with pytest.warns(UserWarning, match='takes precedence'):
        sol = cfr_optimize(gem, on_list=series.index[series>2].tolist(),
            off_list=series.index[series < -2].tolist(), gurobi_params={'Threads':2,'Seed':0,'TimeLimit':30})
    # Reference from independently scaled native MILP + full MILP variability.
    assert sol.cfr_score == pytest.approx(1.3175999919201, rel=0, abs=1e-10)
    assert -.76 <= sol.fluxes['EX_o2_e'] <= -.72
    assert sol.diagnostics['cfr_on_reward'] == pytest.approx(.19)
    assert sol.diagnostics['cfr_pfba_penalty'] == pytest.approx(.00025174747326, rel=0, abs=1e-9)
    assert sol.diagnostics['cfr_score_reconstruction_error'] < 1e-10
    assert sol.diagnostics['max_constraint_violation'] < 1e-9
