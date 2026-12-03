"""Numerical policy without changing CFR's relative objective weights."""
from __future__ import annotations

from typing import Any, Mapping

GUROBI_OBJECTIVE_SCALE = 1e6
GUROBI_DEFAULTS = dict(FeasibilityTol=1e-9, OptimalityTol=1e-9,
                      IntFeasTol=1e-9, MIPGap=0., MIPGapAbs=1e-10)
# The public parameter mapping retains the original CFR objective units.
OBJECTIVE_UNIT_PARAMETERS = frozenset({
    "mipgapabs", "poolgapabs", "cutoff", "bestobjstop", "bestbdstop"})


def configure_gurobi(problem: Any, params: Mapping[str, Any],
                     objective_scale: float, timeout: float | None = None) -> None:
    """Set accuracy defaults, then respect explicit case-insensitive overrides."""
    problem.setParam("OutputFlag", 0)
    if timeout is not None:
        problem.setParam("TimeLimit", float(timeout))
    for name, value in (*GUROBI_DEFAULTS.items(), *params.items()):
        if name.lower() in OBJECTIVE_UNIT_PARAMETERS:
            value = float(value)
            # Gurobi uses +/-1e100 as infinity, including stopping defaults.
            if abs(value) < 1e100:
                value *= objective_scale
        problem.setParam(name, value)


def gurobi_diagnostics(problem: Any, objective_scale: float) -> dict[str, Any]:
    """All CFR scores and absolute gaps are in the caller's original units."""
    value = float(problem.ObjVal) / objective_scale
    bound = float(problem.ObjBound) / objective_scale if problem.IsMIP else value
    return dict(objective_scale=objective_scale, solver_objective_value=float(problem.ObjVal),
        cfr_score=value, cfr_objective_bound=bound, cfr_absolute_gap=abs(value-bound),
        mip_gap=float(problem.MIPGap) if problem.IsMIP else 0.,
        max_integrality_violation=float(problem.IntVio) if problem.IsMIP else 0.,
        feasibility_tolerance=float(problem.Params.FeasibilityTol),
        optimality_tolerance=float(problem.Params.OptimalityTol),
        integrality_tolerance=float(problem.Params.IntFeasTol),
        relative_gap_tolerance=float(problem.Params.MIPGap),
        absolute_gap_tolerance=float(problem.Params.MIPGapAbs)/objective_scale,
        gurobi_internal_objective_scale=float(problem.Params.ObjScale))


def score_components(original: float, reward: float, off: float, pfba: float,
                     score: float) -> dict[str, float]:
    reconstructed = original + reward - off - pfba
    return dict(cfr_original_signed_objective=original, cfr_on_reward=reward,
        cfr_off_penalty=off, cfr_pfba_penalty=pfba,
        cfr_score_reconstructed=reconstructed,
        cfr_score_reconstruction_error=abs(score-reconstructed))
