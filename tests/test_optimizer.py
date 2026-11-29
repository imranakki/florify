import numpy as np
import pytest

from src.optimizer import check_constraints, cpsat_bouquet, default_constraints, greedy_bouquet, optimize_bouquet


def make_candidates(n=6, seed=0):
    rng = np.random.default_rng(seed)
    return {
        "flower_id": np.arange(n),
        "vectors": rng.random((n, 28)),
        "price": np.array([3.5, 2.0, 1.5, 4.0, 1.0, 2.5][:n]),
        "stock": np.full(n, 24),
        "color": np.array(["Pink", "White", "Any", "Red", "Any", "Yellow"][:n]),
        "role": np.array(["focal", "secondary", "filler", "focal", "greenery", "secondary"][:n]),
        "relevance": rng.random(n),
    }


@pytest.mark.parametrize("solver", [greedy_bouquet, cpsat_bouquet])
@pytest.mark.parametrize("stems,budget", [(12, 40.0), (6, None), (20, 60.0)])
def test_solutions_respect_every_hard_constraint(solver, stems, budget):
    candidates = make_candidates()
    target = np.random.default_rng(1).random(28)
    c = default_constraints(stems, budget)
    result = solver(candidates, target, c)
    assert result["status"] in {"optimal", "feasible"}
    assert check_constraints(result["x"], candidates, c) == []
    assert result["x"].sum() == stems
    if budget:
        assert result["x"] @ candidates["price"] <= budget + 1e-9


def test_cpsat_is_never_worse_than_greedy():
    candidates = make_candidates()
    target = np.random.default_rng(2).random(28)
    c = default_constraints(12, 40.0)
    assert cpsat_bouquet(candidates, target, c)["objective"] <= greedy_bouquet(candidates, target, c)["objective"] + 1e-9


def test_impossible_budget_is_reported_not_crashing():
    candidates = make_candidates()
    result = optimize_bouquet(candidates, np.ones(28), default_constraints(12, 5.0), "cpsat")
    assert result["violations"]
    assert result["status"] == "infeasible"


def test_soft_constraints_relax_when_needed():
    candidates = make_candidates()
    c = default_constraints(12, 40.0)
    c["max_colors"] = 0  # forces the color rule to be relaxed
    result = optimize_bouquet(candidates, np.ones(28), c, "cpsat")
    assert "max_colors" in result["relaxed"] and not result["violations"]
