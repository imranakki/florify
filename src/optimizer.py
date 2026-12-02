"""Turn ranked flowers into a bouquet: integer stem counts x_i.

Problem (vectors are L1-normalized so the bouquet and the target are both distributions):

    b = (1/N) sum_i x_i f_i
    minimize  ||e - b||_1  -  (1/N) sum_i x_i (lambda r_i + mu o_i)
    subject to  sum_i x_i = N,  sum_i p_i x_i <= B,  0 <= x_i <= min(stock_i, max_per_flower),
                at least min_flowers distinct flowers, at most max_colors colors,
                at least min_focal focal stems, at most max_filler_share filler stems.

r_i is the ranking score of flower i and o_i is 1 when its meanings fit the detected occasion.
lambda keeps well-ranked flowers in the bouquet; mu keeps occasion-appropriate flowers in it. mu was
tuned on the development scenarios (data/raw/manual/dev_scenarios.csv), never on the test scenarios.

Two solvers:
    greedy_bouquet:  adds one stem at a time, the stem that lowers the objective most.
    cpsat_bouquet:   exact solution with Google OR-Tools CP-SAT on integer-scaled values.
"""

import time

import numpy as np

SCALE = 1000
DEMO_STOCK = 24
OCCASION_WEIGHT = 1.2


def default_constraints(total_stems=12, budget=None):
    return {
        "total_stems": total_stems,
        "budget": budget,
        "min_flowers": min(3, total_stems),
        "max_per_flower": max(1, int(np.ceil(total_stems / 2))),
        "max_colors": 3,
        "min_focal": 1,
        "max_filler_share": 0.4,
        "relevance_weight": 0.2,
        "occasion_weight": OCCASION_WEIGHT,
    }


def normalize_rows(matrix):
    sums = matrix.sum(axis=1, keepdims=True)
    return np.divide(matrix, sums, out=np.zeros_like(matrix, dtype=float), where=sums > 0)


def stem_bonus(candidates, c):
    """Reward per stem of flower i: lambda * r_i + mu * o_i."""
    occasion = candidates.get("occasion", np.zeros(len(candidates["relevance"])))
    return c["relevance_weight"] * candidates["relevance"] + c.get("occasion_weight", 0.0) * occasion


def objective(x, F, e, bonus, N):
    b = x @ F / N
    return np.abs(e - b).sum() - (x @ bonus) / N


def check_constraints(x, candidates, c):
    """Return the list of hard constraints the stem counts break (empty list when feasible)."""
    problems = []
    if x.sum() != c["total_stems"]:
        problems.append(f"total stems {int(x.sum())} != {c['total_stems']}")
    if c["budget"] is not None and x @ candidates["price"] > c["budget"] + 1e-9:
        problems.append(f"cost {x @ candidates['price']:.2f} > budget {c['budget']:.2f}")
    if (x > np.minimum(candidates["stock"], c["max_per_flower"])).any():
        problems.append("stock or max_per_flower exceeded")
    if (x > 0).sum() < c["min_flowers"]:
        problems.append(f"fewer than {c['min_flowers']} distinct flowers")
    colors = {color for color, used in zip(candidates["color"], x > 0) if used and color != "Any"}
    if len(colors) > c["max_colors"]:
        problems.append(f"{len(colors)} colors > {c['max_colors']}")
    if x[candidates["role"] == "focal"].sum() < c["min_focal"]:
        problems.append("no focal flower")
    if x[np.isin(candidates["role"], ["filler", "greenery"])].sum() > c["max_filler_share"] * c["total_stems"]:
        problems.append("too many filler stems")
    return problems


def greedy_bouquet(candidates, target, constraints):
    """Baseline: add the single stem that most improves the objective, while respecting limits."""
    start = time.perf_counter()
    c = constraints
    F = normalize_rows(candidates["vectors"])
    e = target / target.sum()
    bonus = stem_bonus(candidates, c)
    N, n = c["total_stems"], len(F)
    upper = np.minimum(candidates["stock"], c["max_per_flower"])
    is_focal = candidates["role"] == "focal"
    is_filler = np.isin(candidates["role"], ["filler", "greenery"])
    cheapest = candidates["price"].min()
    x = np.zeros(n, dtype=int)

    for step in range(N):
        remaining_after = N - step - 1
        used = x > 0
        colors = {col for col, u in zip(candidates["color"], used) if u and col != "Any"}
        best, best_value = None, np.inf
        for i in range(n):
            if x[i] >= upper[i]:
                continue
            if c["budget"] is not None and x @ candidates["price"] + candidates["price"][i] + remaining_after * cheapest > c["budget"] + 1e-9:
                continue
            if not used[i] and candidates["color"][i] != "Any" and candidates["color"][i] not in colors and len(colors) >= c["max_colors"]:
                continue
            if is_filler[i] and x[is_filler].sum() + 1 > c["max_filler_share"] * N:
                continue
            # Reserve the remaining steps for diversity and a focal flower when still missing.
            distinct_needed = c["min_flowers"] - used.sum() - (0 if used[i] else 1)
            if distinct_needed > remaining_after:
                continue
            if x[is_focal].sum() + is_focal[i] < c["min_focal"] and remaining_after == 0:
                continue
            trial = x.copy()
            trial[i] += 1
            value = objective(trial, F, e, bonus, step + 1)
            if value < best_value:
                best, best_value = i, value
        if best is None:
            break
        x[best] += 1

    problems = check_constraints(x, candidates, c)
    return {
        "x": x,
        "status": "feasible" if not problems else "infeasible",
        "violations": problems,
        "objective": float(objective(x, F, e, bonus, N)) if x.sum() else None,
        "l1_distance": float(np.abs(e - x @ F / N).sum()) if x.sum() == N else None,
        "seconds": time.perf_counter() - start,
        "solver": "greedy",
    }


def cpsat_bouquet(candidates, target, constraints, time_limit=5.0):
    """Exact integer program. Floats are multiplied by SCALE and rounded to integers."""
    from ortools.sat.python import cp_model

    start = time.perf_counter()
    c = constraints
    F = normalize_rows(candidates["vectors"])
    e = target / target.sum()
    N, n, m = c["total_stems"], F.shape[0], F.shape[1]
    F_int = np.rint(F * SCALE).astype(int)
    # The target for sum_i x_i F_ij is N * e_j, scaled to integers.
    T_int = np.rint(e * N * SCALE).astype(int)
    bonus_int = np.rint(SCALE * stem_bonus(candidates, c)).astype(int)
    upper = np.minimum(candidates["stock"], c["max_per_flower"]).astype(int)

    model = cp_model.CpModel()
    x = [model.NewIntVar(0, int(upper[i]), f"x_{i}") for i in range(n)]
    used = [model.NewBoolVar(f"used_{i}") for i in range(n)]
    for i in range(n):
        model.Add(x[i] >= 1).OnlyEnforceIf(used[i])
        model.Add(x[i] == 0).OnlyEnforceIf(used[i].Not())
    model.Add(sum(x) == N)
    if c["budget"] is not None:
        prices_cents = np.rint(candidates["price"] * 100).astype(int)
        model.Add(sum(int(p) * x[i] for i, p in enumerate(prices_cents)) <= int(round(c["budget"] * 100)))
    model.Add(sum(used) >= c["min_flowers"])
    focal = [x[i] for i in range(n) if candidates["role"][i] == "focal"]
    if focal:
        model.Add(sum(focal) >= c["min_focal"])
    elif c["min_focal"] > 0:
        model.AddBoolOr([])  # no focal flower among the candidates: infeasible by construction
    filler = [x[i] for i in range(n) if candidates["role"][i] in ("filler", "greenery")]
    if filler:
        model.Add(sum(filler) <= int(np.floor(c["max_filler_share"] * N)))
    colors = sorted({col for col in candidates["color"] if col != "Any"})
    color_used = {col: model.NewBoolVar(f"color_{col}") for col in colors}
    for i in range(n):
        if candidates["color"][i] != "Any":
            model.AddImplication(used[i], color_used[candidates["color"][i]])
    model.Add(sum(color_used.values()) <= c["max_colors"])

    # d_j >= |T_j - sum_i x_i F_ij| is written as two linear inequalities.
    deviations = []
    for j in range(m):
        d = model.NewIntVar(0, N * SCALE, f"d_{j}")
        weighted_sum = sum(int(F_int[i, j]) * x[i] for i in range(n) if F_int[i, j])
        model.Add(d >= int(T_int[j]) - weighted_sum)
        model.Add(d >= weighted_sum - int(T_int[j]))
        deviations.append(d)
    model.Minimize(sum(deviations) - sum(int(r) * x[i] for i, r in enumerate(bonus_int)))

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit
    solver.parameters.num_workers = 8
    solver.parameters.random_seed = 42
    status = solver.Solve(model)
    status_name = {cp_model.OPTIMAL: "optimal", cp_model.FEASIBLE: "feasible",
                   cp_model.INFEASIBLE: "infeasible"}.get(status, "unknown")
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return {"x": np.zeros(n, dtype=int), "status": status_name, "violations": ["no feasible bouquet"],
                "objective": None, "l1_distance": None, "seconds": time.perf_counter() - start, "solver": "cpsat"}
    x_values = np.array([solver.Value(v) for v in x])
    return {
        "x": x_values,
        "status": status_name,
        "violations": check_constraints(x_values, candidates, c),
        "objective": float(objective(x_values, F, e, stem_bonus(candidates, c), N)),
        "l1_distance": float(np.abs(e - x_values @ F / N).sum()),
        "seconds": time.perf_counter() - start,
        "solver": "cpsat",
    }


def make_candidates(ranked, vectors, flower_index, stock=DEMO_STOCK):
    """Collect the arrays the solvers need from the ranked flower table."""
    rows = [flower_index[fid] for fid in ranked["flower_id"]]
    return {
        "flower_id": ranked["flower_id"].to_numpy(),
        "vectors": vectors[rows],
        "price": ranked["demo_price_cad"].to_numpy(dtype=float),
        "stock": np.full(len(ranked), stock),
        "color": ranked["color"].to_numpy(),
        "role": ranked["role"].to_numpy(),
        "relevance": np.clip(ranked["score"].to_numpy(dtype=float), 0, None),
        "occasion": ranked["occasion_score"].to_numpy(dtype=float) if "occasion_score" in ranked else np.zeros(len(ranked)),
    }


# Constraints dropped, in this order, when the full problem has no solution.
RELAXATION_ORDER = [("max_colors", 99), ("min_flowers", 1), ("min_focal", 0), ("max_filler_share", 1.0)]


def optimize_bouquet(candidates, target, constraints, solver="cpsat"):
    """Solve, and relax soft constraints one by one if no bouquet fits. Budget and size stay hard."""
    solve = cpsat_bouquet if solver == "cpsat" else greedy_bouquet
    c = dict(constraints)
    relaxed = []
    result = solve(candidates, target, c)
    for key, value in RELAXATION_ORDER:
        if not result["violations"]:
            break
        c[key] = value
        relaxed.append(key)
        result = solve(candidates, target, c)
    result["relaxed"] = relaxed
    result["constraints"] = c
    return result
