"""Sandbox experiment: can multi-start + Or-opt close the optimality gap?

Reimplements candidate heuristics here, scores
them with the package cost model, and compares to the brute-force optimum on the
same instances used by brute_force_check.py.

Run:  python solve_joshi/improve_experiment.py
"""
from __future__ import annotations

import random
from itertools import permutations
from pathlib import Path

from flight_sequence.models import Area, Problem, Visit, load_problem, route_cost

ROOT = Path(__file__).resolve().parents[1]


def cost(problem, order):
    return route_cost(problem, [Visit(i) for i in order], closed_loop=False)


def brute(problem):
    ids = [a.id for a in problem.areas]
    return min(cost(problem, p) for p in permutations(ids))


# ---- current solver's strategy: best NN start, then 2-opt that one ----------
def nn_from(problem, start_id):
    areas = problem.areas
    by_id = {a.id: a for a in areas}
    order = [start_id]
    visited = {start_id}
    cur = by_id[start_id].exit
    from flight_sequence.models import distance
    while len(order) < len(areas):
        nxt = min((a for a in areas if a.id not in visited),
                  key=lambda a: (distance(cur, a.entry), a.id))
        order.append(nxt.id)
        visited.add(nxt.id)
        cur = nxt.exit
    return order


def two_opt(problem, order):
    best = list(order)
    bc = cost(problem, best)
    improved = True
    while improved:
        improved = False
        for i in range(len(best) - 1):
            for j in range(i + 1, len(best)):
                cand = best[:i] + best[i:j + 1][::-1] + best[j + 1:]
                c = cost(problem, cand)
                if c < bc - 1e-9:
                    best, bc, improved = cand, c, True
    return best, bc


def or_opt(problem, order):
    """Relocate a single area to a better position (no reversal)."""
    best = list(order)
    bc = cost(problem, best)
    improved = True
    while improved:
        improved = False
        for i in range(len(best)):
            node = best[i]
            rest = best[:i] + best[i + 1:]
            for j in range(len(rest) + 1):
                cand = rest[:j] + [node] + rest[j:]
                c = cost(problem, cand)
                if c < bc - 1e-9:
                    best, bc, improved = cand, c, True
    return best, bc


def current(problem):
    """Mirror of solve_basic: best NN start, then 2-opt once."""
    areas = problem.areas
    best_order, best_cost = None, float("inf")
    for a in areas:
        o = nn_from(problem, a.id)
        c = cost(problem, o)
        if c < best_cost:
            best_order, best_cost = o, c
    o, c = two_opt(problem, best_order)
    return c


def improved(problem):
    """Multi-start: from every NN route, alternate 2-opt and Or-opt; keep best."""
    areas = problem.areas
    best_cost = float("inf")
    for a in areas:
        order = nn_from(problem, a.id)
        c = cost(problem, order)
        # local search: alternate the two move types until neither improves
        while True:
            order, c2 = two_opt(problem, order)
            order, c3 = or_opt(problem, order)
            if c3 >= c - 1e-9:
                c = c3
                break
            c = c3
        best_cost = min(best_cost, c)
    return best_cost


def random_problem(n, rng):
    areas = []
    for k in range(n):
        e = (round(rng.uniform(0, 20), 2), round(rng.uniform(0, 20), 2))
        x = (round(rng.uniform(0, 20), 2), round(rng.uniform(0, 20), 2))
        areas.append(Area(id=f"a{k}", polygon=(), entry=e, exit=x))
    return Problem(name=f"rand_n{n}", areas=tuple(areas))


def main():
    rng = random.Random(20260623)  # same seed as brute_force_check.py
    instances = [load_problem(ROOT / "data" / "sample_small.json")]
    for n in (4, 5, 6, 7, 8):
        for _ in range(6):
            instances.append(random_problem(n, rng))

    print(f"{'instance':<16}{'current':>10}{'improved':>10}{'optimum':>10}"
          f"{'cur gap%':>10}{'imp gap%':>10}")
    print("-" * 66)
    worst_cur = worst_imp = 0.0
    cur_hits = imp_hits = 0
    for p in instances:
        opt = brute(p)
        cc = current(p)
        ic = improved(p)
        cg = 0.0 if opt == 0 else 100 * (cc - opt) / opt
        ig = 0.0 if opt == 0 else 100 * (ic - opt) / opt
        worst_cur, worst_imp = max(worst_cur, cg), max(worst_imp, ig)
        cur_hits += cg < 1e-6
        imp_hits += ig < 1e-6
        print(f"{p.name:<16}{cc:>10.3f}{ic:>10.3f}{opt:>10.3f}{cg:>10.2f}{ig:>10.2f}")
    n = len(instances)
    print("-" * 66)
    print(f"current : worst gap {worst_cur:6.2f}%   hit optimum {cur_hits}/{n}")
    print(f"improved: worst gap {worst_imp:6.2f}%   hit optimum {imp_hits}/{n}")


if __name__ == "__main__":
    main()
