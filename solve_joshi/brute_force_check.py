"""Verify solve_basic against the EXACT optimum on small instances.

Brute force = try every possible visit order (all permutations), score each with
the package cost model, keep the cheapest. This is only feasible for small n, so
we use it purely as an "answer key" to confirm NN + 2-opt reaches the true
optimum. Not the solver — just a checker.

Run:  python solve_joshi/brute_force_check.py
"""
from __future__ import annotations

import random
from itertools import permutations
from pathlib import Path

from flight_sequence.models import Area, Problem, Visit, load_problem, route_cost
from flight_sequence.solver import solve_basic

ROOT = Path(__file__).resolve().parents[1]


def brute_force_cost(problem: Problem) -> float:
    """Exact minimum cost over every ordering (open path, no flips)."""
    ids = [a.id for a in problem.areas]
    best = float("inf")
    for perm in permutations(ids):
        c = route_cost(problem, [Visit(i) for i in perm], closed_loop=False)
        best = min(best, c)
    return best


def random_problem(n: int, rng: random.Random) -> Problem:
    """A random small instance with distinct entry/exit points per area."""
    areas = []
    for k in range(n):
        entry = (round(rng.uniform(0, 20), 2), round(rng.uniform(0, 20), 2))
        exit_ = (round(rng.uniform(0, 20), 2), round(rng.uniform(0, 20), 2))
        areas.append(Area(id=f"a{k}", polygon=(), entry=entry, exit=exit_))
    return Problem(name=f"rand_n{n}", areas=tuple(areas))


def check(problem: Problem) -> tuple[float, float, float]:
    """Return (solver_cost, optimal_cost, gap_percent)."""
    solver_cost = solve_basic(problem).cost
    optimal = brute_force_cost(problem)
    gap = 0.0 if optimal == 0 else 100.0 * (solver_cost - optimal) / optimal
    return solver_cost, optimal, gap


def main() -> None:
    print(f"{'instance':<18}{'solve_basic':>12}{'brute(opt)':>12}{'gap %':>9}  result")
    print("-" * 62)

    worst_gap = 0.0

    # 1) the public tiny fixture
    p = load_problem(ROOT / "data" / "sample_small.json")
    s, o, g = check(p)
    worst_gap = max(worst_gap, g)
    print(f"{'sample_small':<18}{s:>12.3f}{o:>12.3f}{g:>9.2f}  {'OPTIMAL' if g < 1e-6 else 'GAP'}")

    # 2) many random instances across sizes (brute force feasible up to ~8-9)
    rng = random.Random(20260623)
    for n in (4, 5, 6, 7, 8):
        for trial in range(6):
            p = random_problem(n, rng)
            s, o, g = check(p)
            worst_gap = max(worst_gap, g)
            tag = "OPTIMAL" if g < 1e-6 else f"GAP {g:.2f}%"
            print(f"{f'random n={n} #{trial}':<18}{s:>12.3f}{o:>12.3f}{g:>9.2f}  {tag}")

    print("-" * 62)
    if worst_gap < 1e-6:
        print("RESULT: solve_basic matched the EXACT optimum on every instance.")
    else:
        print(f"RESULT: worst optimality gap = {worst_gap:.3f}%")


if __name__ == "__main__":
    main()
