from __future__ import annotations

from .models import Problem, Route, Visit, distance, route_cost


def solve_basic(problem: Problem) -> Route:
    """Order the areas to minimise total dead-flight between them.

    This is an open-path, asymmetric TSP: each area is entered at `entry` and left
    at `exit`, and we only pay for the hop from one area's exit to the next one's
    entry. Because entry and exit differ, A->B and B->A cost differently, so order
    matters.

    Build a nearest-neighbour route from every possible start, improve each with
    2-opt and Or-opt, and keep the cheapest. 2-opt alone is weak on asymmetric
    costs (reversing a segment flips its internal legs), so Or-opt's relocate move
    does most of the repair.
    """
    areas = problem.areas
    if len(areas) <= 1:
        visits = tuple(Visit(a.id) for a in areas)
        return Route(visits=visits, cost=route_cost(problem, visits, closed_loop=False))

    order = _best_route(problem)
    visits = tuple(Visit(area_id) for area_id in order)
    return Route(visits=visits, cost=route_cost(problem, visits, closed_loop=False))


def _cost(problem: Problem, order: list[str]) -> float:
    return route_cost(problem, [Visit(i) for i in order], closed_loop=False)


def _best_route(problem: Problem) -> list[str]:
    best, best_cost = None, float("inf")
    for start in problem.areas:
        order, cost = _local_search(problem, _nearest_neighbour(problem, start.id))
        if cost < best_cost:
            best, best_cost = order, cost
    assert best is not None
    return best


def _nearest_neighbour(problem: Problem, start_id: str) -> list[str]:
    by_id = {a.id: a for a in problem.areas}
    order = [start_id]
    seen = {start_id}
    pos = by_id[start_id].exit
    while len(order) < len(problem.areas):
        nxt = min(
            (a for a in problem.areas if a.id not in seen),
            key=lambda a: (distance(pos, a.entry), a.id),  # id tiebreak -> deterministic
        )
        order.append(nxt.id)
        seen.add(nxt.id)
        pos = nxt.exit
    return order


def _local_search(problem: Problem, order: list[str]) -> tuple[list[str], float]:
    cost = _cost(problem, order)
    while True:
        order, _ = _two_opt(problem, order)
        order, new_cost = _or_opt(problem, order)
        if new_cost >= cost - 1e-9:
            return order, new_cost
        cost = new_cost


def _two_opt(problem: Problem, order: list[str]) -> tuple[list[str], float]:
    """Reverse segments while it lowers cost; full recompute since cost is asymmetric."""
    best = list(order)
    best_cost = _cost(problem, best)
    improved = True
    while improved:
        improved = False
        for i in range(len(best) - 1):
            for j in range(i + 1, len(best)):
                cand = best[:i] + best[i : j + 1][::-1] + best[j + 1 :]
                cost = _cost(problem, cand)
                if cost < best_cost - 1e-9:
                    best, best_cost, improved = cand, cost, True
    return best, best_cost


def _or_opt(problem: Problem, order: list[str]) -> tuple[list[str], float]:
    """Relocate a single area to a better position (no reversal)."""
    best = list(order)
    best_cost = _cost(problem, best)
    improved = True
    while improved:
        improved = False
        for i in range(len(best)):
            node = best[i]
            rest = best[:i] + best[i + 1 :]
            for j in range(len(rest) + 1):
                if j == i:
                    continue
                cand = rest[:j] + [node] + rest[j:]
                cost = _cost(problem, cand)
                if cost < best_cost - 1e-9:
                    best, best_cost, improved = cand, cost, True
    return best, best_cost


def solve_with_flips(problem: Problem) -> Route:
    """Optional extension: allow area direction choices."""
    raise NotImplementedError("optional extension")


def solve_closed_loop(problem: Problem) -> Route:
    """Optional extension: use problem.home when present."""
    raise NotImplementedError("optional extension")


def solve_large(problem: Problem) -> Route:
    """Optional extension: handle larger missions."""
    raise NotImplementedError("optional extension")
