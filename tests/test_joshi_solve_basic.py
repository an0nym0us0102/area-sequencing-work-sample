# Tests for solve_basic: route validity, cost consistency, and edge cases.
# Author: Himanshu Joshi

from pathlib import Path

import pytest

from flight_sequence.models import Area, Problem, Visit, load_problem, route_cost
from flight_sequence.solver import solve_basic

ROOT = Path(__file__).resolve().parents[1]
MISSION_14 = ROOT / "data" / "mission_14.json"
SAMPLE_SMALL = ROOT / "data" / "sample_small.json"


def naive_cost(problem):
    order = tuple(Visit(a.id) for a in problem.areas)
    return route_cost(problem, order, closed_loop=False)


def make_problem(*specs):
    # specs: (id, entry, exit) tuples; polygon is unused in the cost so omit it.
    areas = tuple(Area(id=i, polygon=(), entry=e, exit=x) for i, e, x in specs)
    return Problem(name="synthetic", areas=areas)


def test_visits_every_area_once():
    problem = load_problem(MISSION_14)
    ids = [v.area_id for v in solve_basic(problem).visits]
    assert sorted(ids) == sorted(a.id for a in problem.areas)


def test_cost_matches_model():
    problem = load_problem(MISSION_14)
    route = solve_basic(problem)
    assert route.cost == pytest.approx(route_cost(problem, route.visits, closed_loop=False))


def test_baseline_never_flips():
    route = solve_basic(load_problem(MISSION_14))
    assert all(not v.flipped for v in route.visits)


def test_not_worse_than_naive():
    problem = load_problem(MISSION_14)
    assert solve_basic(problem).cost <= naive_cost(problem) + 1e-9


def test_mission14_improves_and_reorders():
    problem = load_problem(MISSION_14)
    route = solve_basic(problem)
    assert route.cost < naive_cost(problem)
    assert [v.area_id for v in route.visits] != [a.id for a in problem.areas]


def test_single_area_is_zero_cost():
    route = solve_basic(make_problem(("only", (1.0, 1.0), (2.0, 2.0))))
    assert [v.area_id for v in route.visits] == ["only"]
    assert route.cost == pytest.approx(0.0)


def test_repeated_coordinates_ok():
    problem = make_problem(
        ("A", (0.0, 0.0), (1.0, 0.0)),
        ("B", (1.0, 0.0), (2.0, 0.0)),  # B.entry sits on A.exit
        ("C", (2.0, 0.0), (2.0, 0.0)),  # degenerate area: entry == exit
    )
    route = solve_basic(problem)
    assert {v.area_id for v in route.visits} == {"A", "B", "C"}
    assert route.cost == pytest.approx(route_cost(problem, route.visits, closed_loop=False))


def test_sample_small_valid():
    problem = load_problem(SAMPLE_SMALL)
    route = solve_basic(problem)
    assert {v.area_id for v in route.visits} == {a.id for a in problem.areas}
