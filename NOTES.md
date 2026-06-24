Author: Himanshu Joshi
ETH Zurich

# Notes

## What this is

My understanding of the problem:
It is a Graph Theory optimization problem called the Travelling Salesman Problem (TSP).
The classical goal is to find the shortest possible route that visits each city exactly once (and, in the textbook version, returns to the starting point), while minimizing total cost and time.
A common heuristic approach is the Nearest Neighbour algorithm, where:
At each step, we move to the nearest unvisited city
We avoid revisiting cities
We try to reduce total travel distance (and indirectly cost/time)
We aim to avoid inefficient long routes or unnecessary detours

But in our case it's a bit tricky.

In our case, the problem is a variation of the classical Travelling Salesman Problem (TSP), but it has important differences due to real-world drone routing constraints.

Each "city" (area) is not a single point. Instead, every area has:

an entry point (where the drone arrives)
an exit point (where the drone leaves)
So the travel cost between two areas is defined as:
exit point of area A → entry point of area B

The movement inside each area is not part of the optimization, because it is already pre-planned by another system. Therefore, the optimization only focuses on the dead-flight between areas.

## Key Properties of the Problem

Asymmetric costs
The cost from A → B is not equal to B → A, because entry/exit points differ. So this is an Asymmetric TSP (ATSP).

Open path (not a cycle)
Unlike standard TSP, the route does not return to the starting point. It is a Hamiltonian path, not a Hamiltonian cycle.

Real cost focus
Only inter-area travel is minimized (empty flying time / dead distance). Every candidate route is scored with the package's route_cost, so the reported cost is exactly the one being graded.

## Solution Approach

1. Initial Construction – Nearest Neighbour

Start from a chosen area
Always move to the nearest unvisited area (based on exit >> entry cost)
Continue until all areas are visited
This is repeated from every possible starting area, keeping the cheapest result, so one unlucky start doesn't ruin the route. It gives a fast but not optimal path.

2. Route Improvement – Local Search
After constructing the initial path, optimization is applied:

2-opt (segment reversal) — reverses a stretch of the route to shorten it; in symmetric problems this removes path crossings.
Or-opt (node relocation) — moves a single area to a better position in the sequence.

## Important Insight

Because the problem is asymmetric, standard 2-opt alone is not sufficient. It can get stuck in poor configurations, because reversing a segment also reverses the direction of the legs inside it, so the directional cost is not preserved.

Therefore:

Or-opt plays a key role in improving the solution
Combined heuristics are needed for meaningful optimization

## Ideas I considered

- Brute force: rejected, explodes past ~10 areas.
- Nearest Neighbour alone: too rough.
- NN + 2-opt: better, but weak on the asymmetric cost.
- NN + 2-opt + Or-opt: what I chose.

## Results

mission_14: 193.7 → 77.2 (~60% less). sample_small: 22 → 4.

## How I checked it

Tests in `tests/test_joshi_solve_basic.py`: every area once, cost matches `route_cost`,
result beats and reorders the input, single area, repeated coordinates.

I also wrote a brute-force checker (`solve_joshi/brute_force_check.py`) that gives the
exact optimum on small inputs. It found a single 2-opt pass was ~32% off optimum, which
is why I added Or-opt the final version now matches the exact optimum on 30/31 small
cases.

## Complexity

~O(n^4) worst case, where n is the number of areas.

In simple words: the work grows fast as areas increase, but it is still polynomial,
not the factorial blow-up of brute force. So it stays fast for these sizes the
14-area and 26-area fixtures both solve in well under a second.

## What I'd improve with more time

- The 3 optional extensions: flips, closed-loop, large.
- Incremental cost deltas instead of full recompute, for big inputs.

## Assumptions and edge cases

- Zero or one area: cost 0, early return.
- Repeated or identical coordinates: zero length legs are fine.
- Nearest neighbour ties break on area id, so the output is deterministic.
- Distance is straight-line Euclidean, matching the package.

## AI assistance

Yes I used Claude Opus for analysing files, coordinate visualization, coding, and brute force testing.

Thank you 
