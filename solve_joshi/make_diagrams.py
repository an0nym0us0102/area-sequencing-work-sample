"""Generate explanatory PNG diagrams for the flight-area-sequencing task.

Each PNG explains ONE part of the take-home in plain visual terms:
  01 - what the data is (an "area": polygon + entry/exit)
  02 - the core task: pick a visit ORDER, cost = dead-flight between areas
  03 - solve_basic on mission_14 (naive input order vs nearest-neighbor + 2-opt)
  04 - solve_with_flips (direction choices)
  05 - solve_closed_loop (start & end at home)
  06 - solve_large (26 areas, heuristic)

Run:  python solve_joshi/make_diagrams.py
"""
from __future__ import annotations

import json
from math import hypot
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "solve_joshi"

# ---- colors ----
C_POLY = "#cfe3f7"
C_POLY_EDGE = "#5b8fbf"
C_ENTRY = "#2e7d32"
C_EXIT = "#c62828"
C_DEAD = "#9c27b0"
C_HOME = "#ff8f00"
C_INTERNAL = "#888888"


# ------------------------------------------------------------------ helpers
def load(name: str) -> dict:
    return json.loads((DATA / name).read_text())


def dist(a, b) -> float:
    return hypot(a[0] - b[0], a[1] - b[1])


def draw_area(ax, area, show_poly=True, label=True, lw=1.0):
    poly = area.get("polygon") or []
    if show_poly and poly:
        xs = [p[0] for p in poly] + [poly[0][0]]
        ys = [p[1] for p in poly] + [poly[0][1]]
        ax.fill(xs, ys, color=C_POLY, ec=C_POLY_EDGE, lw=lw, zorder=1, alpha=0.8)
    en, ex = area["entry"], area["exit"]
    # internal (fixed) path = entry -> exit, drawn dashed grey
    ax.plot([en[0], ex[0]], [en[1], ex[1]], color=C_INTERNAL, ls=":", lw=1.2, zorder=2)
    ax.scatter(*en, color=C_ENTRY, s=40, zorder=4)
    ax.scatter(*ex, color=C_EXIT, s=40, marker="s", zorder=4)
    if label:
        cx = sum(p[0] for p in poly) / len(poly) if poly else (en[0] + ex[0]) / 2
        cy = sum(p[1] for p in poly) / len(poly) if poly else (en[1] + ex[1]) / 2
        ax.text(cx, cy, area["id"], ha="center", va="center",
                fontsize=8, fontweight="bold", zorder=5,
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.7))


def arrow(ax, a, b, color, lw=1.8, alpha=1.0, ls="-"):
    ax.add_patch(FancyArrowPatch(
        a, b, arrowstyle="-|>", mutation_scale=12,
        color=color, lw=lw, alpha=alpha, ls=ls, zorder=3,
        shrinkA=4, shrinkB=4))


def route_legs(areas_by_id, order, flips=None, home=None):
    """Yield (from_point, to_point) dead-flight legs for a visit order."""
    flips = flips or {}
    prev = home
    for aid in order:
        a = areas_by_id[aid]
        en, ex = (a["exit"], a["entry"]) if flips.get(aid) else (a["entry"], a["exit"])
        if prev is not None:
            yield prev, en
        prev = ex
    if home is not None:
        yield prev, home


def total_cost(areas_by_id, order, flips=None, home=None):
    return sum(dist(a, b) for a, b in route_legs(areas_by_id, order, flips, home))


def base_ax(ax, title):
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_aspect("equal")
    ax.grid(True, ls=":", alpha=0.3)


# ------------------------------------------------------------ solver (NN+2opt)
def nearest_neighbor(areas_by_id, ids, home=None):
    remaining = list(ids)
    order = []
    cur = home if home is not None else areas_by_id[remaining[0]]["entry"]
    while remaining:
        best, bd = None, None
        for aid in remaining:
            d = dist(cur, areas_by_id[aid]["entry"])
            if bd is None or d < bd:
                best, bd = aid, d
        order.append(best)
        cur = areas_by_id[best]["exit"]
        remaining.remove(best)
    return order


def two_opt(areas_by_id, order, home=None):
    improved = True
    best = order[:]
    best_cost = total_cost(areas_by_id, best, home=home)
    while improved:
        improved = False
        for i in range(len(best) - 1):
            for j in range(i + 1, len(best)):
                cand = best[:i] + best[i:j + 1][::-1] + best[j + 1:]
                c = total_cost(areas_by_id, cand, home=home)
                if c < best_cost - 1e-9:
                    best, best_cost, improved = cand, c, True
    return best, best_cost


# =================================================================== diagrams
def fig01_what_is_an_area():
    d = load("sample_small.json")
    area = d["areas"][0]
    fig, ax = plt.subplots(figsize=(8, 6))
    base_ax(ax, "1 — What one 'area' is")
    draw_area(ax, area, label=False)
    en, ex = area["entry"], area["exit"]
    ax.annotate("ENTRY\n(drone arrives here)", en, xytext=(en[0]-1.2, en[1]+1.4),
                fontsize=9, color=C_ENTRY, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=C_ENTRY))
    ax.annotate("EXIT\n(drone leaves here)", ex, xytext=(ex[0]+0.3, ex[1]-1.6),
                fontsize=9, color=C_EXIT, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=C_EXIT))
    ax.annotate("polygon = the survey plot\n(CONTEXT ONLY — ignored in cost)",
                (area["polygon"][2]), xytext=(ex[0]-2.0, ex[1]+2.2), fontsize=9,
                color=C_POLY_EDGE, arrowprops=dict(arrowstyle="->", color=C_POLY_EDGE))
    ax.annotate("internal coverage path\n(planned by ANOTHER system — fixed)",
                ((en[0]+ex[0])/2, (en[1]+ex[1])/2),
                xytext=(en[0]-2.5, en[1]-2.2), fontsize=9, color=C_INTERNAL,
                arrowprops=dict(arrowstyle="->", color=C_INTERNAL))
    ax.set_xlim(-4, 9); ax.set_ylim(-4, 6)
    fig.text(0.5, 0.02,
             "You receive a LIST of these. You do NOT plan what happens inside an "
             "area — only the order to visit them.",
             ha="center", fontsize=9, style="italic")
    fig.tight_layout(rect=[0, 0.05, 1, 1])
    fig.savefig(OUT / "01_what_is_an_area.png", dpi=140)
    plt.close(fig)


def fig02_what_is_the_cost():
    d = load("sample_small.json")
    abi = {a["id"]: a for a in d["areas"]}
    order = [a["id"] for a in d["areas"]]
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.set_title("2 — The cost = total DEAD-FLIGHT between areas", fontsize=12,
                 fontweight="bold")
    ax.set_aspect("auto")
    ax.grid(True, ls=":", alpha=0.3)
    for a in d["areas"]:
        draw_area(ax, a)
    for fr, to in route_legs(abi, order):
        arrow(ax, fr, to, C_DEAD, lw=2.2)
    cost = total_cost(abi, order)
    ax.set_ylim(-1.6, 1.8)
    ax.text(0.01, 0.96,
            f"purple = travel you PAY for (exit → next entry)   |   "
            f"grey dotted = free (internal, fixed)   |   "
            f"this order's cost = {cost:.2f}",
            transform=ax.transAxes, va="top", fontsize=9,
            bbox=dict(boxstyle="round", fc="#f6e9fb", ec=C_DEAD))
    fig.text(0.5, 0.03, "Goal: choose the visit order that makes the total purple "
                        "distance as small as possible. (This is a Travelling-Salesman problem.)",
             ha="center", fontsize=9, style="italic")
    fig.tight_layout(rect=[0, 0.06, 1, 1])
    fig.savefig(OUT / "02_what_is_the_cost.png", dpi=140)
    plt.close(fig)


def fig03_basic_before_after():
    d = load("mission_14.json")
    abi = {a["id"]: a for a in d["areas"]}
    ids = [a["id"] for a in d["areas"]]

    naive = ids
    nn = nearest_neighbor(abi, ids)
    opt, _ = two_opt(abi, nn)

    fig, axes = plt.subplots(1, 2, figsize=(15, 7))
    for ax, order, name in [
        (axes[0], naive, "BEFORE — naive input order (the starter stub)"),
        (axes[1], opt, "AFTER — nearest-neighbor + 2-opt (your solve_basic)"),
    ]:
        base_ax(ax, name)
        for a in d["areas"]:
            draw_area(ax, a, label=True, lw=0.8)
        for fr, to in route_legs(abi, order):
            arrow(ax, fr, to, C_DEAD, lw=1.6, alpha=0.9)
        c = total_cost(abi, order)
        ax.text(0.02, 0.98, f"cost = {c:.1f}", transform=ax.transAxes, va="top",
                fontsize=11, fontweight="bold",
                bbox=dict(boxstyle="round", fc="white", ec=C_DEAD))
    saved = total_cost(abi, naive) - total_cost(abi, opt)
    fig.suptitle(f"3 — solve_basic on mission_14 (14 areas)   —   saved {saved:.1f} "
                 f"of dead-flight distance", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(OUT / "03_solve_basic_mission14.png", dpi=140)
    plt.close(fig)


def fig04_flips():
    d = load("direction_choices.json")
    abi = {a["id"]: a for a in d["areas"]}
    ids = [a["id"] for a in d["areas"]]
    fig, axes = plt.subplots(2, 1, figsize=(11, 5.5))

    # left: no flips allowed
    axes[0].set_title("Fixed direction (entry/exit as given)", fontsize=11,
                      fontweight="bold")
    axes[0].set_aspect("auto"); axes[0].grid(True, ls=":", alpha=0.3)
    axes[0].set_ylim(-1.4, 1.6)
    for a in d["areas"]:
        draw_area(axes[0], a)
    for fr, to in route_legs(abi, ids):
        arrow(axes[0], fr, to, C_DEAD, lw=2)
    axes[0].text(0.01, 0.94, f"cost = {total_cost(abi, ids):.2f}",
                 transform=axes[0].transAxes, va="top", fontweight="bold",
                 bbox=dict(boxstyle="round", fc="white", ec=C_DEAD))

    # right: allow flipping one area (try all flip combos for this tiny fixture)
    from itertools import product
    best_flips, best_c = None, None
    for combo in product([False, True], repeat=len(ids)):
        flips = dict(zip(ids, combo))
        c = total_cost(abi, ids, flips=flips)
        if best_c is None or c < best_c:
            best_flips, best_c = flips, c
    axes[1].set_title("Flips allowed — reverse an area to shorten the hop",
                      fontsize=11, fontweight="bold")
    axes[1].set_aspect("auto"); axes[1].grid(True, ls=":", alpha=0.3)
    axes[1].set_ylim(-1.4, 1.6)
    for a in d["areas"]:
        draw_area(axes[1], a)
    for fr, to in route_legs(abi, ids, flips=best_flips):
        arrow(axes[1], fr, to, C_DEAD, lw=2)
    flipped = [k for k, v in best_flips.items() if v]
    axes[1].text(0.01, 0.94,
                 f"cost = {best_c:.2f}   flipped: {flipped or 'none'}",
                 transform=axes[1].transAxes, va="top", fontweight="bold",
                 bbox=dict(boxstyle="round", fc="white", ec=C_EXIT))
    fig.suptitle("4 — solve_with_flips: each area may be flown in EITHER direction "
                 "(swap entry<->exit)", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(OUT / "04_solve_with_flips.png", dpi=140)
    plt.close(fig)


def fig05_closed_loop():
    d = load("mission_14_home.json")
    abi = {a["id"]: a for a in d["areas"]}
    ids = [a["id"] for a in d["areas"]]
    home = d["home"]
    nn = nearest_neighbor(abi, ids, home=home)
    opt, c = two_opt(abi, nn, home=home)

    fig, ax = plt.subplots(figsize=(9, 8))
    base_ax(ax, "5 — solve_closed_loop: start AND end at home")
    for a in d["areas"]:
        draw_area(ax, a, lw=0.8)
    legs = list(route_legs(abi, opt, home=home))
    for fr, to in legs:
        arrow(ax, fr, to, C_DEAD, lw=1.6, alpha=0.9)
    ax.scatter(*home, color=C_HOME, s=260, marker="*", zorder=6, ec="black")
    ax.annotate("HOME (takeoff + landing)", home, xytext=(home[0]+1, home[1]-2),
                fontsize=10, color=C_HOME, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=C_HOME))
    ax.text(0.02, 0.98, f"closed-loop cost = {c:.1f}\n(includes home->first and last->home)",
            transform=ax.transAxes, va="top", fontweight="bold",
            bbox=dict(boxstyle="round", fc="#fff4e0", ec=C_HOME))
    fig.text(0.5, 0.02, "Same routing idea as solve_basic, but the drone must "
                        "return to base — pass closed_loop=True to route_cost.",
             ha="center", fontsize=9, style="italic")
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    fig.savefig(OUT / "05_solve_closed_loop.png", dpi=140)
    plt.close(fig)


def fig06_large():
    d = load("large_areas.json")
    abi = {a["id"]: a for a in d["areas"]}
    ids = [a["id"] for a in d["areas"]]
    # This fixture is already laid out along a diagonal, so the INPUT order is
    # nearly optimal. To show what the heuristic is FOR, compare against an
    # arbitrary (scrambled) order — evens-then-odds — which is what you might
    # otherwise get. The scramble is deterministic (no RNG needed).
    scrambled = ids[::2] + ids[1::2]
    bad_c = total_cost(abi, scrambled)
    nn = nearest_neighbor(abi, ids)
    opt, c = two_opt(abi, nn)

    fig, axes = plt.subplots(2, 1, figsize=(13, 8))
    for ax, order, name in [
        (axes[0], scrambled, f"an arbitrary visit order  (cost {bad_c:.1f})"),
        (axes[1], opt, f"NN + 2-opt heuristic  (cost {c:.1f})"),
    ]:
        ax.set_title(name, fontsize=11, fontweight="bold")
        ax.set_aspect("auto"); ax.grid(True, ls=":", alpha=0.3)
        for a in d["areas"]:
            draw_area(ax, a, show_poly=False, label=False)
        for fr, to in route_legs(abi, order):
            arrow(ax, fr, to, C_DEAD, lw=1.2, alpha=0.85)
    fig.suptitle(f"6 — solve_large: {len(ids)} areas. Brute force is impossible "
                 f"({len(ids)}! orders) → a heuristic finds a near-optimal order fast.",
                 fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(OUT / "06_solve_large.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    fig01_what_is_an_area()
    fig02_what_is_the_cost()
    fig03_basic_before_after()
    fig04_flips()
    fig05_closed_loop()
    fig06_large()
    print("wrote PNGs to", OUT)
    for p in sorted(OUT.glob("*.png")):
        print("  ", p.name)
