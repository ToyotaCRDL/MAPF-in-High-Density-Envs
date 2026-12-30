"""Shortest makespan on the 14x7 grid with OR-tools CP-SAT (needs: pip install ortools).

Time-expanded flow, targets as separate commodities, obstructing agents interchangeable, same
rule against following conflicts. The horizon grows from the longest distance until feasible.
python docker/optimal.py <out dir> <seconds per start> <total minutes>
"""
import csv
import os
import pathlib
import sys
import time

from ortools.sat.python import cp_model

import problems
from validate import is_valid, validate


def solve(env, starts, horizon, seconds):
    """Plan with this number of moves: ('yes', plan), ('no', None) or ('?', None)."""
    size_x, size_y, static, _, goals = env
    cells = {(x, y) for x in range(size_x) for y in range(size_y)} - set(static)
    near = {c: [n for n in ((c[0] + 1, c[1]), (c[0] - 1, c[1]), (c[0], c[1] + 1), (c[0], c[1] - 1)) if n in cells]
            for c in cells}
    model = cp_model.CpModel()
    occ = {(c, t): [] for c in cells for t in range(horizon + 1)}
    entering = {(c, t): [] for c in cells for t in range(horizon + 1)}
    arcs = []
    groups = [([s], g) for s, g in zip(starts, goals)] + [(starts[len(goals):], None)]
    for first, goal in groups:
        def allowed(c, t, first=first, goal=goal):
            if goal is None:
                return True
            return (abs(c[0] - first[0][0]) + abs(c[1] - first[0][1]) <= t
                    and abs(c[0] - goal[0]) + abs(c[1] - goal[1]) <= horizon - t)
        at = {(c, t): model.new_bool_var("") for c in cells for t in range(horizon + 1) if allowed(c, t)}
        go = {}
        for c, t in at:
            occ[c, t].append(at[c, t])
            if t == 0:
                model.add(at[c, t] == int(c in first))
        for c, t in at:
            if t < horizon:
                for n in [c, *near[c]]:
                    if (n, t + 1) in at:
                        go[c, n, t] = model.new_bool_var("")
                        if n != c:
                            entering[n, t + 1].append(go[c, n, t])
        for c, t in at:
            if t < horizon:
                model.add(sum(go[c, n, t] for n in [c, *near[c]] if (c, n, t) in go) == at[c, t])
            if t > 0:
                model.add(sum(go[n, c, t - 1] for n in [c, *near[c]] if (n, c, t - 1) in go) == at[c, t])
        arcs.append(go)
    for c in cells:
        for t in range(1, horizon + 1):
            model.add_at_most_one(occ[c, t])
            model.add_at_most_one(entering[c, t] + occ[c, t - 1])
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = max(seconds, 0.1)
    solver.parameters.num_workers = 2
    status = solver.solve(model)
    if status == cp_model.INFEASIBLE:
        return "no", None
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return "?", None
    plan = [list(starts)]
    for t in range(horizon):
        row = []
        for i, c in enumerate(plan[-1]):
            go = arcs[min(i, len(goals))]
            row.append(next(n for n in [c, *near[c]] if (c, n, t) in go and solver.value(go[c, n, t])))
        plan.append(row)
    return "yes", plan


def main():
    out, seconds, minutes = pathlib.Path(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3])
    env = problems.released(1)
    with open(out / "sweep.csv", encoding="ascii") as handle:
        phans = {(int(r["density"]), int(r["trial"])): r for r in csv.DictReader(handle) if r["exp"] == "1"}
    begin = time.time()
    with open(out / "optimal.csv", "w", newline="", encoding="ascii") as handle:
        writer = csv.writer(handle)
        writer.writerow("density trial seed phans_moves lower_bound optimal_moves valid time_s load1".split())
        for k in range(10):
            for density in (60, 80, 90):
                if time.time() - begin > 60 * minutes:
                    return
                seed = 100000 + 1000 * density + k
                starts = problems.sample(env, seed, problems.n_obstructing(env, density))
                horizon = max(abs(s[0] - g[0]) + abs(s[1] - g[1]) for s, g in zip(starts, env[4]))
                t0, state, plan = time.time(), "no", None
                while state == "no":
                    state, plan = solve(env, starts, horizon, seconds - time.time() + t0)
                    horizon += state == "no"
                valid = ""
                if plan:
                    res = validate(plan, *env[:3], env[4])
                    valid = int(is_valid(res) and not res["not_at_goal"])
                writer.writerow([density, k, seed, int(phans[density, k]["makespan_printed"]) - 1, horizon,
                                 horizon if plan else "", valid, round(time.time() - t0, 1), round(os.getloadavg()[0], 1)])
                handle.flush()


if __name__ == "__main__":
    main()
