"""Plan validator for MAPF-HD (paper Section III), independent of the solver's code."""
import numpy as np


def validate(plan, size_x, size_y, static_obstacles, goals):
    """Count the violations of a plan (list over time of the list of agent cells)."""
    res = dict(agents=0, bounds=0, jump=0, static=0, vertex=0, following=0, swap=0,
               follow_behind_target=0, not_at_goal=0, moves=0)
    res["agents"] = sum(len(row) != len(plan[0]) for row in plan)
    if res["agents"]:
        return res
    p = np.array(plan, dtype=int)  # T x N x 2
    x, y = p[..., 0], p[..., 1]
    res["bounds"] = int(((x < 0) | (x >= size_x) | (y < 0) | (y >= size_y)).sum())
    cell = x * 1000 + y
    res["static"] = int(np.isin(cell, [a * 1000 + b for a, b in static_obstacles]).sum())
    res["vertex"] = sum(len(row) - len(set(row.tolist())) for row in cell)
    step = np.abs(np.diff(p, axis=0)).sum(axis=2)
    res["jump"] = int((step > 1).sum())
    res["moves"] = int((step > 0).sum())
    for t in range(len(cell) - 1):
        before = {c: i for i, c in enumerate(cell[t].tolist())}
        for i in np.nonzero(step[t])[0].tolist():
            j = before.get(int(cell[t + 1, i]))
            if j is not None and j != i:
                res["following"] += 1
                res["swap"] += int(cell[t + 1, j] == cell[t, i])
                res["follow_behind_target"] += int(j < len(goals))
    res["not_at_goal"] = sum(tuple(plan[-1][i]) != tuple(g) for i, g in enumerate(goals))
    return res


HARD = ("agents", "bounds", "jump", "static", "vertex", "following")


def is_valid(res):
    """True without any conflict (reaching the goals is judged apart)."""
    return not any(res[k] for k in HARD)
