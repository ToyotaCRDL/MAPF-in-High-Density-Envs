"""Density sweep of the paper's experiments 1-4 with PHANS as released.

python docker/sweep.py <out dir> [trials] [trials at 65-80 % of exp. 3 and 4, the slow ones]
    appends to <out dir>/sweep.csv and skips the trials that are already there
python docker/sweep.py <out dir> retry
    runs the timeouts again with 540 s, and three other trials, counting the capped A* searches
"""
import contextlib
import csv
import multiprocessing as mp
import os
import pathlib
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import problems
import solver.phans_null_agent_swapping as phans_module
from solver.phans_null_agent_swapping import PHANS
from validate import is_valid, validate

LIMIT = 180.0
RETRY_LIMIT = 540.0
DENS = {1: range(0, 91, 10), 2: range(20, 91, 10), 3: range(0, 96, 5), 4: range(15, 96, 5)}
FIELDS = ["exp", "density", "trial", "seed", "n_other", "success", "failure", "makespan_printed", "time_s",
          "pp_attempts", "sum_moves", "valid", "vertex", "following", "swap", "follow_behind_target", "jump",
          "static", "bounds", "agents", "not_at_goal", "still_steps_at_end", "load1"]


class EndlessPlanning(Exception):
    """The prioritised planning came back to an order that already failed."""


class CountedAStar(phans_module.AStarFollowingConflict):
    """Counts the searches, those that find nothing, and those that stop at 10000 expansions."""

    searches = failed = capped = 0

    def compute_solution(self):
        out = super().compute_solution()
        CountedAStar.searches += 1
        CountedAStar.failed += not out
        CountedAStar.capped += self.a_star_max_iter > 0 and self.iter >= self.a_star_max_iter
        return out


class Watched(PHANS):
    """PHANS with a counter around the prioritised planning; the logic is not changed."""

    attempts = None

    def _search_target_paths(self, ags, a_star_max_iter=-1):
        order = tuple(a["name"] for a in ags)
        if order in self.__dict__.setdefault("orders", set()):
            raise EndlessPlanning
        self.orders.add(order)
        self.attempts.value += 1
        out = super()._search_target_paths(ags, a_star_max_iter)
        if out[0]:
            self.attempts.value += 1000  # the planning is over
        return out


def solve(env, starts, attempts, queue, count):
    """Child process: one trial."""
    problem = Watched(env[0], env[1], static_obstacles=env[2])
    problem.attempts = attempts
    if count:
        phans_module.AStarFollowingConflict = CountedAStar
    plan, failure = None, ""
    with open(os.devnull, "w", encoding="ascii") as null, contextlib.redirect_stdout(null):
        t0 = time.perf_counter()
        try:
            plan = problem.run_loop(starts, env[4])
        except EndlessPlanning:
            failure = "pp_endless"
        except Exception as err:  # any crash of the solver is a result
            failure = "crash_" + type(err).__name__
        dt = time.perf_counter() - t0
    queue.put((plan, failure, dt, (CountedAStar.searches, CountedAStar.failed, CountedAStar.capped)))


def trial(job, limit=LIMIT, count=False):
    """Run one trial in its own process, with the time limit, and validate the plan."""
    exp, density, k, out = job
    env = ENVS[exp]
    seed = 100000 * exp + 1000 * density + k
    n_other = problems.n_obstructing(env, density)
    starts = problems.sample(env, seed, n_other)
    attempts, queue = mp.Value("i", 0), mp.Queue()
    child = mp.Process(target=solve, args=(env, starts, attempts, queue, count))
    child.start()
    try:
        plan, failure, dt, searches = queue.get(timeout=limit + 1)
    except Exception:
        plan, failure, dt, searches = None, "", limit + 1, ("", "", "")
    child.kill()
    child.join()
    row = dict(exp=exp, density=density, trial=k, seed=seed, n_other=n_other, time_s=round(dt, 4),
               pp_attempts=attempts.value % 1000, load1=round(os.getloadavg()[0], 1), success=0)
    if count:
        row.update(zip(("astar_searches", "astar_failed", "astar_capped"), searches))
    if plan is None:
        row["failure"] = failure or ("timeout_moving" if attempts.value >= 1000 else "timeout_target_planning")
        return row
    res = validate(plan, env[0], env[1], env[2], env[4])
    row.update({key: val for key, val in res.items() if key != "moves"}, sum_moves=res["moves"],
               makespan_printed=len(plan), valid=int(is_valid(res)))
    still = 0
    while still + 1 < len(plan) and plan[-1 - still] == plan[-2 - still]:
        still += 1
    row["still_steps_at_end"] = still
    if res["not_at_goal"]:
        row["failure"] = "deadlock_still" if still >= 20 else "max_loop_moving"
    elif dt > limit:
        row["failure"] = "timeout_moving"
    else:
        row["success"] = 1
    if k == 0 and density in (50, 90, 95) or row.get("failure") or (not row["valid"] and k < 3):
        np.savez_compressed(out / "plans" / f"exp{exp}_d{density}_t{k}.npz", plan=np.array(plan, dtype=np.int8),
                            static=np.array(env[2]).reshape(-1, 2), goals=np.array(env[4]), size=np.array(env[:2]))
    return row


def _run(jobs, out, writer, handle):
    with ThreadPoolExecutor(2) as pool:
        for row in pool.map(trial, [(*j, out) for j in jobs]):
            writer.writerow(row)
            handle.flush()


ENVS = {}


def main():
    out = pathlib.Path(sys.argv[1])
    (out / "plans").mkdir(parents=True, exist_ok=True)
    for exp in DENS:
        ENVS[exp] = problems.released(exp)
    rows = []
    if (out / "sweep.csv").exists():
        with open(out / "sweep.csv", encoding="ascii") as handle:
            rows = list(csv.DictReader(handle))
    if sys.argv[2:] == ["retry"]:
        jobs = [(3, 50, 0), (3, 80, 0), (3, 95, 0)]
        jobs += [(int(r["exp"]), int(r["density"]), int(r["trial"])) for r in rows if r["failure"].startswith("timeout")]
        with open(out / "retry.csv", "w", newline="", encoding="ascii") as handle, ThreadPoolExecutor(2) as pool:
            writer = csv.DictWriter(handle, [*FIELDS, "astar_searches", "astar_failed", "astar_capped"])
            writer.writeheader()
            for row in pool.map(lambda j: trial((*j, out), RETRY_LIMIT, True), jobs):
                writer.writerow(row)
                handle.flush()
        return
    trials = int(sys.argv[2]) if len(sys.argv) > 2 else 50
    slow = int(sys.argv[3]) if len(sys.argv) > 3 else trials
    done = {(int(r["exp"]), int(r["density"]), int(r["trial"])) for r in rows}
    with open(out / "sweep.csv", "a", newline="", encoding="ascii") as handle:
        writer = csv.DictWriter(handle, FIELDS)
        if not rows:
            writer.writeheader()
        for k in range(trials):
            jobs = [(e, d, k) for e in DENS for d in DENS[e] if k < slow or e < 3 or not 65 <= d <= 80]
            _run([j for j in jobs if j not in done], out, writer, handle)
            print(f"trial {k} of every density done, {time.ctime()}, load {os.getloadavg()[0]:.1f}")


if __name__ == "__main__":
    main()
