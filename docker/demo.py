"""Demo: the four released problems, solved by PHANS as released and checked by validate.py."""
import contextlib
import importlib
import io
import os
import pathlib
import re
import tempfile
import time

import matplotlib.pyplot as plt

import problems
from validate import is_valid, validate

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = pathlib.Path(os.environ.get("OUT_DIR") or tempfile.mkdtemp())


def expected(size_x, size_y, n_static):
    """Makespan in the name of the released GIF."""
    name = next((ROOT / "animations").glob(f"{size_x}x{size_y}_{n_static}obs_*.gif")).name
    return int(re.search(r"_(\d+)steps", name).group(1))


def run(exp):
    """Run main() of run_env<exp>.py, keep its plan, and skip the slow MP4."""
    mod = importlib.import_module(f"run_env{exp}")
    kept = {}

    class Recorder(mod.PHANS):
        def run_loop(self, *args, **kwargs):
            t0 = time.perf_counter()
            kept["plan"] = super().run_loop(*args, **kwargs)
            kept["time"] = time.perf_counter() - t0
            return kept["plan"]

        def plot_animation(self, animation_name, routes, **kwargs):
            if exp == 1:
                super().plot_animation(str(OUT / "env1.gif"), routes, **kwargs)

    mod.PHANS, original = Recorder, mod.PHANS
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            mod.main()
    finally:
        mod.PHANS = original
    return kept["plan"], kept["time"]


def main():
    passed = True
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    print("env agents targets  makespan  GIF name  time[s]  vertex  following  at goal  check")
    for exp, axis in zip(range(1, 5), axes.flat):
        size_x, size_y, static, starts, goals = problems.released(exp)
        plan, seconds = run(exp)
        res = validate(plan, size_x, size_y, static, goals)
        gif = expected(size_x, size_y, len(static))
        good = is_valid(res) and not res["not_at_goal"] and len(plan) == gif
        passed &= good
        print(f"{exp:3d} {len(starts):6d} {len(goals):7d} {len(plan):9d} {gif:9d} {seconds:8.2f} {res['vertex']:7d} "
              f"{res['following']:10d} {len(goals) - res['not_at_goal']:5d}/{len(goals):<2d}  {'PASS' if good else 'FAIL'}")
        axis.scatter(*zip(*starts), marker="s", s=14, color="0.85")
        if static:
            axis.scatter(*zip(*static), marker="s", s=14, color="black")
        for i, goal in enumerate(goals):
            axis.plot(*zip(*[row[i] for row in plan]), lw=1.5)
            axis.plot(*goal, "k*", ms=7)
        axis.set_title(f"run_env{exp}.py: {len(starts)} agents, makespan {len(plan)}", fontsize=9)
        axis.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(OUT / "paths.png", dpi=110)
    print(f"[demo] files in {OUT}: paths.png (target paths), env1.gif")
    print(f"[demo] RESULT: {'PASS' if passed else 'FAIL'}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
