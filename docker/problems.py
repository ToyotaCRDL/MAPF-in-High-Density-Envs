"""The four environments, taken from the released run_env*.py without copying them."""
import importlib
import random


class Captured(Exception):
    """Carries the problem that a released script was about to solve."""


class _Stub:
    def __init__(self, size_x, size_y, static_obstacles=None):
        self.args = (size_x, size_y, list(static_obstacles or []))

    def run_loop(self, starts, tasks):
        raise Captured(*self.args, starts, tasks)


def released(exp):
    """(size_x, size_y, static, starts, goals) of run_env<exp>.py."""
    mod = importlib.import_module(f"run_env{exp}")
    original, mod.PHANS = mod.PHANS, _Stub
    try:
        mod.main()
    except Captured as problem:
        return problem.args
    finally:
        mod.PHANS = original
    raise RuntimeError("the script did not call run_loop")


def sample(env, seed, n_other):
    """Random starts, same calls as in the released scripts."""
    size_x, size_y, static, _, tasks = env
    random.seed(seed)
    cells = [(x, y) for x in range(size_x) for y in range(size_y)]
    targets = random.sample(list(set(cells) - set(static + tasks)), len(tasks))
    return targets + random.sample(list(set(cells) - set(static + targets)), n_other)


def n_obstructing(env, density):
    """Obstructing agents at a density in % (static obstacles included, as in the paper)."""
    return density * env[0] * env[1] // 100 - len(env[2])
