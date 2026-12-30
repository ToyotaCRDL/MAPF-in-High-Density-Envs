"""Ten starts at 90 % density where the released solver stops before the goals.

python docker/deadlock.py
Runs each start with the released solver and with a one-line variant of the dependency test.
The variant shows where these cases come from. It is not a fix: with 12 targets (run_env3.py and
run_env4.py) its plans are longer. It is a copy in a temporary folder; the released files stay as they are.
"""
import contextlib
import importlib.util
import io
import pathlib
import tempfile

import problems
import solver.phans_null_agent_swapping as released
from validate import is_valid, validate

SEEDS = [(1, 248), (1, 685), (1, 728), (1, 751), (2, 378), (2, 410), (2, 526), (2, 547), (2, 550), (2, 927)]
OLD = "to_idx = min(len(self.tgt_ag_path_lst[j_tgt_ag]) - 1, tgt_ag_cur_idx)"
NEW = "to_idx = len(self.tgt_ag_path_lst[j_tgt_ag])"


def variant():
    """The solver module with OLD replaced by NEW."""
    text = pathlib.Path(released.__file__).read_text(encoding="utf-8")
    if text.count(OLD) != 1:
        raise SystemExit("the solver has changed, the variant does not apply")
    with tempfile.TemporaryDirectory() as folder:
        path = pathlib.Path(folder) / "phans_variant.py"
        path.write_text(text.replace(OLD, NEW), encoding="utf-8")
        spec = importlib.util.spec_from_file_location("phans_variant", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return module


def outcome(module, env, starts):
    """Text with the printed makespan, and whether the goals are reached without a conflict."""
    size_x, size_y, static, _, goals = env
    with contextlib.redirect_stdout(io.StringIO()):
        plan = module.PHANS(size_x, size_y, static_obstacles=list(static)).run_loop(starts, goals)
    res = validate(plan, size_x, size_y, static, goals)
    state = "goals reached" if not res["not_at_goal"] else "NOT at the goals"
    return f"{len(plan):4d} {state}{'' if is_valid(res) else ', CONFLICT'}"


def main():
    changed = variant()
    print(f"exp seed   {'released':24s}variant")
    for exp, seed in SEEDS:
        env = problems.released(exp)
        starts = problems.sample(env, seed, problems.n_obstructing(env, 90))
        print(f"{exp:3d} {seed:4d}   {outcome(released, env, starts):24s}{outcome(changed, env, starts)}")


if __name__ == "__main__":
    main()
