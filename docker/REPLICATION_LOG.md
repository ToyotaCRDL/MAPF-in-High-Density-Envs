---
venue: RAM
year: 2026
repo: ToyotaCRDL__MAPF-in-High-Density-Envs
url: https://github.com/ToyotaCRDL/MAPF-in-High-Density-Envs
commit: a82ed81
paper: "MAPF-HD: Multi-Agent Path Finding in High-Density Environments"
languages: Python
ros: none
upstream_docker: none
replication_files: Dockerfile, .dockerignore, docker/ (demo.py, validate.py, problems.py, sweep.py, optimal.py, deadlock.py)
base_image: python:3.11-slim-trixie
gpu_required: "no"
data: none (random start positions)
demo: "the four released problems solved by PHANS, every plan checked by an independent validator, makespans compared with the released GIFs"
run_command: docker build -t phans . && docker run --rm --init --network none phans
result: success
result_detail: "makespans 27/51/114/143 as in the GIF names; 1544 random trials: 1541 plans complete within 180 s, all valid, 3 timeouts on our slower CPU (solved in 185-210 s); mean makespan within 10 % of the paper's curves at 50 of 55 densities; the PHANS curve in Fig. 8c of the arXiv version looks like the one of Fig. 6c moved by 20 points; deadlocks in 0.4-0.6 % of 2000 more starts at 90 % (second computer); ILP, PIBT and EECBS are not released"
fixes: none needed in the code
image_size: 765 MB
build_minutes: 1
work_minutes: 76
date: "2026-12-30"
---

## Summary
PHANS moves a few target agents through a grid that is up to 95 % full, by moving the empty cells. The released solver works as described: it reproduces the four released examples exactly, and all its complete plans obey the paper's rules. Success rates and makespans of the density sweep agree with the paper, except experiment 2, where our makespans are longer than in the paper's figure at 50-90 %. The baselines are not released, so the comparison with ILP, PIBT and EECBS was not tested.

## Repository
Solver (`solver/`), four scripts with one density and one seed each, four GIFs. Not released: the density sweep, the starts of the 50 trials, and the baselines. `LICENCE.md` allows non-commercial research use and grants no right to distribute, so **the image is not published**; build it locally.

## Steps
1. Image with the versions of `environment.yml` (Python 3.11, numpy 2.3, matplotlib 3.9, ffmpeg 7.1). No fix needed. `run_env1.py` as released also wrote its MP4 (35 s).
2. `validate.py` checks every step from the paper's Section III: moves of one cell, grid, obstacles, one agent per cell, no following conflict (includes swaps and rotations), constant number of agents, targets at their goals.
3. Sweep with the sampling of the scripts (seed 168 gives back the released starts) and our own seeds, one process per trial, 180 s limit, two at a time. The criterion was written before the first run.
4. Amendment after 3 rounds, for run time only: experiments 3 and 4 have 20 trials per density, and 8 at 65-80 % (the paper has 50). Experiments 1 and 2 have 50.
5. Shortest makespan of small cases with OR-tools CP-SAT (`optimal.py`, 60 s per start).

## Result
| Criterion | Result | |
|---|---|---|
| C1 makespans of the GIF names | 27, 51, 114, 143 | pass |
| C2 complete plans valid | 1541 of 1541, no conflict of any kind | pass |
| C3 success rate | experiments 1, 2: 100 %; 3 and 4: one timeout each at 70 % (exp. 3), 75 and 80 % (exp. 4); exp. 4 at 95 %: 20/20 | pass |
| C4 mean makespan within 10 % of the figures | 50 of 55 densities (experiments 1-4: 9/10, 4/8, 20/20, 17/17) | pass |
| C5 time curve of experiment 3 | maximum at 75 %; 6.1 s at 95 % (limit 6.2 s) | pass, narrowly |

Mean makespan, ours / paper (read from the figures, error about 0.3 step in experiments 1-2, 1 step in 3-4):

| Density | 20 % | 50 % | 70 % | 80 % | 90 % | 95 % |
|---|---|---|---|---|---|---|
| Exp. 1 | 14.8 / 13.7 | 14.7 / 14.4 | 16.3 / 16.9 | 18.5 / 18.7 | 28.0 / 27.7 | - |
| Exp. 2 | 13.3 / 13.2 | 13.9 / 12.4 | 16.6 / 14.3 | 18.4 / 14.3 | **33.0 / 16.9** | - |
| Exp. 3 | 43.0 / 43.6 | 46.9 / 45.0 | 45.4 / 50.4 | 50.3 / 52.9 | 71.5 / 71.7 | 121.3 / 124.6 |
| Exp. 4 | 43.8 / 43.6 | 45.1 / 45.6 | 50.9 / 49.7 | 53.1 / 54.6 | 77.1 / 72.0 | 120.6 / 124.6 |

- **Fig. 8c (experiment 2) may show the data of experiment 1** (a question for the authors). Its PHANS curve and band at 20-90 % coincide, within a pixel or two at the points compared, with those of Fig. 6c (experiment 1) at 0-70 %, moved by 20 points. Our makespan with obstacles at 90 % is about 30 (33.0 here, 29.7 with 994 starts on a second computer), not 17; the released example has 51. It would also explain why the optimal ILP lies above PHANS at 80 % in that figure. Seen in the arXiv version; the journal version was not checked.
- **Failures:** no deadlock, no endless planning loop and no crash in these 1544 trials (deadlocks do occur, see the test of this branch). The three timeouts were solved with a longer limit, in 185, 191 and 209 s. The paper's single deadlock (1 of 50, experiment 4, 95 %) is compatible with our 0 of 20.
- **Time:** mean 0.11 s at 90 % in experiment 1 (paper 0.04 s) and 6.1 s at 95 % in experiment 3 (paper 2.07 s), on an i7-7700T with load about 3. At the peak we are slower than the CPU explains: 55 s against about 8.5 s at 75 %, with only 8 trials and a wide spread. In the three trials that timed out, 11 to 38 A* searches each ran into the limit of 10000 expansions.
- **Distance from the optimum** (experiment 1): the optimum is 8 % shorter at 60 % density (9 of 9 starts solved), 21 % at 80 % (5 of 9) and 20 % at 90 % (2 of 8); unsolved starts are left out. The text says 5-10 % in dense scenes; in Fig. 6c the difference is about 20 % at 80 %, but there the ILP mean covers only the trials it solved (86 %).

## How to reproduce
```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/ToyotaCRDL__MAPF-in-High-Density-Envs.git
cd ToyotaCRDL__MAPF-in-High-Density-Envs
docker build -t phans .
docker run --rm --init --network none phans                                         # about 50 s
mkdir -m 777 out; docker run --rm --init -v "$PWD/out:/out" phans python docker/sweep.py /out 20 8   # about 50 min
```

## Limitations / notes
- The printed makespan counts the initial state: the number of moves is one less. The tables use the printed value; with moves, 51 of 55 densities are within 10 %.
- `run_loop` stops at 300 steps without any flag, and the prioritised planning repeats without a limit: check the goals and use a time limit.
- The text gives 90 obstacle cells for experiment 2; the script and Fig. 7 have 12 (the grid has 98 cells). 90 is the number of experiment 4.
- Fewer trials than the paper in experiments 3 and 4; the timings come from a shared machine.

## Reviewer note (2026-12-30)

220 new random problems (own seeds, own validator, the four environments): all reached their goals, no violation. Mean printed makespan: experiment 1 at 90 % 29.2 (n = 50), experiment 2 at 80 and 90 % 18.3 and 29.0 (n = 50, standard error 0.7 and 1.4; figure 14.3 and 16.9), experiment 3 at 95 % 133.8 and experiment 4 at 95 % 125.2 (n = 5). Fig. 8c looked at: its ILP curve, an optimum, lies above PHANS at 80 %, so the figure cannot be right as printed. Only the authors' own method is replicated, not the comparison with the other planners.

## Test of this branch

Repeated on 30 December 2026 on a second computer (16 threads, shared with other jobs), container limited to 2 CPU cores and 24 GB, no GPU.
Same upstream commit (a82ed81), which is still the current `main`. New in the branch: `.dockerignore` and `docker/deadlock.py`.

### Demo and validator
- Makespans 27, 51, 114, 143; `RESULT: PASS` (27 s in total, 4.2 s for the slowest problem).
- `validate.py` was tested with 38 corrupted plans made from the four released examples: two agents in one cell, a cell outside the grid,
  an agent on an obstacle, a swap, an exchange of far agents, a rotation of a 2x2 block, an agent that follows into the cell just left,
  a missing time step, a missing agent, and a plan cut before the goal. All were rejected, and the four original plans accepted.

### Second sweep
New starts (own sampling code and seeds) and a second checker, written from Section III without `validate.py`: 2057 trials, 180 s limit.
No timeout, no crash, no conflict, and both checkers agree on every plan. **Two of the 100 trials of experiment 1 at 90 % did not reach the goals**
(below). Mean printed makespan (number of trials), and the figures of the paper:

| Density | 50 % | 70 % | 80 % | 90 % | 95 % |
|---|---|---|---|---|---|
| Exp. 1 | 14.3 (100) / 14.4 | 16.8 (100) / 16.9 | 18.3 (100) / 18.7 | 27.9 (98) / 27.7 | - |
| Exp. 2 | 14.8 (100) / 12.4 | 16.5 (100) / 14.3 | 19.4 (100) / 14.3 | 30.2 (100) / 16.9 | - |
| Exp. 3 | 48.3 (18) / 45.0 | 48.6 (8) / 50.4 | 52.4 (8) / 52.9 | 72.9 (18) / 71.7 | 118.1 (17) / 124.6 |
| Exp. 4 | 44.0 (17) / 45.6 | 48.6 (8) / 49.7 | 56.2 (8) / 54.6 | 70.9 (17) / 72.0 | 121.8 (17) / 124.6 |

Mean time 0.07 s at 90 % in experiment 1 (paper 0.04 s) and 2.9 s at 95 % in experiment 3 (paper 2.07 s); the longest trial took 45 s. At 75 % in experiment 3 the mean is 17.8 s (8 trials; about 8.5 s in the figure).

### Deadlocks at 90 %
1000 starts of `problems.sample` (seeds 0 to 999) for each small environment: the targets do not reach their goals in 4 (experiment 1) and 6 (experiment 2).
In all ten no agent moves any more at the end, and two similar cases of the second sweep did not go on with `max_loop=3000`. `run_loop` then returns a plan of 301 states without a flag, and the scripts print `makespan: 301`.
`python docker/deadlock.py` repeats the ten starts. In nine of them one target waits directly behind the other, whose next cell is occupied,
and (in the three cases we traced) the empty cells are used for the path of the target behind. The dependency test does not see this case, because `to_idx` limits the path of
target j with the step index of target i. With the whole path of target j (the variant in `deadlock.py`), nine of the ten starts are solved and no new
failure appears in the 2000 starts. **It is not a fix**: at 95 %, with the same 20 starts, the makespan becomes 24 % (experiment 3) and 22 % (experiment 4)
longer, one of the 20 plans of experiment 4 does not reach the goals, and the released examples 3 and 4 need 159 and 197 instead of 114 and 143.

### Fig. 8c against Fig. 6c
- arXiv has two versions (8 September and 26 November 2025); both have the same curves, as pixel images. The journal version was not read.
- We measured the images of version 2 (7 pixels per step). Between 70 and 90 % the PHANS line of Fig. 8c is the line of Fig. 6c between 50 and 70 %, with a median
  difference of 0.0 steps, and from 75 to 90 % the upper edge of its band is the same within 0.1 step. Below, markers and other bands cover part of the line, and the visible parts differ by up to 0.4 step.
  The PIBT and ILP curves do not show this shift.
- That the ILP curve lies above PHANS at 80 % (about 16.5 against 14.3) speaks against the PHANS curve only if both used the same starts, which we do not know.
- We looked for a definition of the density that would explain it. The captions count the static obstacles in experiment 2 (12 cells, 12 %), and the released
  script does this too (76 + 12 = 88 cells). With the density as a share of the free cells, the mean is 31.1 at 90 %. If the obstacles counted as 20 points, it is
  19.9 at 90 % and 16.6 at 80 % (100 trials, standard error 0.5), still above the 16.9 and 14.3 of the figure. None of them gives the curve of Fig. 8c.

### Makespan
The paper defines the makespan T as the number of time steps until all targets are at their goals. The scripts print the number of states, T + 1.
We could not tell from the figures which of the two they show.
