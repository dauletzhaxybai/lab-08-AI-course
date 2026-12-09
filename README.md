# shoplearn — a Q-learning shop manager that remembers

Lab 08, CSS-4007 Artificial Intelligence, Narxoz University.

`shoplearn` learns how many units a one-product shop should order each morning (the Lab 07
inventory problem, γ = 0.95) with tabular Q-learning. It saves what it has learned to a
checkpoint file and can **continue in a later session exactly where it stopped**: training
1000 days and then 2000 more gives the same table, bit for bit, as training 3000 days at once,
and the first 1000 days are not replayed.

## Install

Python **3.12** and git are needed. From a terminal:

```bash
git clone https://github.com/dauletzhaxybai/lab-08-AI-course.git
cd lab-08-AI-course
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt    # numpy and pytest, pinned to exact versions
```

Nothing else is installed: `python -m shoplearn` runs from the repository root.

## Train, resume, evaluate

```bash
# 1. train 1000 days and save a checkpoint
python -m shoplearn train --fee 200 --days 1000 --seed 0 --out shop.json

# 2. later, in a new session: 2000 more days from where it stopped
python -m shoplearn train --fee 200 --days 2000 --seed 0 --resume shop.json --out shop.json

# 3. how good is the learned policy?
python -m shoplearn evaluate shop.json
```

`evaluate` prints one JSON object. For the commands above it printed (one line, wrapped here):

```json
{"days_trained": 3000, "fee": 200, "seed": 0, "score": 5432.083278649932,
 "optimum": 6065.478214693592, "regret": 633.39493604366,
 "policy": [5, 6, 0, 0, 3, 0, 0, 0, 0, 0, 0],
 "q_sha256": "4f2ac755e264f344c307850fb76e1e3117f0dba68d107bd7dea6d772be812180",
 "policy_description": "irregular"}
```

`train --fee 200 --days 3000 --seed 0 --out once.json` followed by `evaluate once.json` prints
the same `q_sha256`. `policy[s]` is the order when `s` units are on the shelf; `score` is the
exact expected discounted return of that policy, `optimum` the score of value iteration, and
`regret = optimum - score`. After 100 100 days (`--days 100000`, then a resume of 100) the
regret fell to 58.9 tenge and the policy became "order up to 5 when stock <= 1".

### Compare the three routes of Lab 07

```bash
python -m shoplearn compare --fee 200 --days 3000 --n-seeds 3
```

runs the order-up-to sweep, value iteration and Q-learning (3000 days, seeds 0, 1, 2) and prints
one JSON object with one entry per route (`regret_mean`, `score_sd`, …).

## Command reference

```
python -m shoplearn train --fee F --days N --seed S --out FILE [--resume FILE]
                          [--alpha A] [--half-life H] [--epsilon E]
python -m shoplearn evaluate FILE
python -m shoplearn compare --fee F --days N --n-seeds K
```

| argument | meaning | allowed | default |
|---|---|---|---|
| `--fee` | delivery fee, paid on any day with an order | integer ≥ 0 | required |
| `--days` | days to train in this run | integer ≥ 1 | required |
| `--seed` | seed of the run | integer ≥ 0 | required |
| `--out` | checkpoint to write (may be the `--resume` file) | path | required |
| `--resume` | checkpoint to continue from | path | — |
| `--alpha` | step size of a pair's first update | (0, 1] | 0.5 |
| `--half-life` | visits after which the step size halves | > 0, `inf` | 50 |
| `--epsilon` | probability of a random order | [0, 1] | 0.2 |
| `--n-seeds` | seeds 0 … K−1 for `compare` | integer ≥ 2 | required |

With `--resume`, `--fee` and `--seed` must match the checkpoint; `--alpha`, `--half-life` and
`--epsilon` may be left out (the saved values apply) and must match if given.

**Errors.** A wrong or missing argument exits with code 2; a missing, truncated or damaged
checkpoint, a checkpoint of an unknown format version, a resume with mismatched settings, or an
`--out` that cannot be written exits with code 1. Each prints one line on standard error, e.g.
`shoplearn: error: --fee 100 does not match the checkpoint (200)`, with no traceback, and
`--out` is left untouched.

## Tests

```bash
python -m pytest
```

84 tests: the learner functions against the supplied checks, training in sessions against
`run_q_learning` and against one long run, the checkpoint round trip and 20+ kinds of damaged
file, and the command line run in fresh processes. GitHub Actions
([`.github/workflows/tests.yml`](.github/workflows/tests.yml)) runs them on every push, on Linux
and Windows with Python 3.12, followed by the commands of this README.

## Layout

```
shoplearn/
  __main__.py     python -m shoplearn
  cli.py          argument parsing, the three commands, error messages
  training.py     Settings, TrainingState, the resumable Q-learning loop, evaluate
  checkpoint.py   JSON checkpoint: atomic save, load with validation
  learners.py     bellman_backup, epsilon_greedy, q_update (from Lab 07)
  lab08_core.py   the supplied shop and harness, unchanged
tests/            pytest suite
DESIGN.md         design notes and AI-use declaration
```
