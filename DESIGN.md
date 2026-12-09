# Design notes

## 1. What the program remembers, and what it recomputes

| Information | Saved in the checkpoint, or recomputed? | Why |
|---|---|---|
| Table Q (11 × 11) | Saved; `null` where the order does not fit | It is what was learned. Floats are written with `repr`, which reads back to the identical 64-bit value |
| Visit counts per (stock, order) | Saved | The step size of the next update is `alpha / (1 + visits / half_life)`; without them a resumed run would take the wrong step |
| Shop state: stock, day of the 100-day episode, demand generator state | Saved (`InventoryEnv.get_state()`) | The next day's demand and the episode reset at day 100 depend on them |
| Exploration generator state (PCG64) | Saved | Which order ε-greedy picks next depends on it; re-seeding would restart the random stream |
| Fee, seed, alpha, half-life, epsilon | Saved | Define the run; a resume is checked against them |
| Days trained over all sessions | Saved | Reported by `evaluate`; also checked against the visit counts and the shop's day |
| Format name and version | Saved | So a file from another program or a future format is refused with a clear message |
| `q_sha256` of the table | Saved, and recomputed on load | A damaged number in the table is detected instead of silently used |
| Shop parameters, transition model P and R, legality mask | Recomputed | They follow from the fee alone |
| Greedy policy, score, optimum, regret | Recomputed by `evaluate` | Cheap (value iteration takes about 0.01 s) and always consistent with the saved table |

**Why not save only fee, seed and days and replay?** Replaying would give the same table, but
every resume would cost as much as all the training before it: on my machine 100 000 days took
2.5 s, while resuming that checkpoint for 100 more days took 0.33 s (mostly Python start-up),
so the cost of a session would grow with the whole history instead of with the session. It
would also break the moment anything in the replay changed: a different numpy random stream,
an edit to `learners.py`, or different settings in one of the sessions (a replay can only
reproduce runs whose every session used the same code). And it would not be "remembering" — the
point of the lab is that the program continues from its state, not that it relearns.

## 2. Tools and storage

- **Checkpoint format — JSON** (standard library). Alternative: `numpy.savez` (`.npz`).
  JSON is readable in an editor, needs no extra dependency, and is not executable (unlike
  pickle). The generator states from numpy are already plain dicts of integers. Exactness is
  kept because Python writes the shortest repr that round-trips a float; `-inf` is not valid
  JSON, so illegal cells are `null`. The file is about 4 KB. Writes go to a temporary file in
  the same directory and are then renamed (`os.replace`), so a crash or an error never leaves a
  half-written checkpoint, and `--out` may equal `--resume`.
- **Command line library — `argparse`** (standard library). Alternative: `click` or `typer`.
  `argparse` has sub-commands, required options and custom type functions, which is all the
  contract needs; it gives a short `usage` + `error:` message and exit code 2 for bad
  arguments, and it adds no dependency to pin.
- **Test tool — `pytest`**. Alternative: `unittest`. `pytest` has `tmp_path`, `capsys`,
  `monkeypatch` and `parametrize`, which make the 20+ damaged-file cases and the argument cases
  one table each instead of one method each.
- **Dependency pinning — `requirements.txt` with exact `==` versions** (numpy 2.5.5,
  pytest 9.2.0). Alternative: `uv sync` with `uv.lock`. pip comes with every Python, so a
  stranger needs no extra tool; there are only two direct dependencies, so a lock file adds
  little. `pyproject.toml` carries the project metadata and the pytest settings.
- **CI — GitHub Actions**. Alternative: GitLab CI or a pre-commit hook only. The repository
  lives on GitHub, so Actions needs no account elsewhere and shows the result next to each
  commit. The workflow runs on every push and pull request, on Ubuntu and Windows with
  Python 3.12, installs from `requirements.txt` exactly as the README says, runs the tests and
  then the README commands.

## 3. Failure behaviour

| Failure | What the program does | Which test covers it |
|---|---|---|
| Missing or out-of-range argument (`--days 0`, `--alpha 1.1`, `--half-life nan`, `--fee 1.5`, …) | `argparse` prints usage and `error: argument --days: …`; exit 2; nothing written | `test_cli.py::test_bad_arguments_exit_2_without_writing` (17 cases), `test_bad_argument_in_fresh_process_has_no_traceback` |
| Checkpoint file does not exist | `shoplearn: error: checkpoint X does not exist`; exit 1 | `test_checkpoint.py::test_missing_file`, `test_cli.py::test_missing_checkpoint` |
| Truncated or non-JSON file | `… is damaged or truncated (not valid JSON)`; exit 1 | `test_checkpoint.py::test_truncated_file`, `test_not_json`, `test_cli.py::test_truncated_checkpoint_in_fresh_process` |
| Valid JSON but wrong content (missing field, wrong type, wrong table shape, number where an order does not fit, changed number, visits not adding up, inconsistent shop day, bad generator state) | One-line message naming the field; exit 1 | `test_checkpoint.py::test_damaged_content` (19 cases), `test_top_level_not_an_object` |
| Unknown format version | `checkpoint format version 99 is not supported (this program reads version 1)`; exit 1 | `test_checkpoint.py::test_damaged_content`, `test_cli.py::test_unknown_version` |
| Resume with a different fee, seed, alpha, half-life or epsilon | `--fee 100 does not match the checkpoint (200)`; exit 1; neither file changed | `test_cli.py::test_resume_mismatch_is_refused` (5 cases) |
| `--out` cannot be written (e.g. the directory does not exist) | `cannot write X: No such file or directory`; exit 1 | `test_cli.py::test_unwritable_out` |
| Write interrupted after the temporary file | Temporary file removed, old checkpoint kept | `test_checkpoint.py::test_failed_save_leaves_old_file` |
| Ctrl-C during training | `interrupted; nothing was saved`; exit 130 | not tested automatically |

**Not handled: two programs writing the same `--out` at the same time.** Each write is atomic,
so the file is never mixed, but the later rename silently wins and one session's days are lost.
Handling it would take a lock file (created with `O_EXCL` next to the checkpoint, holding the
process id), or storing a counter of `days_trained` that a writer must see unchanged before it
replaces the file (an optimistic check). A second gap: a checkpoint written by a different
numpy version whose generator stream changed would load but continue differently; saving the
numpy version and warning on a mismatch would cover it.

## 4. AI-use declaration

I used **Claude Code** (Anthropic, model Claude Opus 5.5), an AI coding agent, for this lab.

- **What for:** reading the assignment and `lab08_core.py`, designing the checkpoint, writing the
  code, the tests, the CI workflow, `README.md` and this file, running the program and the
  tests, and creating the repository and commits.
- **Which parts it produced:** a first version of all files in `shoplearn/` except
  `lab08_core.py` (supplied, unchanged), all files in `tests/`, `.github/workflows/tests.yml`,
  `pyproject.toml`, `requirements.txt`, `.gitignore` / `.gitattributes` additions, `README.md`
  and `DESIGN.md`. The three functions in `learners.py` were written by the agent with the
  Lab 07 signatures and checked with `check_bellman_backup` and `check_q_learning`.
- **What was checked:** the agent ran the test suite and the README commands; every number quoted
  here and in the README is one the program printed. I have reviewed the code and can explain each
  line, in particular why the training loop must save the visit counts and both random generator
  states to resume bit for bit.
