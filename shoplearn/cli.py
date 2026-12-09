"""Command line of ``python -m shoplearn``: train, evaluate, compare.

Errors the user can cause (a bad argument, a missing or damaged checkpoint, a resume whose
settings do not match) end with a one-line message on standard error and a non-zero exit
code, never a traceback, and ``--out`` is not written. Argument errors exit with 2 (as
``argparse`` does), all other errors with 1.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Callable, Sequence

from shoplearn import lab08_core as core
from shoplearn.checkpoint import CheckpointError, load, save
from shoplearn.learners import bellman_backup, epsilon_greedy, q_update
from shoplearn.training import (DEFAULT_ALPHA, DEFAULT_EPSILON, DEFAULT_HALF_LIFE, GAMMA,
                                Settings, evaluate, new_state, train)

PROG = "shoplearn"


class UsageError(Exception):
    """A request the program refuses, such as a resume with mismatched settings."""


# --- argument types: each turns a string into a value or rejects it with a short reason ---

def _integer(low: int) -> Callable[[str], int]:
    def parse(text: str) -> int:
        try:
            value = int(text)
        except ValueError:
            raise argparse.ArgumentTypeError(f"{text!r} is not an integer") from None
        if value < low:
            raise argparse.ArgumentTypeError(f"must be an integer >= {low}, got {value}")
        return value
    return parse


def _number(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a number") from None
    if math.isnan(value):
        raise argparse.ArgumentTypeError("nan is not allowed")
    return value


def _alpha(text: str) -> float:
    value = _number(text)
    if not 0.0 < value <= 1.0:
        raise argparse.ArgumentTypeError(f"must be in (0, 1], got {text}")
    return value


def _half_life(text: str) -> float:
    value = _number(text)
    if not value > 0.0:
        raise argparse.ArgumentTypeError(f"must be > 0 (or inf), got {text}")
    return value


def _epsilon(text: str) -> float:
    value = _number(text)
    if not 0.0 <= value <= 1.0:
        raise argparse.ArgumentTypeError(f"must be in [0, 1], got {text}")
    return value


def build_parser() -> argparse.ArgumentParser:
    """The parser for all three commands."""
    parser = argparse.ArgumentParser(
        prog=PROG, description="Q-learning for the Lab 07 shop that saves and resumes.")
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    tr = commands.add_parser("train", help="train (or resume) and save a checkpoint")
    tr.add_argument("--fee", type=_integer(0), required=True, help="delivery fee, integer >= 0")
    tr.add_argument("--days", type=_integer(1), required=True,
                    help="days to train in this run, integer >= 1")
    tr.add_argument("--seed", type=_integer(0), required=True, help="seed, integer >= 0")
    tr.add_argument("--out", required=True, help="checkpoint file to write")
    tr.add_argument("--resume", metavar="FILE", help="checkpoint to continue from")
    tr.add_argument("--alpha", type=_alpha, help=f"first step size (default {DEFAULT_ALPHA})")
    tr.add_argument("--half-life", type=_half_life,
                    help=f"step-size half-life in visits, inf allowed "
                         f"(default {DEFAULT_HALF_LIFE:g})")
    tr.add_argument("--epsilon", type=_epsilon,
                    help=f"exploration rate (default {DEFAULT_EPSILON})")

    ev = commands.add_parser("evaluate", help="score the greedy policy of a checkpoint")
    ev.add_argument("file", metavar="FILE", help="checkpoint to evaluate")

    cp = commands.add_parser("compare", help="run the three routes of Lab 07")
    cp.add_argument("--fee", type=_integer(0), required=True, help="delivery fee, integer >= 0")
    cp.add_argument("--days", type=_integer(1), required=True,
                    help="days of Q-learning per seed, integer >= 1")
    cp.add_argument("--n-seeds", type=_integer(2), required=True,
                    help="number of seeds (0 .. K-1), integer >= 2")
    return parser


def _settings_for_resume(args: argparse.Namespace, saved: Settings) -> Settings:
    """Check the command line against the checkpoint; the saved values win when omitted."""
    given = {"fee": args.fee, "seed": args.seed, "alpha": args.alpha,
             "half_life": args.half_life, "epsilon": args.epsilon}
    names = {"half_life": "--half-life"}
    for key, value in given.items():
        if value is not None and value != getattr(saved, key):
            raise UsageError(f"{names.get(key, '--' + key)} {value:g} does not match the "
                             f"checkpoint ({getattr(saved, key):g})")
    return saved


def cmd_train(args: argparse.Namespace) -> int:
    if args.resume is not None:
        state = load(args.resume)
        _settings_for_resume(args, state.settings)
    else:
        state = new_state(Settings(
            fee=args.fee, seed=args.seed,
            alpha=DEFAULT_ALPHA if args.alpha is None else args.alpha,
            half_life=DEFAULT_HALF_LIFE if args.half_life is None else args.half_life,
            epsilon=DEFAULT_EPSILON if args.epsilon is None else args.epsilon))
    state = train(state, args.days)
    try:
        save(state, args.out)
    except OSError as exc:
        raise UsageError(f"cannot write {args.out}: {exc.strerror or exc}") from None
    print(f"trained {args.days} days ({state.days_trained} in total); saved {args.out}")
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    print(json.dumps(evaluate(load(args.file))))
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    params = core.ShopParams(order_fixed_cost=args.fee)
    result = core.compare_strategies(
        params, GAMMA, backup=bellman_backup, choose_action=epsilon_greedy, update=q_update,
        q_steps=args.days, seeds=tuple(range(args.n_seeds)))
    print(json.dumps({"fee": args.fee, "days": args.days, "n_seeds": args.n_seeds,
                      "optimum": result.optimum, "routes": result.rows()}))
    return 0


COMMANDS = {"train": cmd_train, "evaluate": cmd_evaluate, "compare": cmd_compare}


def main(argv: Sequence[str] | None = None) -> int:
    """Run one command; return the exit code."""
    args = build_parser().parse_args(argv)  # exits with 2 and a usage message on bad input
    try:
        return COMMANDS[args.command](args)
    except (CheckpointError, UsageError) as exc:
        print(f"{PROG}: error: {exc}", file=sys.stderr)
    except KeyboardInterrupt:
        print(f"{PROG}: interrupted; nothing was saved", file=sys.stderr)
        return 130
    return 1
