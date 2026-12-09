"""Saving and loading a ``TrainingState`` as a JSON checkpoint.

JSON because it is plain text (a person can open it), needs no extra library, and Python
writes every float with ``repr``, which reads back to the same 64-bit value: the table
survives the round trip bit for bit. ``-inf`` (orders that do not fit) is not valid JSON, so
those cells are written as ``null`` and an infinite half-life as the string ``"inf"``.

Every check that can fail is made before anything is written, and the file is written to a
temporary file first and then renamed over ``path``, so an error never leaves a half-written
checkpoint and ``--out`` may be the same file as ``--resume``.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from shoplearn import lab08_core as core
from shoplearn.training import Settings, TrainingState, q_sha256

FORMAT = "shoplearn-checkpoint"
VERSION = 1


class CheckpointError(Exception):
    """A checkpoint that cannot be read: missing, damaged or of an unknown version."""


def to_dict(state: TrainingState) -> dict[str, Any]:
    """The checkpoint as plain JSON values."""
    s = state.settings
    mask = core.legal_mask(s.params)
    return {
        "format": FORMAT,
        "version": VERSION,
        "settings": {
            "fee": s.fee, "seed": s.seed, "alpha": s.alpha,
            "half_life": "inf" if math.isinf(s.half_life) else s.half_life,
            "epsilon": s.epsilon,
        },
        "days_trained": state.days_trained,
        "q": [[float(x) if legal else None for x, legal in zip(row, mrow)]
              for row, mrow in zip(state.q, mask)],
        "visits": [[int(x) for x in row] for row in state.visits],
        "env": state.env_state,
        "agent_rng": state.agent_rng_state,
        "q_sha256": q_sha256(state.q),
    }


def save(state: TrainingState, path: str | os.PathLike[str]) -> None:
    """Write the checkpoint atomically (temporary file, then rename)."""
    text = json.dumps(to_dict(state), allow_nan=False, indent=1)
    target = Path(path)
    fd, tmp = tempfile.mkstemp(prefix=".shoplearn-", suffix=".tmp", dir=target.parent or ".")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, target)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _int(value: Any, what: str, low: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < low:
        raise CheckpointError(f"{what} must be an integer >= {low}")
    return value


def _float(value: Any, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CheckpointError(f"{what} must be a number")
    return float(value)


def from_dict(data: Any) -> TrainingState:
    """Check a decoded checkpoint field by field and rebuild the state.

    Raises:
        CheckpointError: Naming the first thing that is wrong.
    """
    if not isinstance(data, dict) or data.get("format") != FORMAT:
        raise CheckpointError("damaged: not a shoplearn checkpoint")
    if data.get("version") != VERSION:
        raise CheckpointError(f"checkpoint format version {data.get('version')!r} is not "
                              f"supported (this program reads version {VERSION})")
    try:
        raw = data["settings"]
        half_life = raw["half_life"]
        half_life = math.inf if half_life == "inf" else _float(half_life, "half_life")
        try:
            settings = Settings(fee=_int(raw["fee"], "fee"), seed=_int(raw["seed"], "seed"),
                                alpha=_float(raw["alpha"], "alpha"), half_life=half_life,
                                epsilon=_float(raw["epsilon"], "epsilon"))
        except ValueError as exc:
            raise CheckpointError(f"bad settings: {exc}") from exc
        params = settings.params
        mask = core.legal_mask(params)
        days = _int(data["days_trained"], "days_trained")

        q_rows, v_rows = data["q"], data["visits"]
        if (not isinstance(q_rows, list) or len(q_rows) != mask.shape[0]
                or any(not isinstance(r, list) or len(r) != mask.shape[1] for r in q_rows)):
            raise CheckpointError(f"q must be a {mask.shape[0]}x{mask.shape[1]} table")
        q = np.full(mask.shape, -np.inf)
        for (s, a), legal in np.ndenumerate(mask):
            cell = q_rows[s][a]
            if legal:
                q[s, a] = _float(cell, f"q[{s}][{a}]")
                if not math.isfinite(q[s, a]):
                    raise CheckpointError(f"q[{s}][{a}] is not finite")
            elif cell is not None:
                raise CheckpointError(f"q[{s}][{a}] is an order that does not fit; must be null")

        if (not isinstance(v_rows, list) or len(v_rows) != mask.shape[0]
                or any(not isinstance(r, list) or len(r) != mask.shape[1] for r in v_rows)):
            raise CheckpointError(f"visits must be a {mask.shape[0]}x{mask.shape[1]} table")
        visits = np.array([[_int(x, "visits") for x in row] for row in v_rows], dtype=float)
        if visits[~mask].any() or visits.sum() != days:
            raise CheckpointError("visits do not add up to days_trained")

        env = core.InventoryEnv(params)
        try:
            env.set_state(data["env"])
        except ValueError as exc:
            raise CheckpointError(f"bad shop state: {exc}") from exc
        env_state = env.get_state()
        if env_state["stock"] is None or env_state["rng"] is None:
            raise CheckpointError("bad shop state: the shop was never started")
        if env_state["day"] != days % params.horizon:
            raise CheckpointError("the shop's day does not match days_trained")

        agent_rng_state = data["agent_rng"]
        try:
            np.random.default_rng(0).bit_generator.state = agent_rng_state
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise CheckpointError(f"bad exploration generator state: {exc!r}") from exc

        if data["q_sha256"] != q_sha256(q):
            raise CheckpointError("the table does not match its checksum q_sha256")
    except KeyError as exc:
        raise CheckpointError(f"missing field {exc}") from exc
    except (TypeError, AttributeError) as exc:
        raise CheckpointError(f"malformed field: {exc}") from exc
    return TrainingState(settings, days, q, visits, env_state, agent_rng_state)


def load(path: str | os.PathLike[str]) -> TrainingState:
    """Read and check a checkpoint.

    Raises:
        CheckpointError: If the file is missing, unreadable, truncated, damaged or of
            another format version.
    """
    try:
        text = Path(path).read_text(encoding="utf-8")
    except FileNotFoundError:
        raise CheckpointError(f"checkpoint {path} does not exist") from None
    except IsADirectoryError:
        raise CheckpointError(f"checkpoint {path} is a directory") from None
    except (OSError, UnicodeDecodeError) as exc:
        raise CheckpointError(f"cannot read checkpoint {path}: {exc}") from None
    try:
        data = json.loads(text)
    except (json.JSONDecodeError, RecursionError):
        raise CheckpointError(f"checkpoint {path} is damaged or truncated "
                              "(not valid JSON)") from None
    try:
        return from_dict(data)
    except CheckpointError as exc:
        raise CheckpointError(f"checkpoint {path}: {exc}") from None
