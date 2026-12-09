"""The three learner functions from Lab 07: value iteration's backup and Q-learning's
choice and update. Signatures are fixed by ``lab08_core`` (``BackupFn``, ``ChooseFn``,
``UpdateFn``)."""

from __future__ import annotations

import numpy as np


def bellman_backup(p_next: np.ndarray, reward: np.ndarray, mask: np.ndarray,
                   v: np.ndarray, gamma: float) -> np.ndarray:
    """One-step lookahead of value iteration.

    ``q[s, a] = R[s, a] + gamma * sum_s2 P[a, s, s2] * v[s2]`` for every legal pair;
    orders that do not fit get ``-inf``.

    Args:
        p_next: ``P[a, s, s2]``, shape ``(actions, states, states)``.
        reward: Expected reward ``R[s, a]``, shape ``(states, actions)``.
        mask: True where the order fits on the shelf, shape ``(states, actions)``.
        v: Current state values, shape ``(states,)``.
        gamma: Discount factor.

    Returns:
        ``q`` of shape ``(states, actions)``.
    """
    expected_next = np.einsum("ast,t->sa", p_next, v)  # E[v(s2) | s, a]
    q = reward + gamma * expected_next
    return np.where(mask, q, -np.inf)


def epsilon_greedy(q: np.ndarray, state: int, epsilon: float, mask: np.ndarray,
                   rng: np.random.Generator) -> int:
    """With probability ``epsilon`` a uniformly random legal order, otherwise the greedy one.

    The greedy choice breaks ties towards the smaller order (``argmax`` takes the first
    maximum), the same rule as ``greedy_policy``. ``rng.random()`` is drawn on every call
    and ``rng.integers`` only when exploring, so the random stream depends only on the seed.
    """
    legal = np.flatnonzero(mask[state])
    if rng.random() < epsilon:
        return int(legal[rng.integers(len(legal))])
    return int(legal[np.argmax(q[state, legal])])


def q_update(q: np.ndarray, state: int, action: int, reward: float, next_state: int,
             alpha: float, gamma: float, mask: np.ndarray) -> None:
    """Q-learning update of ``q[state, action]`` in place.

    ``target = reward + gamma * max over legal a2 of q[next_state, a2]``;
    ``q[state, action] += alpha * (target - q[state, action])``. Nothing else changes.
    """
    best_next = np.max(q[next_state, mask[next_state]])
    target = reward + gamma * best_next
    q[state, action] += alpha * (target - q[state, action])
