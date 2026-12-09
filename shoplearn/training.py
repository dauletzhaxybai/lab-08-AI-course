"""Q-learning that can stop and continue.

``train`` runs exactly the loop of ``lab08_core.run_q_learning``, but everything the loop
carries from one day to the next lives in a ``TrainingState``: the table, the visit counts, the
shop (stock, day of the episode, demand generator) and the agent's exploration generator. A
state saved after A days and trained for B more gives the same table, bit for bit, as A + B
days in one go, without replaying the first A.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from shoplearn import lab08_core as core
from shoplearn.learners import bellman_backup, epsilon_greedy, q_update

GAMMA = 0.95
DEFAULT_ALPHA = 0.5
DEFAULT_HALF_LIFE = 50.0
DEFAULT_EPSILON = 0.2


@dataclass(frozen=True)
class Settings:
    """What defines one training run. Fixed for the whole run, across all sessions."""

    fee: int
    seed: int
    alpha: float = DEFAULT_ALPHA
    half_life: float = DEFAULT_HALF_LIFE
    epsilon: float = DEFAULT_EPSILON

    def __post_init__(self) -> None:
        """Reject settings outside the ranges of the command-line contract."""
        if self.fee < 0:
            raise ValueError("fee must be an integer >= 0")
        if self.seed < 0:
            raise ValueError("seed must be an integer >= 0")
        if not 0.0 < self.alpha <= 1.0:
            raise ValueError("alpha must be in (0, 1]")
        if math.isnan(self.half_life) or self.half_life <= 0:
            raise ValueError("half-life must be > 0 (inf allowed)")
        if not 0.0 <= self.epsilon <= 1.0:
            raise ValueError("epsilon must be in [0, 1]")

    @property
    def params(self) -> core.ShopParams:
        """The shop these settings train on."""
        return core.ShopParams(order_fixed_cost=self.fee)


@dataclass
class TrainingState:
    """Everything the training loop needs to continue where it stopped.

    Attributes:
        settings: The run's settings.
        days_trained: Days played over all sessions.
        q: The table, shape ``(11, 11)``, ``-inf`` on orders that do not fit.
        visits: Updates so far of each (stock, order) pair; sets the step size.
        env_state: ``InventoryEnv.get_state()`` of the shop.
        agent_rng_state: ``bit_generator.state`` of the exploration generator.
    """

    settings: Settings
    days_trained: int
    q: np.ndarray
    visits: np.ndarray
    env_state: dict[str, Any]
    agent_rng_state: dict[str, Any]


def new_state(settings: Settings) -> TrainingState:
    """The state before day 1, set up exactly as ``run_q_learning`` sets it up."""
    params = settings.params
    env_seed, agent_seed = np.random.SeedSequence(settings.seed).spawn(2)
    agent_rng = np.random.default_rng(agent_seed)
    env = core.InventoryEnv(params)
    env.reset(seed=env_seed)
    mask = core.legal_mask(params)
    q = np.zeros(mask.shape)
    q[~mask] = -np.inf
    return TrainingState(settings, 0, q, np.zeros(mask.shape), env.get_state(),
                         agent_rng.bit_generator.state)


def train(state: TrainingState, days: int) -> TrainingState:
    """Play ``days`` more days from ``state``; return the new state (``state`` is not changed).

    The body of the loop is that of ``lab08_core.run_q_learning``, line for line.
    """
    if days < 1:
        raise ValueError("days must be at least 1")
    s = state.settings
    params = s.params
    mask = core.legal_mask(params)
    q = state.q.copy()
    visits = state.visits.copy()
    env = core.InventoryEnv(params)
    env.set_state(state.env_state)
    agent_rng = np.random.default_rng(0)
    agent_rng.bit_generator.state = state.agent_rng_state
    stock = env.get_state()["stock"]
    for _ in range(days):
        action = int(epsilon_greedy(q, stock, s.epsilon, mask, agent_rng))
        next_stock, reward, terminated, truncated, _ = env.step(action)
        step = s.alpha / (1.0 + visits[stock, action] / s.half_life)
        visits[stock, action] += 1
        q_update(q, stock, action, reward, next_stock, step, GAMMA, mask)
        stock = next_stock
        if terminated or truncated:
            stock, _ = env.reset()  # seed=None keeps the demand stream going
    return TrainingState(s, state.days_trained + days, q, visits, env.get_state(),
                         agent_rng.bit_generator.state)


def q_sha256(q: np.ndarray) -> str:
    """The fingerprint of a table that ``evaluate`` reports."""
    return hashlib.sha256(np.ascontiguousarray(q, dtype="<f8").tobytes()).hexdigest()


def evaluate(state: TrainingState) -> dict[str, Any]:
    """The report of ``python -m shoplearn evaluate``: how good the greedy policy is."""
    params = state.settings.params
    mask = core.legal_mask(params)
    policy = core.greedy_policy(state.q, mask)
    score = core.score_policy(params, policy, GAMMA)
    optimum = core.run_value_iteration(params, GAMMA, bellman_backup).score
    return {
        "days_trained": state.days_trained,
        "fee": state.settings.fee,
        "seed": state.settings.seed,
        "score": score,
        "optimum": optimum,
        "regret": optimum - score,
        "policy": [int(a) for a in policy.probs.argmax(axis=1)],
        "q_sha256": q_sha256(state.q),
        "policy_description": core.describe_policy(policy),
    }
