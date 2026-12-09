"""The part that remembers: training in sessions must equal training once."""

import numpy as np
import pytest

from shoplearn import lab08_core as core
from shoplearn.learners import epsilon_greedy, q_update
from shoplearn.training import GAMMA, Settings, new_state, q_sha256, train


def reference_q(settings: Settings, days: int) -> np.ndarray:
    """The table ``run_q_learning`` builds, caught through the update callback."""
    seen = {}

    def update(q, *args):
        seen["q"] = q
        q_update(q, *args)

    core.run_q_learning(settings.params, GAMMA, days, settings.seed, epsilon_greedy, update,
                        settings.alpha, settings.half_life, settings.epsilon)
    return seen["q"]


@pytest.mark.parametrize("settings", [
    Settings(fee=0, seed=0),
    Settings(fee=200, seed=7, alpha=0.3, half_life=float("inf"), epsilon=0.1),
])
def test_one_session_matches_run_q_learning(settings):
    days = 350  # crosses three episode ends
    ours = train(new_state(settings), days).q
    assert np.array_equal(ours, reference_q(settings, days))


@pytest.mark.parametrize("a, b", [(1, 1), (99, 1), (100, 100), (100, 1), (37, 263), (250, 50)])
def test_two_sessions_equal_one(a, b):
    settings = Settings(fee=200, seed=3)
    once = train(new_state(settings), a + b)
    twice = train(train(new_state(settings), a), b)
    assert q_sha256(once.q) == q_sha256(twice.q)
    assert np.array_equal(once.visits, twice.visits)
    assert once.days_trained == twice.days_trained == a + b


def test_many_short_sessions_equal_one():
    settings = Settings(fee=100, seed=11)
    state = new_state(settings)
    for days in [5, 95, 1, 199, 3, 97]:
        state = train(state, days)
    assert np.array_equal(state.q, train(new_state(settings), 400).q)


def test_train_does_not_change_its_input():
    state = new_state(Settings(fee=0, seed=0))
    before = state.q.copy(), dict(state.env_state)
    train(state, 10)
    assert np.array_equal(state.q, before[0]) and state.env_state == before[1]


def test_illegal_orders_stay_minus_inf():
    q = train(new_state(Settings(fee=0, seed=0)), 500).q
    mask = core.legal_mask(core.ShopParams())
    assert np.isneginf(q[~mask]).all() and np.isfinite(q[mask]).all()


@pytest.mark.parametrize("kwargs", [
    {"fee": -1, "seed": 0}, {"fee": 0, "seed": -1}, {"fee": 0, "seed": 0, "alpha": 0.0},
    {"fee": 0, "seed": 0, "alpha": 1.5}, {"fee": 0, "seed": 0, "half_life": 0.0},
    {"fee": 0, "seed": 0, "half_life": float("nan")}, {"fee": 0, "seed": 0, "epsilon": 1.1},
])
def test_settings_reject_out_of_range(kwargs):
    with pytest.raises(ValueError):
        Settings(**kwargs)
