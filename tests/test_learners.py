"""The three Lab 07 functions against the checks supplied in lab08_core."""

import numpy as np

from shoplearn import lab08_core as core
from shoplearn.learners import bellman_backup, epsilon_greedy, q_update


def test_bellman_backup_passes_supplied_check():
    core.check_bellman_backup(bellman_backup)


def test_bellman_backup_marks_illegal_orders():
    params = core.ShopParams()
    p_next, reward = core.transition_model(params)
    mask = core.legal_mask(params)
    q = bellman_backup(p_next, reward, mask, np.zeros(params.n_states), 0.95)
    assert np.isneginf(q[~mask]).all()


def test_q_learning_passes_supplied_check():
    core.check_q_learning(epsilon_greedy, q_update)


def test_epsilon_greedy_ties_go_to_smaller_order():
    mask = core.legal_mask(core.ShopParams())
    q = np.where(mask, 0.0, -np.inf)
    assert epsilon_greedy(q, 4, 0.0, mask, np.random.default_rng(0)) == 0
