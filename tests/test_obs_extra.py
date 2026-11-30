"""The extra features of the observation (--obs_extra, rotten_rl/jax_engine/game.py EXTRA_SIZE):
what they say in a hand-checked position, that they only append to the 1079 values, and that
networks with and without them play each other in the JAX evaluation."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402

from rotten_rl.jax_engine import evaluate as ev  # noqa: E402
from rotten_rl.jax_engine import game as jg  # noqa: E402
from rotten_rl.jax_engine import ppo  # noqa: E402

BASE = jg.obs_size(True, True)


def card(suit, rank):                   # rank 0 = 2 ... 12 = ace
    return suit * 13 + rank


def _game(n=2):
    """Round 1 of a 3-card format, trump turned up: the 2 of suit 3."""
    order = list(range(52))
    hands = [[card(0, 12), card(0, 10), card(1, 0)], [card(0, 11), card(1, 5), card(2, 3)]]
    first = hands[0] + hands[1] + [card(3, 0)]
    rest = [c for c in order if c not in first]
    orders = np.array([first + rest] * jg.MAX_ROUNDS)
    h = np.zeros(jg.MAX_ROUNDS, np.int32)
    h[:2] = 3
    return jg.new_game(orders, n, False, h, np.zeros(jg.MAX_ROUNDS, bool))


def extra(state, p):
    return np.asarray(jg.observation(state, p, True, True, True))[BASE:]


def test_size_and_prefix():
    s = _game()
    full = np.asarray(jg.observation(s, 0, True, True, True))
    assert full.shape == (jg.obs_size(True, True, True),) == (BASE + jg.EXTRA_SIZE,)
    np.testing.assert_array_equal(full[:BASE], np.asarray(jg.observation(s, 0, True, True)))


def test_hand_strength_totals_and_order():
    s = _game()
    # player 1 (after the dealer) bids first
    assert int(s.current) == 1
    s, _ = jg.step(s, jnp.int32(jg.BID_OFFSET + 1))
    s, _ = jg.step(s, jnp.int32(jg.BID_OFFSET + 1))     # p0 bids 1 (1 + 1 != 3)
    x = extra(s, 0)
    strength, boss = x[:52], x[52:104]
    # p0 holds A, Q of suit 0 and the 2 of suit 1; unseen higher: none / K / 12 minus own none
    assert boss[card(0, 12)] == 1 and strength[card(0, 12)] == 0
    assert strength[card(0, 10)] == pytest.approx(1 / 12) and boss[card(0, 10)] == 0
    assert strength[card(1, 0)] == pytest.approx(12 / 12)
    assert strength[card(0, 11)] == 0                    # not in my hand
    totals = x[104:107]
    np.testing.assert_allclose(totals, [2 / 3, 2 / 3, 3 / 3])
    # p1 leads the K of suit 0; p0 wins with the ace
    assert int(s.current) == 1
    s, _ = jg.step(s, jnp.int32(card(0, 11)))
    s, _ = jg.step(s, jnp.int32(card(0, 12)))
    x = extra(s, 0)
    tricks = x[107:107 + 52 * 7].reshape(52, 7)
    leaders = x[107 + 52 * 7:].reshape(7, 7)
    assert tricks[card(0, 11), 0] == 1 and tricks[card(0, 12), 0] == 1
    assert tricks.sum() == 2
    assert leaders[0].tolist() == [0, 1, 0, 0, 0, 0, 0]  # led by p1, relative 1 for p0
    assert leaders[1:].sum() == 0
    # the queen is now the highest left in suit 0 (A and K played)
    assert x[52 + card(0, 10)] == 1
    # p0 needed 1 and won it; p1 still needs 1; 2 tricks left
    np.testing.assert_allclose(x[104:107], [2 / 3, 1 / 3, 2 / 3])
    # p0 (winner) leads the second trick
    assert int(s.current) == 0
    s, _ = jg.step(s, jnp.int32(card(1, 0)))
    leaders = extra(s, 1)[107 + 52 * 7:].reshape(7, 7)
    assert leaders[0, 0] == 1 and leaders[1, 1] == 1     # seen from p1: p1 = 0, p0 = 1


def test_round_reset():
    s = _game()
    for a in [jg.BID_OFFSET + 1, jg.BID_OFFSET + 1]:
        s, _ = jg.step(s, jnp.int32(a))
    while int(s.round_ptr) == 0:
        mask = np.asarray(jg.legal_mask(s))
        s, _ = jg.step(s, jnp.int32(np.flatnonzero(mask)[0]))
    x = extra(s, 0)
    assert x[107:].sum() == 0
    assert (np.asarray(s.played_trick) == -1).all() and (np.asarray(s.leaders) == -1).all()


def test_networks_with_and_without_extra_play_each_other():
    key = jax.random.PRNGKey(0)
    with_extra = ppo.init(key, ppo.Config(num_players=3, hidden=(16,), formats=True, obs_extra=True))
    without = ppo.init(key, ppo.Config(num_players=3, hidden=(16,), formats=True))
    assert with_extra.policy[0][0].shape[0] == jg.obs_size(True, True, True)
    assert without.policy[0][0].shape[0] == BASE
    r = ev.match(("greedy", with_extra.policy), ("greedy", without.policy), 3, 4, 0, formats=True)
    assert np.isfinite(r["overall"]["mean_score_diff"])
    r = ev.evaluate(with_extra.policy, "heuristic", 3, 12, formats=True)
    assert 0 <= r["overall"]["win_rate"] <= 1
