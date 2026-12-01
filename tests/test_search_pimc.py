"""PIMC on the JAX engine (rotten_rl/search/): the rollout plays the round to its end like a plain
loop, the likelihood of a deal replays the round, and the decisions cover exactly the legal actions."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("optax")

import jax.numpy as jnp  # noqa: E402

from rotten_rl.jax_engine import game as jg  # noqa: E402
from rotten_rl.jax_engine import ppo  # noqa: E402

from rotten_rl.search import likelihood, pimc, policy, rollout  # noqa: E402
from search_states import format_net, midround_state, plain_net  # noqa: E402


def test_rollout_round_matches_a_plain_loop():
    n = 3
    s = midround_state(n, round_ptr=3, plays=4, seed=7)
    params = plain_net(n, 1)
    got = np.asarray(rollout.rollout_round(params, s, jax.random.PRNGKey(0), sample=False))
    start, total = int(s.round_ptr), np.zeros(n)
    while int(s.round_ptr) == start:
        obs = jg.observation(s, s.current)
        logits = jnp.where(jg.legal_mask(s), ppo.mlp(params, obs[None, :])[0], ppo.ILLEGAL)
        s, r = jg.step(s, int(jnp.argmax(logits)))
        total += np.asarray(r)
    np.testing.assert_allclose(got, total, atol=1e-6)
    assert abs(total).sum() > 0


@pytest.mark.parametrize("n", [2, 3])
def test_action_values_cover_the_legal_actions(n):
    s = midround_state(n, round_ptr=5, plays=n + 2, seed=3)    # hand of 6, playing
    params = plain_net(n, 2)
    actions, values, valid, ok = jax.jit(
        lambda st, k: pimc.action_values(params, st, k, num_samples=8))(s, jax.random.PRNGKey(0))
    legal = np.flatnonzero(np.asarray(jg.legal_mask(s)))
    np.testing.assert_array_equal(np.asarray(actions)[np.asarray(valid)], legal)
    v = np.asarray(values)
    assert np.isfinite(v[np.asarray(valid)]).all() and np.isneginf(v[~np.asarray(valid)]).all()
    a = int(pimc.pimc_action(params, s, jax.random.PRNGKey(0), num_samples=8))
    assert a in legal
    assert 0.0 <= float(ok) <= 1.0


@pytest.mark.parametrize("n", [2, 3])
def test_bid_likelihood_with_the_true_hands_replays_the_bids(n):
    """Bids made by the network: with the true hands (mid-play), bid_log_likelihood equals the sum
    of the log-probabilities the network gave the others' bids when they made them."""
    params = plain_net(n, 4)
    s = midround_state(n, round_ptr=4, plays=0, seed=11)        # start of a round of 5, bidding
    rng = np.random.RandomState(0)
    logps = {}
    while int(s.phase) == jg.BIDDING:
        q = int(s.current)
        logits = jnp.where(jg.legal_mask(s), ppo.mlp(params, jg.observation(s, q)[None, :])[0],
                           ppo.ILLEGAL)
        lp = np.asarray(jax.nn.log_softmax(logits))
        a = int(rng.choice(np.flatnonzero(np.asarray(jg.legal_mask(s)))))
        logps[q] = lp[a]
        s, _ = jg.step(s, a)
    for _ in range(n + 1):                                       # a few cards into the play
        s, _ = jg.step(s, int(np.flatnonzero(np.asarray(jg.legal_mask(s)))[0]))
    p = int(s.current)
    got = float(likelihood.bid_log_likelihood(params, s, s.hands, p))
    want = sum(v for q, v in logps.items() if q != p)
    assert abs(got - want) < 1e-4


@pytest.mark.parametrize("n", [2, 3])
def test_history_likelihood_with_the_true_hands_replays_the_round(n):
    """With the true hands, history_log_likelihood is the sum of the log-probabilities the network
    gave every move of the others this round (bids and cards), for a network with formats."""
    params = format_net(n, 5)
    s = midround_state(n, round_ptr=4, plays=0, seed=12)        # start of a round of 5
    rng = np.random.RandomState(1)
    total = {q: 0.0 for q in range(n)}
    for _ in range(n + 2 * n + 1):                               # bids, two tricks and a card
        q = int(s.current)
        lp = np.asarray(jax.nn.log_softmax(policy.logits(params, s, q)))
        a = int(rng.choice(np.flatnonzero(np.asarray(jg.legal_mask(s)))))
        total[q] += lp[a]
        s, _ = jg.step(s, a)
    p = int(s.current)
    got = float(jax.jit(lambda st, h: likelihood.history_log_likelihood(params, st, h, p))(s, s.hands))
    want = sum(v for q, v in total.items() if q != p)
    assert abs(got - want) < 1e-3


def test_history_likelihood_rules_out_impossible_deals():
    """A deal that gives a player a card of a suit it did not follow makes its play illegal."""
    n = 2
    params = format_net(n, 6)
    case = None
    for seed in range(200):
        s = midround_state(n, round_ptr=6, plays=n + 3, seed=seed)   # hand of 7, playing
        p = int(s.current)
        hands = np.asarray(s.hands).copy()
        for q, suit in np.argwhere(np.asarray(s.voids)):
            give = [c for c in np.flatnonzero(hands[p]) if int(jg.SUIT_OF[c]) == suit]
            if q != p and give and hands[q].any():
                case = (s, p, int(q), give[0], int(np.flatnonzero(hands[q])[0]))
                break
        if case:
            break
    assert case, "no usable void in 200 matches"
    s, p, q, g, t = case
    hands = np.asarray(s.hands).copy()
    hands[p, g], hands[q, g] = False, True
    hands[q, t], hands[p, t] = False, True
    bad = float(likelihood.history_log_likelihood(params, s, jnp.asarray(hands), p))
    good = float(likelihood.history_log_likelihood(params, s, s.hands, p))
    assert np.isfinite(good) and bad < good - 1e3


@pytest.mark.parametrize("n", [2, 3])
def test_decide_plays_legal_and_keeps_the_network_with_a_huge_margin(n):
    params = format_net(n, 7)
    s = jg.format_game(jax.random.PRNGKey(3), n)
    step = jax.jit(jg.step)
    rng = np.random.RandomState(2)
    for _ in range(n + 1):
        s, _ = step(s, int(rng.choice(np.flatnonzero(np.asarray(jg.legal_mask(s))))))
    legal = np.flatnonzero(np.asarray(jg.legal_mask(s)))
    run = jax.jit(lambda st, k, z: pimc.decide(params, st, k, 16, "history", z))
    a, info = run(s, jax.random.PRNGKey(0), 0.0)
    assert int(a) in legal and np.isfinite(float(info["gain"]))
    a, info = run(s, jax.random.PRNGKey(0), 1e9)
    assert int(a) == int(policy.greedy_action(params, s)) and not bool(info["changed"])
