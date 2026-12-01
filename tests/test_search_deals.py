"""What the player knows and the deals invented from it (rotten_rl/search/knowledge.py, deals.py):
the deals agree with what the player knows, and what it deduces never contradicts the real hands."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("optax")

import jax.numpy as jnp  # noqa: E402

from rotten_rl.jax_engine import game as jg  # noqa: E402

from rotten_rl.search import deals, knowledge  # noqa: E402
from search_states import midround_state  # noqa: E402


@pytest.mark.parametrize("n,plays", [(2, 3), (3, 7), (4, 9)])
def test_sample_hands_agree_with_what_the_player_knows(n, plays):
    s = midround_state(n, round_ptr=4, plays=plays, seed=n)    # hand of 5
    p = int(s.current)
    unseen = np.asarray(knowledge.unseen(s, p))
    true = np.asarray(s.hands)
    for i in range(20):
        hands, ok = deals.sample_hands(jax.random.PRNGKey(i), s, p)
        hands = np.asarray(hands)
        np.testing.assert_array_equal(hands[p], true[p])
        np.testing.assert_array_equal(hands.sum(axis=1), true.sum(axis=1))
        assert hands.sum(axis=0).max() <= 1                      # no card twice
        others = np.delete(hands, p, axis=0).any(axis=0)
        assert not (others & ~unseen).any()                      # only unseen cards are dealt
        if bool(ok):
            lacks = np.asarray(s.voids)[:, np.asarray(jg.SUIT_OF)]
            assert not (hands & lacks).any()


@pytest.mark.parametrize("n", [2, 3, 5, 7])
def test_known_voids_never_contradict_the_real_hands(n):
    """What PIMC deduces (suits not followed, trump when it did not trump) holds for the real hands,
    and with the must-trump rule a player who discarded off-suit is marked as lacking trump."""
    step = jax.jit(jg.step)
    voids_f = jax.jit(knowledge.known_voids)
    found_trump_void = False
    for seed in range(6):
        rng = np.random.RandomState(seed)
        s = jg.random_game(jax.random.PRNGKey(seed), n)
        for _ in range(250):
            if bool(jg.is_terminal(s)):
                break
            v = np.asarray(voids_f(s))
            hands = np.asarray(s.hands)
            suits = np.asarray(jg.SUIT_OF)
            for q in range(n):
                assert not (hands[q] & v[q][suits]).any(), (seed, q)
            t = int(jg.trump_suit(s))
            if t < 4 and (v[:, t] & ~np.asarray(s.voids)[:, t]).any():
                found_trump_void = True
            s, _ = step(s, int(rng.choice(np.flatnonzero(np.asarray(jg.legal_mask(s))))))
    assert found_trump_void


@pytest.mark.parametrize("n,plays", [(2, 5), (4, 11), (7, 20)])
def test_constrained_deals_respect_everything_known(n, plays):
    s = midround_state(n, round_ptr=6, plays=plays, seed=n + 1)   # hand of 7
    p = int(s.current)
    unseen = np.asarray(knowledge.unseen(s, p))
    v = np.asarray(knowledge.known_voids(s))
    true = np.asarray(s.hands)
    f = jax.jit(lambda k: deals.sample_hands_constrained(k, s, p))
    oks = 0
    for i in range(30):
        hands, ok = f(jax.random.PRNGKey(i))
        hands = np.asarray(hands)
        np.testing.assert_array_equal(hands[p], true[p])
        assert hands.sum(axis=0).max() <= 1
        others = np.delete(hands, p, axis=0).any(axis=0)
        assert not (others & ~unseen).any()
        if bool(ok):
            oks += 1
            np.testing.assert_array_equal(hands.sum(axis=1), true.sum(axis=1))
            assert not (hands & v[:, np.asarray(jg.SUIT_OF)]).any()
    assert oks >= 28


def _assert_agrees(hands, s, p, can=None):
    """hands: the real hand for p; for the others, the right number of cards they can hold."""
    can = np.asarray(knowledge.can_hold(s, p) if can is None else can)
    true = np.asarray(s.hands)
    np.testing.assert_array_equal(hands[p], true[p])
    np.testing.assert_array_equal(hands.sum(axis=1), true.sum(axis=1))
    assert hands.sum(axis=0).max() <= 1
    others = np.delete(hands, p, axis=0)
    assert not (others & ~np.delete(can, p, axis=0)).any()


@pytest.mark.parametrize("n,plays", [(2, 5), (4, 11), (7, 20)])
def test_repair_keeps_what_fits_and_fixes_the_rest(n, plays):
    """A deal drawn earlier in the round, repaired to the current state: it agrees with everything
    known now, and keeps the cards that still fit."""
    early = midround_state(n, round_ptr=6, plays=n, seed=n + 2)
    s = midround_state(n, round_ptr=6, plays=plays, seed=n + 2)       # the same match, later
    p = int(s.current)
    old, _ = deals.sample_hands_constrained(jax.random.PRNGKey(0), early, p)
    can_now = np.asarray(knowledge.can_hold(s, p))
    still = np.asarray(old) & can_now
    fixed, ok = jax.jit(lambda k, h: deals.repair(k, s, p, h))(jax.random.PRNGKey(1), old)
    fixed = np.asarray(fixed)
    assert bool(ok)
    _assert_agrees(fixed, s, p)
    kept = (fixed & still).sum() / max(still.sum(), 1)
    assert kept > 0.5                                   # most of what fitted is kept


def test_repair_forces_the_card_about_to_be_played():
    n = 4
    s = midround_state(n, round_ptr=6, plays=n + 1, seed=3)
    p = 0 if int(s.current) != 0 else 1
    q = int(s.current)
    c = int(np.flatnonzero(np.asarray(s.hands[q]))[0])               # a card q really holds
    h, _ = deals.sample_hands_constrained(jax.random.PRNGKey(2), s, p)
    h = np.asarray(h).copy()
    h[:, c] = False
    r = (q + 1) % n if (q + 1) % n != p else (q + 2) % n
    give = int(np.flatnonzero(h[r])[0])                              # put c in someone else's hand
    h[r, give], h[r, c] = False, True
    fixed, ok = deals.repair(jax.random.PRNGKey(3), s, p, jnp.asarray(h), must=(q, c))
    fixed = np.asarray(fixed)
    assert bool(ok) and fixed[q, c] and fixed[:, c].sum() == 1
    _assert_agrees(fixed, s, p)


@pytest.mark.parametrize("n", [3, 7])
def test_complete_hands_fills_exactly(n):
    s = midround_state(n, round_ptr=6, plays=2 * n, seed=n)
    p = int(s.current)
    can = knowledge.can_hold(s, p)
    counts = knowledge.hand_counts(s, p)
    h, ok = deals.complete_hands(jax.random.PRNGKey(0), can, counts, jnp.zeros((n, 52), bool))
    h = np.asarray(h)
    assert bool(ok)
    np.testing.assert_array_equal(h.sum(axis=1), np.asarray(counts))
    assert not (h & ~np.asarray(can)).any() and h.sum(axis=0).max() <= 1
