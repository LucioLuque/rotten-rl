"""The particle filter over the hidden hands (rotten_rl/search/particles.py): along a round, every
particle keeps agreeing with what the tracking player knows; a particle holding the real hands is
never ruled out; a new round starts fresh particles; and PIMC can use them."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("optax")

import jax.numpy as jnp  # noqa: E402

from rotten_rl.jax_engine import game as jg  # noqa: E402
from rotten_rl.search import knowledge, particles, pimc  # noqa: E402
from search_states import format_net  # noqa: E402


def _play_round(n, seed, num=16):
    """Follows a whole round (and the first move of the next) for seat 0 with `num` particles, the
    first of them the real hands. Yields (state, particles) after each move."""
    params = format_net(n, seed)
    s = jg.format_game(jax.random.PRNGKey(seed), n)
    rng = np.random.RandomState(seed)
    seat = 0
    parts = particles.init(jax.random.PRNGKey(seed), s, seat, num)
    parts = parts._replace(hands=parts.hands.at[0].set(s.hands))
    track = jax.jit(lambda pt, st, a, nw, k: particles.track(params, pt, st, a, nw, seat, k))
    start = int(s.round_ptr)
    i = 0
    while int(s.round_ptr) <= start + 1 and i < 200:
        a = int(rng.choice(np.flatnonzero(np.asarray(jg.legal_mask(s)))))
        new, _ = jg.step(s, a)
        parts = track(parts, s, a, new, jax.random.PRNGKey(1000 + i))
        s, i = new, i + 1
        yield s, parts
        if int(s.round_ptr) > start:
            break


@pytest.mark.parametrize("n", [2, 4, 7])
def test_particles_always_agree_with_what_is_known(n):
    for s, parts in _play_round(n, seed=n):
        if bool(jg.is_terminal(s)):
            break
        hands = np.asarray(particles.refresh(jax.random.PRNGKey(0), parts, s, 0))
        can = np.asarray(knowledge.can_hold(s, 0))
        true = np.asarray(s.hands)
        for h in hands:
            np.testing.assert_array_equal(h[0], true[0])
            np.testing.assert_array_equal(h.sum(axis=1), true.sum(axis=1))
            assert not (h[1:] & ~can[1:]).any()
        assert np.isfinite(np.asarray(parts.logw)).all() or np.asarray(parts.logw).max() > -1e3


@pytest.mark.parametrize("n", [3, 5])
def test_the_real_hands_are_never_ruled_out(n):
    """Particle 0 starts as the real deal; until the first resampling it must keep a finite weight
    (the network gives some probability to every legal move)."""
    for s, parts in _play_round(n, seed=10 + n, num=8):
        lw = np.asarray(parts.logw)
        if (lw == 0).all():                     # resampled (or a new round): stop checking
            break
        assert lw[0] > -1e3


def test_a_new_round_starts_fresh_particles():
    states = list(_play_round(3, seed=21, num=8))
    s, parts = states[-1]
    assert (np.asarray(parts.logw) == 0).all()
    np.testing.assert_array_equal(np.asarray(parts.hands[:, 0]),
                                  np.broadcast_to(np.asarray(s.hands[0]), parts.hands[:, 0].shape))


def test_pimc_decides_with_particles():
    n = 3
    params = format_net(n, 4)
    s = jg.format_game(jax.random.PRNGKey(5), n)
    rng = np.random.RandomState(5)
    while int(s.current) != 0 or int(s.phase) != jg.PLAYING:
        s, _ = jg.step(s, int(rng.choice(np.flatnonzero(np.asarray(jg.legal_mask(s))))))
    parts = particles.init(jax.random.PRNGKey(6), s, 0, 8)
    a, info = jax.jit(lambda st, k, pt: pimc.decide(params, st, k, 16, "history", 0.5,
                                                    sampler="constrained", particles=pt))(
        s, jax.random.PRNGKey(7), parts)
    assert int(a) in np.flatnonzero(np.asarray(jg.legal_mask(s)))
    assert np.isfinite(float(info["gain"])) and float(info["ess"]) >= 1.0
    hands, logw, _ = pimc.draw_deals(params, s, jax.random.PRNGKey(8), 6, particles=parts)
    assert hands.shape[0] == 6 + 8 and np.isfinite(np.asarray(logw)).all()
