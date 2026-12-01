"""
rotten_rl/search/particles.py  —  A particle filter over the hidden hands (JAX engine).

As a robot's particle filter tracks where it might be, this one tracks what the other players might
hold, from the point of view of one player, along a round:

- A particle is a deal: the hands of the other players (bool[n, 52]). At the start of the round
  they are fresh deals that respect what is known (deals.sample_hands_constrained), all with the
  same weight.
- Each move of another player is a measurement. Before weighing it, each particle is repaired so it
  agrees with what is known after the move (deals.repair: the card it plays goes into its hand, a
  suit it shows it lacks leaves its hand), changing as few cards as possible. Then its weight is
  multiplied by the probability the network gives that move with that particle's hand.
- When most of the weight sits on few particles, they are resampled: the heavy ones are copied and
  the light ones dropped; each copy changes a couple of cards at random (still respecting what is
  known) so the copies do not stay identical.

PIMC (pimc.py) uses the particles as part of its deals, with fresh deals next to them; the weight of
every deal is then recomputed from the whole round (see pimc.draw_deals), so the filter only decides
WHICH deals are simulated, not how much each one counts.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from rotten_rl.jax_engine import game as jg

from .deals import repair, sample_hands_constrained
from .knowledge import can_hold, known_voids
from .policy import log_prob

RESAMPLE_BELOW = 0.5       # resample when the effective number of particles is below this share
REJUVENATE_DROP = 2        # cards per hand a resampled copy gives back and draws again


class Particles(NamedTuple):
    hands: jnp.ndarray     # bool[P, n, 52]  the deals (the tracking player's row is its real hand)
    logw: jnp.ndarray      # float[P]        log weights since the last resampling


def effective_size(logw):
    """The effective number of particles of these log weights (P when all are equal)."""
    w = jax.nn.softmax(logw)
    return 1.0 / (w ** 2).sum()


def init(key, state, player, num):
    """`num` fresh particles for `player` in `state`, all with the same weight."""
    hands, _ = jax.vmap(lambda k: sample_hands_constrained(k, state, player))(
        jax.random.split(key, num))
    return Particles(hands, jnp.zeros((num,), jnp.float32))


def refresh(key, particles, state, player):
    """The particles' hands repaired to agree with what `player` knows in `state` (bool[P, n, 52])."""
    can = can_hold(state, player)
    hands, _ = jax.vmap(lambda k, h: repair(k, state, player, h, can))(
        jax.random.split(key, particles.hands.shape[0]), particles.hands)
    return hands


def observe(params, particles, state, action, player, key, temperature=1.0):
    """The particles after the current player of `state` played `action` (a move of `player` itself
    tells nothing: only the repair applies). See the module docstring."""
    num = particles.hands.shape[0]
    q = state.current
    after, _ = jg.step(state, action)
    # What is known once the move is seen: the voids it reveals, and that q held the card.
    can = can_hold(state, player, known_voids(after))
    must = (jnp.where((action < jg.BID_OFFSET) & (q != player), q, -1), action)
    k_rep, k_res, k_rej = jax.random.split(key, 3)
    hands, _ = jax.vmap(lambda k, h: repair(k, state, player, h, can, must))(
        jax.random.split(k_rep, num), particles.hands)
    lp = jax.vmap(lambda h: log_prob(params, state._replace(hands=h), q, action, temperature))(hands)
    logw = particles.logw + jnp.where(q != player, lp, 0.0)
    # Resample (and rejuvenate the copies) when the weight sits on few particles.
    idx = jax.random.categorical(k_res, logw, shape=(num,))
    copies, _ = jax.vmap(lambda k, h: repair(k, state, player, h, can, must, REJUVENATE_DROP))(
        jax.random.split(k_rej, num), hands[idx])
    low = effective_size(logw) < RESAMPLE_BELOW * num
    return Particles(jnp.where(low, copies, hands), jnp.where(low, 0.0, logw))


def track(params, particles, state, action, new_state, player, key, temperature=1.0):
    """The particles after `action` took `state` to `new_state`: observed, or fresh ones if a new
    round started."""
    k_obs, k_new = jax.random.split(key)
    observed = observe(params, particles, state, action, player, k_obs, temperature)
    fresh = init(k_new, new_state, player, particles.hands.shape[0])
    new_round = new_state.round_ptr != state.round_ptr
    return jax.tree_util.tree_map(lambda a, b: jnp.where(new_round, a, b), fresh, observed)
