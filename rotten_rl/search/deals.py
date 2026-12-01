"""
rotten_rl/search/deals.py  —  Inventing and repairing the hidden hands (JAX engine).

`complete_hands` is the one routine behind all of it: given what each other player can hold (a
bool[n, 52] from knowledge.can_hold), how many cards each one holds and a partial assignment, it
gives each one its missing cards at random among the free cards it can hold, the most constrained
first. A fresh deal (`sample_hands_constrained`) completes an empty assignment; a particle of the
filter (`repair`) keeps the cards that still fit what is known and completes the rest.

`sample_hands` is the first sampler (16/11): random deals rejected if they give a player a suit it
did not follow (only that; an invalid deal is used if 32 tries fail). Kept to compare.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from rotten_rl.jax_engine import game as jg

from .knowledge import can_hold, hand_counts, unseen

SAMPLE_TRIES = 32          # rejection sampler: random deals tried to respect the known voids
COMPLETE_TRIES = 8         # complete_hands: random fillings tried before giving up


def _first_k(mask, u, k):
    """bool[52]: `k` cards of `mask`, those with the smallest `u` (a random order)."""
    rank = jnp.argsort(jnp.argsort(jnp.where(mask, u, 2.0)))
    return mask & (rank < k)


def complete_hands(key, can, counts, hands, tries=COMPLETE_TRIES):
    """Fills `hands` (bool[n, 52], each row a subset of `can` with at most `counts` cards, rows
    disjoint) so that each player q holds exactly counts[q] cards it can hold, taking free cards
    (in some row of `can`, in no row of `hands`) at random; the players with fewest options are
    filled first. A dead end is retried up to `tries` times. Returns (hands, ok)."""
    need = counts - hands.sum(axis=1)
    taken0 = hands.any(axis=0)
    order = jnp.argsort((can & ~taken0[None, :]).sum(axis=1))           # fewest options first

    def one(k):
        u = jax.random.uniform(k, (52,))

        def fill(carry, q):
            taken, h = carry
            mine = _first_k(can[q] & ~taken, u, need[q])
            return (taken | mine, h.at[q].set(h[q] | mine)), None

        (_, h), _ = jax.lax.scan(fill, (taken0, hands), order)
        return h, (h.sum(axis=1) == counts).all()

    all_h, all_ok = jax.vmap(one)(jax.random.split(key, tries))
    first = jnp.argmax(all_ok)
    return all_h[first], all_ok.any()


def sample_hands_constrained(key, state, player, tries=COMPLETE_TRIES, can=None):
    """A deal of the unseen cards to the other players that respects everything `player` knows
    (knowledge.can_hold: unseen cards, suits not followed, trump when it did not trump), each one
    with as many cards as it holds; `player`'s row is its real hand. Returns (hands, valid)."""
    n = state.hands.shape[0]
    can = can_hold(state, player) if can is None else can
    hands, ok = complete_hands(key, can, hand_counts(state, player), jnp.zeros((n, 52), bool),
                               tries)
    return hands.at[player].set(state.hands[player]), ok


def repair(key, state, player, hands, can=None, must=(-1, -1), drop=0):
    """Makes a deal agree with what `player` knows, changing as little as possible: keeps the cards
    each one can still hold, forces card must[1] into the hand of must[0] (when must[0] >= 0: the
    card that player is about to play), gives back at random the cards over its count, optionally
    `drop` more at random (to diversify copies of a particle) and completes the hands with
    complete_hands. If it cannot be completed, a fresh deal is drawn. Returns (hands, repaired_ok)."""
    n = state.hands.shape[0]
    can = can_hold(state, player) if can is None else can
    counts = hand_counts(state, player)
    k_trim, k_fill, k_fresh = jax.random.split(key, 3)
    forced = ((jnp.arange(n) == must[0])[:, None] & (jnp.arange(52) == must[1])[None, :]
              & (must[0] >= 0))
    h = (hands & can & ~forced.any(axis=0)[None, :]) | forced
    # Keep counts[q] - drop cards of each row (the forced card first), at random.
    u = jax.random.uniform(k_trim, (n, 52)) + forced * 2.0
    rank = jnp.argsort(jnp.argsort(-jnp.where(h, u, -1.0), axis=1), axis=1)
    keep = jnp.maximum(counts - drop, forced.sum(axis=1))
    h = h & (rank < keep[:, None])
    h, ok = complete_hands(k_fill, can | forced, counts, h)
    fresh, _ = sample_hands_constrained(k_fresh, state, player, can=can | forced)
    hands = jnp.where(ok, h.at[player].set(state.hands[player]), fresh)
    return hands, ok


def sample_hands(key, state, player):
    """The first sampler (rejection): a deal of the unseen cards to the other players, rejected if
    it gives a player a suit it did not follow (state.voids only), up to SAMPLE_TRIES; if none is
    valid, the last one is used. Returns (hands, valid)."""
    n = state.hands.shape[0]
    pool = unseen(state, player)
    counts = hand_counts(state, player)
    ends = jnp.cumsum(counts)
    starts = ends - counts

    def one(k):
        # Random order of the unseen cards first (the seen ones are pushed to the end).
        r = jax.random.uniform(k, (52,)) + jnp.where(pool, 0.0, 2.0)
        order = jnp.argsort(r)
        pos = jnp.zeros((52,), jnp.int32).at[order].set(jnp.arange(52))  # card -> slot
        slot_of = (pos[:, None] >= starts[None, :]) & (pos[:, None] < ends[None, :])  # [52, n]
        dealt = pool & slot_of.any(axis=1)
        q_of = jnp.argmax(slot_of, axis=1)
        hands = (q_of[None, :] == jnp.arange(n)[:, None]) & dealt[None, :]
        ok = ~(hands & state.voids[:, jg.SUIT_OF]).any()
        return hands, ok

    hands_all, ok_all = jax.vmap(one)(jax.random.split(key, SAMPLE_TRIES))
    first = jnp.argmax(ok_all)                                   # first valid try (0 if none)
    return hands_all[first].at[player].set(state.hands[player]), ok_all.any()
