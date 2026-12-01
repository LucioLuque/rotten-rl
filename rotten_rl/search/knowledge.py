"""
rotten_rl/search/knowledge.py  —  What a player knows about the hidden hands, on the JAX engine.

Everything here is public information plus the player's own hand: which cards it cannot see, how many
cards each one holds, the suits each one is known to lack (it did not follow; or it did not trump,
which is compulsory when void) and, from that, which cards each one can hold. The deal samplers
(deals.py) and the particle filter (particles.py) only ever give a player cards it can hold.
"""

from __future__ import annotations

import jax.numpy as jnp

from rotten_rl.jax_engine import game as jg


def unseen(state, player):
    """bool[52]: cards `player` cannot see (in other hands or never dealt): not in its hand, not
    played this round, not the turned trump card."""
    return (~state.hands[player] & (state.played_by < 0)
            & (jnp.arange(52) != state.trump_card))


def hand_counts(state, player):
    """int[n]: how many cards each other player holds now (0 for `player`)."""
    n = state.hands.shape[0]
    return jnp.where(jnp.arange(n) == player, 0, state.hands.sum(axis=1))


def known_voids(state):
    """bool[n, 4]: suits each player is known to lack this round: the suit led when it did not
    follow (state.voids) and, in a round with trump, trump too when it neither followed nor trumped
    (trumping is compulsory when void, so it had none). Read from the round's history (the trick of
    each card and who led it)."""
    n = state.hands.shape[0]
    played = state.played_by >= 0
    trump = jg.trump_suit(state)
    k = jnp.arange(jg.MAX_HAND)
    lead_mask = ((state.played_trick[None, :] == k[:, None])
                 & (state.played_by[None, :] == state.leaders[:, None]) & played[None, :])
    lead_suit = jnp.where(lead_mask.any(axis=1), jg.SUIT_OF[jnp.argmax(lead_mask, axis=1)], -1)
    led = lead_suit[jnp.maximum(state.played_trick, 0)]                 # [52] suit led in its trick
    no_trump_card = (played & (led >= 0) & (jg.SUIT_OF != led) & (jg.SUIT_OF != trump)
                     & (trump < jg.NO_TRUMP))
    owner = jnp.where(no_trump_card, state.played_by, n)                 # n = nobody
    lacks_trump = jnp.zeros((n + 1,), bool).at[owner].set(True)[:n]
    return state.voids | (lacks_trump[:, None] & (jnp.arange(4)[None, :] == trump))


def can_hold(state, player, voids=None):
    """bool[n, 52]: the cards each other player can hold, as `player` sees it: unseen cards of
    suits it is not known to lack (`voids`, by default known_voids(state)). The row of `player` is
    all False (its hand is known)."""
    n = state.hands.shape[0]
    voids = known_voids(state) if voids is None else voids
    can = unseen(state, player)[None, :] & ~voids[:, jg.SUIT_OF]
    return can & (jnp.arange(n) != player)[:, None]


def round_start(state, hands):
    """The current round rebuilt at its first bid, with `hands` plus the cards each one played."""
    n = state.hands.shape[0]
    start_hands = hands | (state.played_by[None, :] == jnp.arange(n)[:, None])
    return state._replace(
        hands=start_hands, bids=jnp.full((n,), -1, jnp.int32), phase=jnp.int32(jg.BIDDING),
        current=((state.dealer + 1) % n).astype(jnp.int32), tricks_won=jnp.zeros((n,), jnp.int32),
        lead_suit=jnp.int32(-1), trick=jnp.full((n,), -1, jnp.int32), trick_len=jnp.int32(0),
        tricks_done=jnp.int32(0), played_by=jnp.full((52,), -1, jnp.int32),
        voids=jnp.zeros((n, 4), bool), played_trick=jnp.full((52,), -1, jnp.int32),
        leaders=jnp.full((jg.MAX_HAND,), -1, jnp.int32))
